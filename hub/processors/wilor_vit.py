# WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild
# Rolandos Alexandros Potamias, Jinglei Zhang, Jiankang Deng, Stefanos Zafeiriou
# https://arxiv.org/abs/2409.12259

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from einops import pack, rearrange, reduce, repeat, unpack
from einops.layers.torch import Rearrange
from torch import Tensor, cat, einsum, nn, stack
from torch.nn import Module, ModuleList

from hub.helpers import default, divisible_by, pair

# constants

WILOR_HF_REPO = 'warmshao/WiLoR-mini'
DEFAULT_WILOR_CACHE = Path.home() / '.cache' / 'supermimic' / 'wilor'

FOCAL_LENGTH = 5000.0
IMAGE_SIZE = 256

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NUM_MANO_VERTS = 778
NUM_MANO_JOINTS = 16
NUM_HAND_JOINTS = NUM_MANO_JOINTS - 1
NUM_SHAPE_PARAMS = 10
DIM_ROT6D = 6
DIM_POSE_6D = NUM_MANO_JOINTS * DIM_ROT6D
DIM_CAM = 3
NUM_POSE_BASIS = NUM_HAND_JOINTS * 9

MANO_PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14)
MANO_EXTRA_TIPS = (744, 320, 443, 554, 671)
MANO_TO_OPENPOSE = (
    0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20
)

class ManoParams(NamedTuple):
    pose_6d: Tensor
    betas: Tensor
    cam: Tensor

# helpers

def l2norm(t: Tensor, eps: float = 1e-8) -> Tensor:
    return F.normalize(t, dim = -1, eps = eps)

def rot6d_to_rotmat(x: Tensor) -> Tensor:
    a1, a2 = rearrange(x, '... (two xyz) -> two ... xyz', two = 2, xyz = 3)

    b1 = l2norm(a1)
    b2 = l2norm(a2 - (b1 * a2).sum(dim = -1, keepdim = True) * b1)
    b3 = torch.linalg.cross(b1, b2, dim = -1)

    return stack((b1, b2, b3), dim = -1)

def project_points(points: Tensor, translation: Tensor, focal: Tensor) -> Tensor:
    shifted = points + rearrange(translation, 'b xyz -> b 1 xyz')
    xy, z = shifted[..., :2], shifted[..., 2:3]
    return (xy / z.clamp(min = 1e-6)) * rearrange(focal, 'b xy -> b 1 xy')

# pure-PyTorch MANO linear blend skinning

class MANOLayer(Module):
    v_template: Tensor
    shapedirs: Tensor
    posedirs: Tensor
    J_regressor: Tensor
    lbs_weights: Tensor
    parents: Tensor
    extra_joints_idxs: Tensor
    joint_map: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('v_template', torch.zeros(NUM_MANO_VERTS, 3))
        self.register_buffer(
            'shapedirs', torch.zeros(NUM_MANO_VERTS, 3, NUM_SHAPE_PARAMS)
        )
        self.register_buffer(
            'posedirs', torch.zeros(NUM_POSE_BASIS, NUM_MANO_VERTS * 3)
        )
        self.register_buffer(
            'J_regressor', torch.zeros(NUM_MANO_JOINTS, NUM_MANO_VERTS)
        )
        self.register_buffer(
            'lbs_weights', torch.zeros(NUM_MANO_VERTS, NUM_MANO_JOINTS)
        )
        self.register_buffer('parents', torch.tensor(MANO_PARENTS))
        self.register_buffer('extra_joints_idxs', torch.tensor(MANO_EXTRA_TIPS))
        self.register_buffer('joint_map', torch.tensor(MANO_TO_OPENPOSE))

    @property
    def device(self) -> torch.device:
        return self.v_template.device

    @property
    def dtype(self) -> torch.dtype:
        return self.v_template.dtype

    def forward(
        self,
        global_orient: Tensor,
        hand_pose: Tensor,
        betas: Tensor
    ) -> tuple[Tensor, Tensor]:
        eye = torch.eye(3, device = global_orient.device, dtype = global_orient.dtype)

        # shape & pose corrective blend shapes

        v_shaped = self.v_template + einsum(
            'b s, v d s -> b v d', betas, self.shapedirs
        )
        joints_rest = einsum('b v d, j v -> b j d', v_shaped, self.J_regressor)

        pose_feat = rearrange(hand_pose - eye, 'b j r c -> b (j r c)')
        v_posed = v_shaped + rearrange(
            pose_feat @ self.posedirs, 'b (v d) -> b v d', d = 3
        )

        # forward kinematic chain

        rot_mats = cat((global_orient, hand_pose), dim = 1)

        rel_joints = joints_rest.clone()
        rel_joints[:, 1:] = joints_rest[:, 1:] - joints_rest[:, self.parents[1:]]

        world_rots = [rot_mats[:, 0]]
        world_pos = [rel_joints[:, 0]]

        for joint_idx, parent_idx in enumerate(MANO_PARENTS[1:], start = 1):
            parent_rot = world_rots[parent_idx]
            parent_pos = world_pos[parent_idx]

            world_rots.append(parent_rot @ rot_mats[:, joint_idx])
            world_pos.append(
                einsum('b r c, b c -> b r', parent_rot, rel_joints[:, joint_idx])
                + parent_pos
            )

        world_rots_t = stack(world_rots, dim = 1)
        world_pos_t = stack(world_pos, dim = 1)

        # linear blend skinning -> 778 mesh vertices & 21 OpenPose keypoints

        rel_pos = world_pos_t - einsum(
            'b j r c, b j c -> b j r', world_rots_t, joints_rest
        )

        skin_rot = einsum('v j, b j r c -> b v r c', self.lbs_weights, world_rots_t)
        skin_pos = einsum('v j, b j d -> b v d', self.lbs_weights, rel_pos)

        verts = einsum('b v r c, b v c -> b v r', skin_rot, v_posed) + skin_pos
        fingertips = verts[:, self.extra_joints_idxs]

        joints_21 = cat((world_pos_t, fingertips), dim = 1)[:, self.joint_map]
        return verts, joints_21

    def from_6d(
        self,
        pose_6d: Tensor,
        betas: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        pose_6d = rearrange(
            pose_6d.float(),
            'b (j c) -> b j c',
            j = NUM_MANO_JOINTS,
            c = DIM_ROT6D
        )
        rot_mats = rot6d_to_rotmat(pose_6d)

        global_orient, hand_pose = rot_mats[:, :1], rot_mats[:, 1:]
        verts, joints = self(global_orient, hand_pose, betas.float())
        return verts, joints, global_orient, hand_pose

    @torch.no_grad()
    def rest_joints(self) -> Tensor:
        eye = torch.eye(3, device = self.device, dtype = self.dtype)
        global_orient = repeat(eye, 'r c -> 1 1 r c')
        hand_pose = repeat(eye, 'r c -> 1 j r c', j = NUM_HAND_JOINTS)
        betas = self.v_template.new_zeros(1, NUM_SHAPE_PARAMS)

        _, joints = self(global_orient, hand_pose, betas)
        return joints[0]

# vision transformer (vit-pytorch style)

class FeedForward(Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim, eps = 1e-6),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

class Attention(Module):
    def __init__(
        self,
        dim: int,
        heads: int = 16,
        dim_head: int | None = None
    ) -> None:
        super().__init__()
        dim_head = default(dim_head, dim // heads)
        inner_dim = heads * dim_head

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim, eps = 1e-6)
        self.to_qkv = nn.Linear(dim, inner_dim * 3)

        self.split_heads = Rearrange('b n (h d) -> b h n d', h = heads)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)

        q, k, v = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)

        out = F.scaled_dot_product_attention(q, k, v, scale = self.scale)
        out = self.merge_heads(out)
        return self.to_out(out)

class Transformer(Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int | None = None
    ) -> None:
        super().__init__()
        self.layers = ModuleList([
            ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head),
                FeedForward(dim, mlp_dim)
            ])
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim, eps = 1e-6)

    def forward(self, x: Tensor) -> Tensor:
        for block in self.layers:
            assert isinstance(block, ModuleList)
            attn, ff = block[0], block[1]
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)

class WiLoRViT(Module):
    init_hand_pose: Tensor
    init_betas: Tensor
    init_cam: Tensor

    def __init__(
        self,
        *,
        image_size: int | tuple[int, int] = (256, 192),
        patch_size: int | tuple[int, int] = 16,
        dim: int = 1280,
        depth: int = 32,
        heads: int = 16,
        mlp_dim: int = 5120,
        dim_head: int | None = None
    ) -> None:
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        assert divisible_by(image_height, patch_height)
        assert divisible_by(image_width, patch_width)

        self.image_height = image_height
        self.image_width = image_width

        num_patches = (image_height // patch_height) * (image_width // patch_width)

        # padding = 2 matches pretrained ViTPose / WiLoR 16x12 patch grid

        self.to_patch_embedding = nn.Conv2d(
            3, dim, kernel_size = patch_size, stride = patch_size, padding = 2
        )
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, dim))

        self.register_buffer('init_hand_pose', torch.zeros(1, DIM_POSE_6D))
        self.register_buffer('init_betas', torch.zeros(1, NUM_SHAPE_PARAMS))
        self.register_buffer('init_cam', torch.zeros(1, DIM_CAM))

        self.pose_emb = nn.Linear(DIM_ROT6D, dim)
        self.shape_emb = nn.Linear(NUM_SHAPE_PARAMS, dim)
        self.cam_emb = nn.Linear(DIM_CAM, dim)

        self.transformer = Transformer(dim, depth, heads, mlp_dim, dim_head = dim_head)

        self.to_pose = nn.Linear(dim, DIM_ROT6D)
        self.to_shape = nn.Linear(dim, NUM_SHAPE_PARAMS)
        self.to_cam = nn.Linear(dim, DIM_CAM)

    def forward(self, img: Tensor) -> tuple[ManoParams, Tensor]:
        batch = img.shape[0]

        feat = self.to_patch_embedding(img)
        h, w = feat.shape[-2:]

        cls_pos, patch_pos = self.pos_embedding[:, :1], self.pos_embedding[:, 1:]
        patches = rearrange(feat, 'b d h w -> b (h w) d') + patch_pos + cls_pos

        init_pose = rearrange(
            self.init_hand_pose, '1 (j c) -> 1 j c', j = NUM_MANO_JOINTS
        )

        pose_tokens = repeat(self.pose_emb(init_pose), '1 j d -> b j d', b = batch)
        shape_token = repeat(self.shape_emb(self.init_betas), '1 d -> b d', b = batch)
        cam_token = repeat(self.cam_emb(self.init_cam), '1 d -> b d', b = batch)

        tokens, packed_shape = pack(
            (pose_tokens, shape_token, cam_token, patches), 'b * d'
        )
        tokens = self.transformer(tokens)

        pose_feat, shape_feat, cam_feat, patch_feat = unpack(
            tokens, packed_shape, 'b * d'
        )

        params = ManoParams(
            pose_6d = (
                rearrange(self.to_pose(pose_feat), 'b j c -> b (j c)')
                + self.init_hand_pose
            ),
            betas = self.to_shape(shape_feat) + self.init_betas,
            cam = self.to_cam(cam_feat) + self.init_cam
        )
        img_feat = rearrange(patch_feat, 'b (h w) d -> b d h w', h = h, w = w)
        return params, img_feat

# multi-scale vertex-aligned refinement

def DeconvBlock(dim_in: int, dim_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(
            dim_in, dim_out, kernel_size = 4, stride = 2, padding = 1, bias = False
        ),
        nn.BatchNorm2d(dim_out),
        nn.ReLU(inplace = True)
    )

class DeConvNet(Module):
    def __init__(self, dim: int = 1280) -> None:
        super().__init__()
        dim_half, dim_quarter, dim_eighth = dim // 2, dim // 4, dim // 8

        self.first_conv = nn.Conv2d(dim, dim_half, kernel_size = 1)
        self.up_2x = DeconvBlock(dim_half, dim_quarter)
        self.up_4x = nn.Sequential(
            DeconvBlock(dim_half, dim_quarter),
            DeconvBlock(dim_quarter, dim_eighth)
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        base = self.first_conv(x)
        return self.up_4x(base), self.up_2x(base), base

class RefineNet(Module):
    def __init__(self, dim: int = 1280) -> None:
        super().__init__()
        self.deconv = DeConvNet(dim)
        fused_dim = (dim // 8) + (dim // 4) + (dim // 2)

        self.to_pose_delta = nn.Linear(fused_dim, DIM_POSE_6D)
        self.to_shape_delta = nn.Linear(fused_dim, NUM_SHAPE_PARAMS)
        self.to_cam_delta = nn.Linear(fused_dim, DIM_CAM)

    def forward(
        self,
        img_feat: Tensor,
        verts_3d: Tensor,
        coarse: ManoParams,
        focal: Tensor
    ) -> ManoParams:
        cam_scale, cam_tx, cam_ty = coarse.cam.unbind(dim = -1)
        pooled: list[Tensor] = []

        for feat in self.deconv(img_feat):
            h, w = feat.shape[-2:]

            cam_z = 2.0 * focal[:, 0] / (h * cam_scale + 1e-9)
            cam_t = stack((cam_tx, cam_ty, cam_z), dim = -1)
            xy = project_points(verts_3d, cam_t, focal / h)

            grid = (xy / xy.new_tensor((w - 1, h - 1))) * 2.0 - 1.0
            sampled = F.grid_sample(
                feat, rearrange(grid, 'b v xy -> b v 1 xy'), align_corners = True
            )
            pooled.append(reduce(sampled, 'b d v 1 -> b d', 'max'))

        fused = cat(pooled, dim = -1)

        return ManoParams(
            pose_6d = coarse.pose_6d + self.to_pose_delta(fused),
            betas = coarse.betas + self.to_shape_delta(fused),
            cam = coarse.cam + self.to_cam_delta(fused)
        )

# checkpoint key remapping (official WiLoR -> vit-pytorch layout)

CKPT_SKIP = (
    'discriminator.',
    'initialized',
    'mano.vertex_joint_selector.',
    'mano.faces_',
    'mano.hand_',
    'mano.pose_'
)

CKPT_RENAMES = (
    (r'^backbone\.blocks\.(\d+)\.norm1\.', r'backbone.transformer.layers.\1.0.norm.'),
    (
        r'^backbone\.blocks\.(\d+)\.attn\.qkv\.',
        r'backbone.transformer.layers.\1.0.to_qkv.'
    ),
    (
        r'^backbone\.blocks\.(\d+)\.attn\.proj\.',
        r'backbone.transformer.layers.\1.0.to_out.'
    ),
    (r'^backbone\.blocks\.(\d+)\.norm2\.', r'backbone.transformer.layers.\1.1.net.0.'),
    (
        r'^backbone\.blocks\.(\d+)\.mlp\.fc1\.',
        r'backbone.transformer.layers.\1.1.net.1.'
    ),
    (
        r'^backbone\.blocks\.(\d+)\.mlp\.fc2\.',
        r'backbone.transformer.layers.\1.1.net.3.'
    ),
    (r'^backbone\.patch_embed\.proj\.', r'backbone.to_patch_embedding.'),
    (r'^backbone\.pos_embed$', r'backbone.pos_embedding'),
    (r'^backbone\.last_norm\.', r'backbone.transformer.norm.'),
    (r'^backbone\.dec(pose|shape|cam)\.', r'backbone.to_\1.'),
    (r'^refine_net\.deconv\.first_conv\.0\.', r'refine_net.deconv.first_conv.'),
    (r'^refine_net\.deconv\.deconv\.0\.', r'refine_net.deconv.up_2x.'),
    (r'^refine_net\.deconv\.deconv\.1\.([01])\.', r'refine_net.deconv.up_4x.0.\1.'),
    (r'^refine_net\.deconv\.deconv\.1\.3\.', r'refine_net.deconv.up_4x.1.0.'),
    (r'^refine_net\.deconv\.deconv\.1\.4\.', r'refine_net.deconv.up_4x.1.1.'),
    (r'^refine_net\.dec_(pose|shape|cam)\.', r'refine_net.to_\1_delta.')
)

def map_wilor_state_dict(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    mapped: dict[str, Tensor] = {}

    for key, val in sd.items():
        if key.startswith(CKPT_SKIP):
            continue

        for pattern, replacement in CKPT_RENAMES:
            new_key, matched = re.subn(pattern, replacement, key)
            if matched:
                key = new_key
                break

        mapped[key] = val

    return mapped

# main WiLoR class

class WiLoR(Module):
    image_mean: Tensor
    image_std: Tensor

    def __init__(
        self,
        *,
        image_size: int | tuple[int, int] = (256, 192),
        patch_size: int | tuple[int, int] = 16,
        dim: int = 1280,
        depth: int = 32,
        heads: int = 16,
        dim_head: int | None = None,
        mlp_dim: int | None = None,
        focal_length: float = FOCAL_LENGTH
    ) -> None:
        super().__init__()
        self.focal_length = focal_length

        self.backbone = WiLoRViT(
            image_size = image_size,
            patch_size = patch_size,
            dim = dim,
            depth = depth,
            heads = heads,
            dim_head = dim_head,
            mlp_dim = default(mlp_dim, dim * 4)
        )
        self.refine_net = RefineNet(dim = dim)
        self.mano = MANOLayer()

        self.register_buffer(
            'image_mean',
            rearrange(torch.tensor(IMAGENET_MEAN), 'c -> 1 c 1 1'),
            persistent = False
        )
        self.register_buffer(
            'image_std',
            rearrange(torch.tensor(IMAGENET_STD), 'c -> 1 c 1 1'),
            persistent = False
        )

    @property
    def device(self) -> torch.device:
        return self.backbone.pos_embedding.device

    @property
    def dtype(self) -> torch.dtype:
        return self.backbone.pos_embedding.dtype

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: str | torch.device = 'cpu',
        dtype: torch.dtype = torch.float32
    ) -> WiLoR:
        model = cls()
        raw = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        state_dict = map_wilor_state_dict(raw.get('state_dict', raw))

        model.load_state_dict(state_dict, strict = True)
        model.to(device = device, dtype = dtype)
        model.mano.float()
        return model.eval()

    @classmethod
    def from_pretrained(
        cls,
        cache_dir: str | Path = DEFAULT_WILOR_CACHE,
        repo_id: str = WILOR_HF_REPO,
        device: str | torch.device = 'cpu',
        dtype: torch.dtype = torch.float32
    ) -> WiLoR:
        from huggingface_hub import hf_hub_download

        root = Path(cache_dir).expanduser().resolve()
        ckpt = root / 'pretrained_models' / 'wilor_final.ckpt'

        if not ckpt.exists():
            hf_hub_download(
                repo_id = repo_id,
                subfolder = 'pretrained_models',
                filename = 'wilor_final.ckpt',
                local_dir = str(root)
            )

        return cls.from_checkpoint(ckpt, device = device, dtype = dtype)

    def normalize_image(self, rgb: Tensor) -> Tensor:
        is_uint8 = not rgb.is_floating_point()
        x = rgb.to(device = self.device, dtype = self.dtype)

        if x.shape[-1] == 3:
            x = rearrange(x, 'b h w c -> b c h w')

        if is_uint8 or bool(x.max() > 1.5):
            x = x / 255.0

        return (x - self.image_mean.to(x)) / self.image_std.to(x)

    def forward(
        self,
        rgb: Tensor,
        *,
        return_canonical: bool = True
    ) -> dict[str, Tensor]:
        x = self.normalize_image(rgb)
        batch = x.shape[0]
        focal = x.new_full((batch, 2), self.focal_length)

        # center-crop square patch to backbone width (256x256 -> 256x192)

        pad_w = (x.shape[-1] - self.backbone.image_width) // 2
        if pad_w > 0:
            x = x[..., pad_w:-pad_w]

        # 1. coarse ViT regression -> initial MANO mesh

        coarse, img_feat = self.backbone(x)
        verts_coarse, *_ = self.mano.from_6d(coarse.pose_6d, coarse.betas)

        # 2. multi-scale vertex-aligned refinement -> final MANO mesh

        refined = self.refine_net(img_feat, verts_coarse.to(x.dtype), coarse, focal)
        verts, keypoints_3d, global_orient, hand_pose = self.mano.from_6d(
            refined.pose_6d, refined.betas
        )

        betas = refined.betas.float()
        pred_cam = refined.cam.float()

        out: dict[str, Tensor] = dict(
            pred_keypoints_3d = keypoints_3d,
            pred_vertices = verts,
            global_orient = global_orient[:, 0],
            hand_pose = hand_pose,
            betas = betas,
            pred_cam = pred_cam
        )

        if return_canonical:
            identity_orient = repeat(
                torch.eye(3, device = self.device), 'r c -> b 1 r c', b = batch
            )
            _, keypoints_canon = self.mano(identity_orient, hand_pose, betas)
            out['pred_keypoints_3d_canonical'] = (
                keypoints_canon - keypoints_canon[:, :1]
            )

        return out
