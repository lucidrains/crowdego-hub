from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
from django.conf import settings
from PIL import Image, ImageDraw

from hub.helpers import default, exists
from hub.models import ProcessorKind
from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)

# constants

HAND_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
)

FINGER_COLORS: tuple[tuple[int, int, int], ...] = (
    (245, 158, 11),
    (239, 68, 68),
    (16, 185, 129),
    (59, 130, 246),
    (168, 85, 247)
)

SIDE_BOX_COLORS = dict(
    right = (34, 197, 94),
    left = (56, 189, 248)
)

_EXTRACTOR_LOCK = threading.Lock()
_EXTRACTOR_CACHE: dict[tuple[str, str, int], WiLoRVideoExtractor] = {}

# geometry & temporal helpers

def ensure_wilor_checkpoints(cache_dir: str | Path, repo_id: str) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    root = Path(cache_dir).expanduser().resolve()
    paths: list[Path] = []

    for name in ('wilor_final.ckpt', 'detector.pt'):
        dst = root / 'pretrained_models' / name
        if not dst.exists():
            hf_hub_download(
                repo_id = repo_id,
                subfolder = 'pretrained_models',
                filename = name,
                local_dir = str(root)
            )
        paths.append(dst)

    return paths[0], paths[1]

def cam_crop_to_full(
    cam: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    img_size: np.ndarray,
    focal: float
) -> np.ndarray:
    bs = size * cam[:, 0] + 1e-9
    tx = 2.0 * (center[:, 0] - img_size[:, 0] * 0.5) / bs + cam[:, 1]
    ty = 2.0 * (center[:, 1] - img_size[:, 1] * 0.5) / bs + cam[:, 2]
    tz = 2.0 * focal / bs
    return np.stack((tx, ty, tz), axis = -1).astype(np.float32)

def project_np(
    pts: np.ndarray,
    transl: np.ndarray,
    focal: float,
    center: np.ndarray
) -> np.ndarray:
    shifted = pts + transl[:, None, :]
    xy = shifted[..., :2] / np.maximum(shifted[..., 2:3], 1e-6)
    return (xy * focal + center[:, None, :]).astype(np.float32)

def crop_hand_patch(
    rgb: np.ndarray,
    center: np.ndarray,
    size: float,
    flip: bool,
    patch_size: int = 256
) -> np.ndarray:
    import cv2

    img = rgb
    cx, cy = float(center[0]), float(center[1])

    down = (size / float(patch_size)) * 0.5
    if down > 1.1:
        sigma = (down - 1.0) * 0.5
        k = max(3, int(round(sigma * 6)) | 1)
        img = cv2.GaussianBlur(img, (k, k), sigmaX = sigma, sigmaY = sigma)

    if flip:
        img = img[:, ::-1, :]
        cx = rgb.shape[1] - cx - 1.0

    half = patch_size * 0.5
    src = np.array(
        ((cx, cy), (cx, cy + size * 0.5), (cx + size * 0.5, cy)), dtype = np.float32
    )
    dst = np.array(
        ((half, half), (half, patch_size), (patch_size, half)), dtype = np.float32
    )
    return cv2.warpAffine(
        img,
        cv2.getAffineTransform(src, dst),
        (patch_size, patch_size),
        flags = cv2.INTER_LINEAR
    )

def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter_w = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    inter_h = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = inter_w * inter_h
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)

def interpolate_missing_frames(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype = np.float32).copy()
    idx = np.nonzero(valid)[0]
    if len(idx) == 0 or len(idx) == len(out):
        return out

    flat = out.reshape(len(out), -1)
    t_all = np.arange(len(out), dtype = np.float32)
    t_ok = idx.astype(np.float32)

    for d in range(flat.shape[1]):
        flat[:, d] = np.interp(t_all, t_ok, flat[idx, d])

    return flat.reshape(out.shape)

def gaussian_smooth_temporal(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0 or len(arr) < 3:
        return np.asarray(arr, dtype = np.float32)

    radius = max(1, int(math.ceil(3.0 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()

    flat = np.asarray(arr, dtype = np.float64).reshape(len(arr), -1)
    padded = np.pad(flat, ((radius, radius), (0, 0)), mode = 'edge')
    out = np.column_stack([
        np.convolve(padded[:, d], kernel, mode = 'valid')
        for d in range(flat.shape[1])
    ])
    return out.reshape(arr.shape).astype(np.float32)

# overlay rendering

def draw_wilor_overlay(
    frame_rgb: np.ndarray,
    hands: list[tuple[str, np.ndarray, np.ndarray | None, bool]]
) -> np.ndarray:
    img = Image.fromarray(frame_rgb.copy())
    draw = ImageDraw.Draw(img)
    height = frame_rgb.shape[0]
    line_w = max(3, int(round(height / 180.0)))
    box_w = max(3, int(round(height / 200.0)))
    tip_r = max(5, int(round(height / 130.0)))
    joint_r = max(3, int(round(height / 180.0)))

    for side, kp2d, bbox, detected in hands:
        if not detected and not np.any(kp2d):
            continue

        base_color = SIDE_BOX_COLORS.get(side, (34, 197, 94))
        if exists(bbox) and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            color = base_color if detected else (234, 179, 8)
            x0, y0, x1, y1 = (float(c) for c in bbox)
            draw.rectangle((x0, y0, x1, y1), outline = color, width = box_w)

            tag_h = max(18, int(round(height / 36.0)))
            tag_w = max(32, int(round(height / 18.0)))
            ty0 = max(0.0, y0 - tag_h)
            draw.rectangle((x0, ty0, x0 + tag_w, ty0 + tag_h), fill = color)
            draw.text((x0 + 6, ty0 + 3), side[0].upper(), fill = (10, 15, 28))

        if np.any(kp2d):
            pts = [(float(x), float(y)) for x, y in kp2d]
            for i, (a, b) in enumerate(HAND_EDGES):
                edge_color = FINGER_COLORS[i // 4] if i < 20 else (226, 232, 240)
                draw.line((pts[a], pts[b]), fill = edge_color, width = line_w)

            for j, (x, y) in enumerate(pts):
                r = tip_r if j in (0, 4, 8, 12, 16, 20) else joint_r
                fill = (255, 255, 255) if j == 0 else FINGER_COLORS[(j - 1) // 4]
                draw.ellipse(
                    (x - r, y - r, x + r, y + r),
                    fill = fill,
                    outline = (15, 23, 42),
                    width = max(1, line_w // 2)
                )

    return np.asarray(img)

def pad_even(frame: np.ndarray) -> np.ndarray:
    pad_h, pad_w = frame.shape[0] % 2, frame.shape[1] % 2
    if pad_h == 0 and pad_w == 0:
        return frame
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode = 'edge')

def write_overlay_video(
    frames: list[np.ndarray],
    tracks: dict[str, dict[str, np.ndarray]],
    fps: float,
    output_path: Path,
    *,
    max_width: int = 960
) -> None:
    import imageio

    src_h, src_w = frames[0].shape[:2]
    scale = min(1.0, float(max_width) / float(src_w)) if max_width > 0 else 1.0
    out_w = max(2, int(round(src_w * scale)) & ~1)
    out_h = max(2, int(round(src_h * scale)) & ~1)

    writer = imageio.get_writer(
        str(output_path),
        fps = max(1.0, float(fps)),
        codec = 'libx264',
        pixelformat = 'yuv420p',
        macro_block_size = 1,
        ffmpeg_params = ['-movflags', '+faststart']
    )
    try:
        for idx, frame in enumerate(frames):
            frame_hands = [
                (side, track['keypoints_2d'][idx], track['bboxes'][idx], True)
                for side, track in tracks.items()
                if bool(track['detected'][idx])
            ]
            overlaid = draw_wilor_overlay(frame, frame_hands)
            if scale < 1.0:
                resized = Image.fromarray(overlaid).resize(
                    (out_w, out_h), Image.Resampling.BILINEAR
                )
                overlaid = np.asarray(resized)
            writer.append_data(pad_even(overlaid))
    finally:
        writer.close()

# extractor

class WiLoRVideoExtractor:
    def __init__(
        self,
        *,
        device: str = 'auto',
        cache_dir: str | Path | None = None,
        batch_size: int = 16,
        rescale_factor: float = 2.5,
        use_fp16: bool | None = None
    ) -> None:
        os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
        import torch
        from ultralytics import YOLO

        from hub.processors.hand_detect import (
            get_cached_hand_detector,
            resolve_torch_device,
        )
        from hub.processors.wilor_vit import DEFAULT_WILOR_CACHE, WILOR_HF_REPO, WiLoR

        self.device = torch.device(resolve_torch_device(device))
        self.batch_size = batch_size
        self.rescale_factor = rescale_factor

        fp16 = default(use_fp16, self.device.type == 'cuda')
        dtype = (
            torch.float16
            if (fp16 and self.device.type in ('cuda', 'mps'))
            else torch.float32
        )

        resolved_cache = (
            Path(cache_dir) if cache_dir is not None else DEFAULT_WILOR_CACHE
        )
        ckpt_path, det_path = ensure_wilor_checkpoints(resolved_cache, WILOR_HF_REPO)

        self.model = WiLoR.from_checkpoint(
            ckpt_path, device = self.device, dtype = dtype
        )
        self.detector: Any
        if cache_dir is None and device == 'auto':
            self.detector, _ = get_cached_hand_detector()
        else:
            self.detector = YOLO(str(det_path))

    @staticmethod
    def _pick_hand(
        boxes: np.ndarray,
        classes: np.ndarray,
        confs: np.ndarray,
        side: str,
        prev_box: np.ndarray | None
    ) -> int | None:
        target = 1 if side == 'right' else 0
        cands = [
            i for i, c in enumerate(classes)
            if side == 'auto' or int(round(float(c))) == target
        ]
        if not cands:
            return None

        if exists(prev_box):
            score, best = max(
                (bbox_iou(boxes[i], prev_box) + 0.15 * float(confs[i]), i)
                for i in cands
            )
            if score > 0.05:
                return best

        return max(
            cands,
            key = lambda i: (
                float((boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]))
                * float(confs[i])
            )
        )

    def _reconstruct_side(
        self,
        frames: list[np.ndarray],
        raw_dets: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        side: str,
        *,
        mirror_left_to_right: bool,
        smooth_sigma: float
    ) -> dict[str, np.ndarray]:
        import torch

        from hub.processors.wilor_vit import IMAGE_SIZE

        num_frames = len(frames)
        height, width = frames[0].shape[:2]
        img_size = np.array((width, height), dtype = np.float32)

        boxes = np.zeros((num_frames, 4), np.float32)
        is_right = np.full(num_frames, 1.0 if side == 'right' else 0.0, np.float32)
        conf = np.zeros(num_frames, np.float32)
        detected = np.zeros(num_frames, bool)

        prev_box: np.ndarray | None = None
        for t, (b, c, p) in enumerate(raw_dets):
            idx = self._pick_hand(b, c, p, side, prev_box)
            if exists(idx):
                boxes[t] = b[idx]
                is_right[t] = float(round(float(c[idx])))
                conf[t] = float(p[idx])
                detected[t] = True
                prev_box = b[idx]

        det_idx = np.nonzero(detected)[0]
        kp3d_cam = np.zeros((num_frames, 21, 3), np.float32)
        kp3d_can = np.zeros((num_frames, 21, 3), np.float32)
        kp2d = np.zeros((num_frames, 21, 2), np.float32)
        global_orient = np.broadcast_to(
            np.eye(3, dtype = np.float32), (num_frames, 3, 3)
        ).copy()
        hand_pose = np.broadcast_to(
            np.eye(3, dtype = np.float32), (num_frames, 15, 3, 3)
        ).copy()
        betas = np.zeros((num_frames, 10), np.float32)
        cam_t_full = np.zeros((num_frames, 3), np.float32)

        if len(det_idx) > 0:
            scaled_focal = self.model.focal_length / IMAGE_SIZE * max(width, height)

            with torch.no_grad():
                for s in range(0, len(det_idx), self.batch_size):
                    chunk = det_idx[s : s + self.batch_size]
                    centers = (boxes[chunk, 2:4] + boxes[chunk, 0:2]) * 0.5
                    sizes = (
                        self.rescale_factor * (boxes[chunk, 2:4] - boxes[chunk, 0:2])
                    ).max(axis = -1)
                    rights = (is_right[chunk] > 0.5).astype(np.float32)

                    patches = np.stack([
                        crop_hand_patch(frames[t], c, float(sz), flip = bool(r < 0.5))
                        for t, c, sz, r in zip(chunk, centers, sizes, rights)
                    ])
                    preds = self.model(torch.from_numpy(patches))
                    out = {
                        k: v.cpu().numpy().astype(np.float32)
                        for k, v in preds.items()
                    }

                    k3_cam = out['pred_keypoints_3d']
                    k3_can = out['pred_keypoints_3d_canonical']
                    pcam = out['pred_cam']
                    pcam[:, 1] *= 2.0 * rights - 1.0

                    left = rights < 0.5
                    if np.any(left):
                        k3_cam[left, :, 0] *= -1.0
                        if not mirror_left_to_right:
                            k3_can[left, :, 0] *= -1.0

                    cam_t = cam_crop_to_full(
                        pcam,
                        centers,
                        sizes,
                        np.broadcast_to(img_size, (len(chunk), 2)),
                        scaled_focal
                    )
                    kp2d[chunk] = project_np(
                        k3_cam,
                        cam_t,
                        scaled_focal,
                        np.broadcast_to(img_size * 0.5, (len(chunk), 2))
                    )
                    kp3d_cam[chunk] = k3_cam
                    kp3d_can[chunk] = k3_can
                    cam_t_full[chunk] = cam_t
                    global_orient[chunk] = out['global_orient']
                    hand_pose[chunk] = out['hand_pose']
                    betas[chunk] = out['betas']

            kp3d_cam = gaussian_smooth_temporal(
                interpolate_missing_frames(kp3d_cam, detected), smooth_sigma
            )
            kp3d_can = gaussian_smooth_temporal(
                interpolate_missing_frames(kp3d_can, detected), smooth_sigma
            )
            kp2d = interpolate_missing_frames(kp2d, detected)
            boxes = interpolate_missing_frames(boxes, detected)
            cam_t_full = interpolate_missing_frames(cam_t_full, detected)

        return dict(
            keypoints_3d_canonical = kp3d_can,
            keypoints_3d_cam = kp3d_cam,
            keypoints_2d = kp2d,
            bboxes = boxes,
            global_orient = global_orient,
            hand_pose = hand_pose,
            betas = betas,
            cam_t = cam_t_full,
            is_right = is_right,
            conf = conf,
            detected = detected
        )

    def extract_video(
        self,
        video_path: Path,
        *,
        hand_side: str = 'both',
        mirror_left_to_right: bool = True,
        hand_conf: float = 0.3,
        max_frames: int = 180,
        frame_stride: int = 2,
        smooth_sigma: float = 0.8,
        overlay_path: Path | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        import imageio

        t0 = time.perf_counter()
        reader = imageio.get_reader(str(video_path))
        src_fps = float(reader.get_meta_data().get('fps') or 30.0)
        frames: list[np.ndarray] = []

        try:
            for i, frame in enumerate(reader):
                if i % frame_stride != 0:
                    continue
                frames.append(np.asarray(frame[..., :3], dtype = np.uint8))
                if max_frames > 0 and len(frames) >= max_frames:
                    break
        finally:
            reader.close()

        num_frames = len(frames)
        if num_frames == 0:
            raise ValueError(f'Video {video_path.name} contains 0 readable frames.')

        height, width = frames[0].shape[:2]

        # stage 1: batched YOLO hand detection

        raw_dets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for s in range(0, num_frames, self.batch_size):
            batch_bgr = [
                f[:, :, ::-1].copy() for f in frames[s : s + self.batch_size]
            ]
            predictions: list[Any] = list(
                self.detector.predict(
                    batch_bgr,
                    conf = hand_conf,
                    device = self.device.type,
                    verbose = False
                )
            )
            for res in predictions:
                res_boxes = getattr(res, 'boxes', None)
                if not exists(res_boxes) or len(res_boxes) == 0:
                    raw_dets.append((
                        np.zeros((0, 4), np.float32),
                        np.zeros(0, np.float32),
                        np.zeros(0, np.float32)
                    ))
                else:
                    raw_dets.append((
                        np.asarray(res_boxes.xyxy.cpu(), dtype = np.float32),
                        np.asarray(res_boxes.cls.cpu(), dtype = np.float32),
                        np.asarray(res_boxes.conf.cpu(), dtype = np.float32)
                    ))

        # stage 2: WiLoR ViT-H 3D reconstruction per hand

        if hand_side == 'both':
            target_sides = ['left', 'right']
        elif hand_side == 'auto':
            right_n = sum(int((cls == 1).sum()) for _, cls, _ in raw_dets)
            left_n = sum(int((cls == 0).sum()) for _, cls, _ in raw_dets)
            target_sides = ['right' if right_n >= left_n else 'left']
        else:
            target_sides = [hand_side]

        tracks = {
            side: self._reconstruct_side(
                frames,
                raw_dets,
                side,
                mirror_left_to_right = mirror_left_to_right,
                smooth_sigma = smooth_sigma
            )
            for side in target_sides
        }

        primary_side = max(
            target_sides, key = lambda s: int(tracks[s]['detected'].sum())
        )
        effective_fps = src_fps / float(frame_stride)

        arrays: dict[str, np.ndarray] = dict(
            **tracks[primary_side],
            mano_rest_joints = (
                self.model.mano.rest_joints().cpu().numpy().astype(np.float32)
            ),
            fps = np.array(effective_fps, np.float32),
            frame_size = np.array((height, width), np.int32)
        )
        for side, track in tracks.items():
            for key, val in track.items():
                arrays[f'{side}_{key}'] = val

        if exists(overlay_path):
            write_overlay_video(frames, tracks, effective_fps, overlay_path)

        any_detected = np.zeros(num_frames, dtype = bool)
        all_confs: list[float] = []
        active_sides: list[str] = []

        for side in target_sides:
            det_mask = tracks[side]['detected']
            if np.any(det_mask):
                active_sides.append(side)
                any_detected |= det_mask
                all_confs.extend(tracks[side]['conf'][det_mask].tolist())

        detected_frames = int(any_detected.sum())
        summary: dict[str, Any] = dict(
            device = str(self.device),
            hands_detected = ' + '.join(active_sides) if active_sides else 'none',
            processed_frames = num_frames,
            detected_frames = detected_frames,
            detection_rate = round(detected_frames / max(num_frames, 1), 4),
            mean_confidence = (
                round(float(np.mean(all_confs)), 4) if all_confs else 0.0
            ),
            effective_fps = round(effective_fps, 2),
            frame_size = f'{width}x{height}',
            elapsed_seconds = round(time.perf_counter() - t0, 2)
        )

        if 'left' in tracks and 'right' in tracks:
            summary['left_frames'] = int(tracks['left']['detected'].sum())
            summary['right_frames'] = int(tracks['right']['detected'].sum())
        if detected_frames == 0:
            summary['warning'] = 'No hands detected above confidence threshold.'

        return arrays, summary

def get_cached_extractor() -> WiLoRVideoExtractor:
    device = str(getattr(settings, 'CROWDEGO_WILOR_DEVICE', 'auto'))
    cache_dir = Path(
        getattr(
            settings,
            'CROWDEGO_WILOR_CACHE_DIR',
            Path.home() / '.cache' / 'supermimic' / 'wilor'
        )
    )
    batch_size = int(getattr(settings, 'CROWDEGO_WILOR_BATCH_SIZE', 16))
    key = (device, str(cache_dir.expanduser().resolve()), batch_size)

    with _EXTRACTOR_LOCK:
        extractor = _EXTRACTOR_CACHE.get(key)
        if not exists(extractor):
            extractor = WiLoRVideoExtractor(
                device = device, cache_dir = cache_dir, batch_size = batch_size
            )
            _EXTRACTOR_CACHE[key] = extractor
        return extractor

# processor

class WiLoRHandProcessor(VideoProcessor):
    slug = 'wilor_hands'
    display_name = 'WiLoR ViT-H 3D Hands'
    description = (
        'Detects left and right hands with YOLO and reconstructs 21 3D MANO '
        'keypoints per hand using the supermimic WiLoR Vision Transformer.'
    )
    kind = ProcessorKind.NEURAL
    version = 'wilor-vit-h-1.1'
    requires = ('hand_detect', 'egocentric_classify')
    default_enabled = True
    param_specs = (
        ParamSpec(
            name = 'hand_side',
            label = 'Hands to track',
            param_type = 'select',
            default = 'both',
            choices = ('both', 'auto', 'right', 'left'),
            help_text = 'Track both hands simultaneously or lock to a single side.'
        ),
        ParamSpec(
            name = 'frame_stride',
            label = 'Frame stride',
            param_type = 'int',
            default = 2,
            min_value = 1,
            max_value = 30,
            help_text = 'Process every Nth frame (1 = full framerate).'
        ),
        ParamSpec(
            name = 'max_frames',
            label = 'Max frames',
            param_type = 'int',
            default = 180,
            min_value = 0,
            max_value = 5000,
            help_text = 'Cap sampled frames per run (0 = entire video).'
        ),
        ParamSpec(
            name = 'hand_conf',
            label = 'Detector confidence',
            param_type = 'float',
            default = 0.3,
            min_value = 0.05,
            max_value = 0.95,
            help_text = 'YOLO hand detector confidence threshold.'
        ),
        ParamSpec(
            name = 'smooth_sigma',
            label = 'Smoothing sigma',
            param_type = 'float',
            default = 0.8,
            min_value = 0.0,
            max_value = 5.0,
            help_text = 'Gaussian temporal smoothing width across frames (0 disables).'
        ),
        ParamSpec(
            name = 'render_overlay',
            label = 'Render skeleton overlay MP4',
            param_type = 'bool',
            default = True,
            help_text = 'Write a browser-playable MP4 with projected 2D hand keypoints.'
        )
    )

    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        extractor = get_cached_extractor()
        render_overlay = bool(ctx.params.get('render_overlay', True))
        overlay_path = (
            ctx.artifact_path('wilor_overlay.mp4') if render_overlay else None
        )

        arrays, summary = extractor.extract_video(
            ctx.video_path,
            hand_side = str(ctx.params.get('hand_side', 'both')),
            hand_conf = float(ctx.params.get('hand_conf', 0.3)),
            max_frames = int(ctx.params.get('max_frames', 180)),
            frame_stride = int(ctx.params.get('frame_stride', 2)),
            smooth_sigma = float(ctx.params.get('smooth_sigma', 0.8)),
            overlay_path = overlay_path
        )

        npz_path = ctx.artifact_path('wilor_hands.npz')
        np.savez_compressed(str(npz_path), **cast(dict[str, Any], arrays))

        artifacts = dict(keypoints_npz = ctx.relative_media_path(npz_path))
        if exists(overlay_path) and overlay_path.exists():
            artifacts['overlay_mp4'] = ctx.relative_media_path(overlay_path)

        return ProcessorOutput(summary = summary, artifacts = artifacts)
