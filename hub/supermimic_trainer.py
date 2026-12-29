from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hub.hand_assets import HandAssetSpec, compile_hand_model
from hub.helpers import default, exists

# constants

MAX_EVAL_REWARD = 5.0

# config & data containers

@dataclass(frozen = True, slots = True)
class VideoClipSource:
    name: str
    video_path: Path
    wilor_npz_path: Path
    frame_stride: int = 1
    task_label: str = ''

@dataclass(slots = True)
class RetargetedClip:
    name: str
    video_path: Path
    source_frames: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    tips: np.ndarray
    kp2d: np.ndarray
    bboxes: np.ndarray
    detected: np.ndarray
    fps: float
    mean_bone_cos: float
    task_label: str = ''

    @property
    def num_frames(self) -> int:
        return len(self.qpos)

    def slice(self, start: int, end: int, suffix: str = '') -> RetargetedClip:
        return RetargetedClip(
            name = f'{self.name}{suffix}',
            video_path = self.video_path,
            source_frames = self.source_frames[start:end].copy(),
            qpos = self.qpos[start:end].copy(),
            qvel = self.qvel[start:end].copy(),
            tips = self.tips[start:end].copy(),
            kp2d = self.kp2d[start:end].copy(),
            bboxes = self.bboxes[start:end].copy(),
            detected = self.detected[start:end].copy(),
            fps = self.fps,
            mean_bone_cos = self.mean_bone_cos,
            task_label = self.task_label
        )

@dataclass(frozen = True, slots = True)
class SuperMimicTrainConfig:
    hand_side: str = 'auto'
    device: str = 'auto'
    seed: int = 42
    control_fps: float = 30.0
    retarget_steps: int = 200
    retarget_lr: float = 0.05
    retarget_smooth_weight: float = 0.12
    split_frac: float = 0.75
    num_iterations: int = 32
    num_envs: int = 16
    env_horizon: int = 64
    rsi_pos_noise: float = 0.03
    rsi_vel_scale_min: float = 0.5
    warmup_steps: int = 96
    warmup_wm_updates: int = 240
    collect_steps: int = 16
    buffer_capacity: int = 48_000
    action_noise_start: float = 0.08
    action_noise_end: float = 0.02
    obs_window: int = 2
    action_window: int = 1
    goal_window: int = 8
    actor_dim_hidden: int = 256
    actor_depth: int = 3
    wm_dim_hiddens: tuple[int, ...] = (512, 512, 512)
    critic_dim_hiddens: tuple[int, ...] = (256, 256)
    num_explorative_rollouts: int = 2
    dim_explorative_latent: int = 4
    explorative_latent_scale_start: float = 0.25
    explorative_latent_scale_end: float = 0.03
    joint_reward_std: float = 0.25
    joint_reward_weight: float = 2.0
    tip_reward_std: float = 0.018
    tip_reward_weight: float = 3.0
    joint_limit_margin: float = 0.02
    joint_limit_weight: float = -0.5
    action_smoothness_weight: float = -0.01
    batch_size: int = 256
    wm_horizon: int = 8
    wm_rollout_loss_decay: float = 0.8
    wm_state_noise_scale: float = 0.005
    imag_horizon: int = 16
    wm_updates: int = 18
    policy_updates: int = 6
    critic_updates: int = 4
    wm_lr: float = 6e-4
    wm_lr_end: float = 1e-4
    wm_weight_decay: float = 1e-2
    actor_lr: float = 4e-4
    actor_lr_end: float = 3e-5
    critic_lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    actor_grad_clip_value: float = 0.1
    ema_actor_decay: float = 0.96
    critic_ema_decay: float = 0.99
    discount_factor: float = 0.99
    gae_lam: float = 0.95
    eval_every: int = 4
    use_critic: bool = True
    render_eval_video: bool = True
    render_size: int = 320

@dataclass(slots = True)
class SuperMimicTrainResult:
    summary: dict[str, Any]
    checkpoint_path: Path
    exported_checkpoint_path: Path | None
    retargeted_npz_path: Path
    metrics_json_path: Path
    eval_video_path: Path | None
    convergence_png_path: Path | None

# math & normalization helpers

def cosine_anneal(start: float, end: float, frac: float) -> float:
    return end + (start - end) * 0.5 * (1.0 + math.cos(math.pi * frac))

def resolve_train_device(requested: str) -> Any:
    import torch

    if requested == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(requested)

def palm_basis(up: np.ndarray, across: np.ndarray) -> np.ndarray:
    up_norm = float(np.linalg.norm(up))
    if up_norm < 1e-6:
        return np.eye(3, dtype = np.float64)
    u = up / up_norm

    proj = across - float(np.dot(across, u)) * u
    proj_norm = float(np.linalg.norm(proj))
    if proj_norm < 1e-6:
        fallback = (
            np.array([1.0, 0.0, 0.0])
            if abs(u[0]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        proj = fallback - float(np.dot(fallback, u)) * u
        proj_norm = float(np.linalg.norm(proj))
    a = proj / max(proj_norm, 1e-8)
    return np.stack((a, np.cross(a, u), u), axis = -1)

def joint_bounds(model: Any) -> tuple[np.ndarray, np.ndarray]:
    low = np.asarray(model.jnt_range[:, 0], dtype = np.float32).copy()
    high = np.asarray(model.jnt_range[:, 1], dtype = np.float32).copy()
    limited = np.asarray(model.jnt_limited, dtype = bool)
    unbounded = (~limited) | (high <= low)
    low[unbounded] = -math.pi
    high[unbounded] = math.pi
    return low, high

def action_ctrl_bounds(model: Any) -> tuple[np.ndarray, np.ndarray]:
    low = np.asarray(model.actuator_ctrlrange[:, 0], dtype = np.float32).copy()
    high = np.asarray(model.actuator_ctrlrange[:, 1], dtype = np.float32).copy()
    limited = np.asarray(model.actuator_ctrllimited, dtype = bool)
    unbounded = (~limited) | (high <= low)
    low[unbounded] = -1.0
    high[unbounded] = 1.0
    return low, high

def scale_actions_to_ctrl(
    actions: np.ndarray,
    ctrl_low: np.ndarray,
    ctrl_high: np.ndarray
) -> np.ndarray:
    clipped = np.clip(actions, -1.0, 1.0)
    return ctrl_low + 0.5 * (clipped + 1.0) * (ctrl_high - ctrl_low)

def norm_stats(
    qpos: np.ndarray,
    qvel: np.ndarray,
    min_qpos_std: float = 0.15,
    min_qvel_std: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.concatenate((qpos, qvel), axis = -1).mean(axis = 0).astype(np.float32)
    std = np.concatenate((
        np.maximum(qpos.std(0), min_qpos_std),
        np.maximum(qvel.std(0), min_qvel_std)
    )).astype(np.float32)
    return mean, std

def step_optimizer(
    opt: Any,
    loss: Any,
    params: Any,
    *,
    max_norm: float = 1.0,
    clip_value: float | None = None
) -> None:
    from torch.nn.utils import clip_grad_norm_, clip_grad_value_

    param_list = list(params)
    opt.zero_grad()
    loss.backward()
    clip_grad_norm_(param_list, max_norm)
    if exists(clip_value):
        clip_grad_value_(param_list, clip_value)
    opt.step()

def gather_clip_seq(
    seq: Any,
    frame_clip_end: Any,
    starts: Any,
    length: int
) -> Any:
    import einx
    import torch

    offsets = torch.arange(length, device = seq.device)
    clamped = starts.clamp(max = len(frame_clip_end) - 1)
    ends = frame_clip_end[clamped]
    indices = torch.minimum(
        einx.add('b, l -> b l', clamped, offsets), ends.unsqueeze(-1)
    )
    return seq[indices]

# WiLoR NPZ selection & differentiable FK retargeting

def load_wilor_track(npz_path: Path, hand_side: str = 'auto') -> dict[str, np.ndarray]:
    raw = dict(np.load(str(npz_path), allow_pickle = False))

    chosen_prefix = ''
    if hand_side in ('right', 'left') and f'{hand_side}_keypoints_3d_canonical' in raw:
        chosen_prefix = f'{hand_side}_'
    elif hand_side == 'auto':
        right_key = 'right_detected'
        left_key = 'left_detected'
        if right_key in raw and left_key in raw:
            r_cnt = int(np.asarray(raw[right_key], dtype = bool).sum())
            l_cnt = int(np.asarray(raw[left_key], dtype = bool).sum())
            chosen_prefix = 'right_' if r_cnt >= l_cnt else 'left_'

    def pick(name: str) -> np.ndarray:
        if chosen_prefix and f'{chosen_prefix}{name}' in raw:
            return np.asarray(raw[f'{chosen_prefix}{name}'])
        return np.asarray(raw[name])

    out: dict[str, np.ndarray] = dict(
        keypoints_3d_canonical = pick('keypoints_3d_canonical').astype(np.float32),
        keypoints_2d = pick('keypoints_2d').astype(np.float32),
        bboxes = pick('bboxes').astype(np.float32),
        detected = pick('detected').astype(bool),
        fps = np.asarray(raw.get('fps', 30.0), dtype = np.float32)
    )
    if 'mano_rest_joints' in raw:
        out['mano_rest_joints'] = np.asarray(
            raw['mano_rest_joints'], dtype = np.float32
        )
    return out

def align_keypoints_to_hand_frame(
    model: Any,
    spec: HandAssetSpec,
    keypoints_3d: np.ndarray,
    mano_rest_joints: np.ndarray | None = None
) -> np.ndarray:
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def body_pos(name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return np.asarray(data.xpos[bid], dtype = np.float64)

    spans = spec.finger_spans or spec.retarget_bones
    up_hand = np.mean(
        [body_pos(rt) - body_pos(rm) for rm, rt, _, _ in spans],
        axis = 0
    )

    if exists(spec.palm_across_bodies):
        across_hand = (
            body_pos(spec.palm_across_bodies[0]) - body_pos(spec.palm_across_bodies[1])
        )
        hum_a, hum_b = 5, 17
    elif len(spans) >= 2:
        across_hand = body_pos(spans[0][0]) - body_pos(spans[-1][0])
        hum_a, hum_b = spans[0][2], spans[-1][2]
    else:
        across_hand = np.array([1.0, 0.0, 0.0], dtype = np.float64)
        hum_a, hum_b = 5, 17

    rot_hand = palm_basis(up_hand, across_hand)

    if exists(mano_rest_joints):
        ref = np.asarray(mano_rest_joints, dtype = np.float64)
    else:
        span_lengths = sum(
            np.linalg.norm(keypoints_3d[:, ht] - keypoints_3d[:, hm], axis = -1)
            for _, _, hm, ht in spans
        )
        open_idx = int(np.argmax(span_lengths))
        ref = np.asarray(keypoints_3d[open_idx], dtype = np.float64)

    up_hum = np.mean([ref[ht] - ref[hm] for _, _, hm, ht in spans], axis = 0)
    across_hum = ref[hum_a] - ref[hum_b]
    rot_hum = palm_basis(up_hum, across_hum)

    pts = np.asarray(keypoints_3d, dtype = np.float64)
    aligned = (pts - pts[:, :1]) @ (rot_hand @ rot_hum.T).T
    return aligned.astype(np.float32)

def retarget_keypoints_to_hand(
    model: Any,
    spec: HandAssetSpec,
    keypoints_3d: np.ndarray,
    *,
    mano_rest_joints: np.ndarray | None = None,
    fps: float = 30.0,
    retarget_steps: int = 200,
    retarget_lr: float = 0.05,
    retarget_smooth_weight: float = 0.12
) -> dict[str, np.ndarray]:
    import torch
    import torch.nn.functional as F
    from supermimic_pytorch import ForwardKinematics
    from torch import as_tensor

    pts_hand = align_keypoints_to_hand_frame(
        model, spec, keypoints_3d, mano_rest_joints = mano_rest_joints
    )

    bones = spec.retarget_bones
    tracked = sorted({b for a, b_name, _, _ in bones for b in (a, b_name)})
    body_to_idx = {name: i for i, name in enumerate(tracked)}

    orig_idx = [body_to_idx[a] for a, _, _, _ in bones]
    task_idx = [body_to_idx[b] for _, b, _, _ in bones]
    hum_orig = [a for _, _, a, _ in bones]
    hum_task = [b for _, _, _, b in bones]

    fk = ForwardKinematics.from_mujoco(model, tracked_body_names = tracked)
    target_dirs = F.normalize(
        as_tensor(pts_hand[:, hum_task] - pts_hand[:, hum_orig], dtype = torch.float32),
        dim = -1
    )

    low_np, high_np = joint_bounds(model)
    low = as_tensor(low_np, dtype = torch.float32)
    high = as_tensor(high_np, dtype = torch.float32)
    mid = 0.5 * (low + high)

    q = mid[None, :].expand(len(pts_hand), -1).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([q], lr = retarget_lr)
    final_cos = 0.0

    for _ in range(max(1, retarget_steps)):
        pos = fk(q)['body_pos']
        pred_dirs = F.normalize(pos[:, task_idx] - pos[:, orig_idx], dim = -1)
        cos_sim = (pred_dirs * target_dirs).sum(dim = -1)
        smooth_term = (
            (q[1:] - q[:-1]).square().mean() * retarget_smooth_weight
            if len(q) > 1
            else 0.0
        )
        loss = (1.0 - cos_sim).mean() + smooth_term

        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            q.clamp_(low, high)
        final_cos = float(cos_sim.mean().item())

    q_ref = q.detach().numpy().astype(np.float32)
    qvel_ref = (
        np.gradient(q_ref, 1.0 / max(1.0, float(fps)), axis = 0).astype(np.float32)
        if len(q_ref) > 1
        else np.zeros_like(q_ref)
    )
    fk_tips = ForwardKinematics.from_mujoco(model, tracked_body_names = spec.tip_bodies)
    tips_ref = fk_tips(as_tensor(q_ref))['body_pos'].detach().numpy().astype(np.float32)

    return dict(
        qpos = q_ref,
        qvel = qvel_ref,
        tips = tips_ref,
        pts_hand = pts_hand,
        mean_bone_cos = np.array(final_cos, dtype = np.float32),
        fps = np.array(fps, dtype = np.float32)
    )

# multi-clip MuJoCo hand environments

class MultiClipHandEnvs:
    def __init__(
        self,
        model: Any,
        clips: Sequence[RetargetedClip],
        mean: np.ndarray,
        std: np.ndarray,
        device: Any,
        *,
        substeps: int = 8,
        num_envs: int = 16,
        horizon: int = 64,
        goal_window: int = 8,
        rsi_pos_noise: float = 0.03,
        rsi_vel_scale_min: float = 0.5,
        is_eval: bool = False
    ) -> None:
        import mujoco
        import torch
        from supermimic_pytorch import HistoryWindow
        from torch import as_tensor

        assert len(clips) > 0, 'Need at least one retargeted clip.'
        self.model = model
        self.clips = list(clips)
        self.mean = mean
        self.std = std
        self.device = device
        self.substeps = max(1, int(substeps))
        self.rsi_pos_noise = rsi_pos_noise
        self.rsi_vel_scale_min = rsi_vel_scale_min
        self.is_eval = is_eval

        self.jnt_low, self.jnt_high = joint_bounds(model)
        self.ctrl_low, self.ctrl_high = action_ctrl_bounds(model)

        self.num_envs = 1 if is_eval else num_envs
        self.qpos = np.concatenate(
            [c.qpos for c in self.clips], axis = 0
        ).astype(np.float32)
        self.qvel = np.concatenate(
            [c.qvel for c in self.clips], axis = 0
        ).astype(np.float32)
        self.tips_np = np.concatenate(
            [c.tips for c in self.clips], axis = 0
        ).astype(np.float32)
        self.total_frames = len(self.qpos)

        self.refs = as_tensor(self.qpos, device = device)
        self.tips = as_tensor(self.tips_np, device = device)

        gw = HistoryWindow(goal_window, model.nq, future = True, pad_mode = 'replicate')
        goal_chunks = []
        clip_starts: list[int] = []
        valid_starts: list[int] = []
        frame_clip_end = np.empty(self.total_frames, dtype = np.int64)

        offset = 0
        for clip in self.clips:
            n = clip.num_frames
            clip_starts.append(offset)
            frame_clip_end[offset : offset + n] = offset + n - 1

            c_goals = gw(self.refs[offset + 1 : offset + n][None])[0]
            goal_chunks.append(torch.cat((c_goals, c_goals[-1:]), dim = 0))

            max_local = max(1, n - min(horizon, max(1, n - 2)) - 1)
            valid_starts.extend(range(offset, offset + max_local))
            offset += n

        self.clip_starts = np.asarray(clip_starts, dtype = np.int64)
        self.frame_clip_end_np = frame_clip_end
        self.frame_clip_end = as_tensor(frame_clip_end, device = device)
        self.valid_starts = np.asarray(valid_starts, dtype = np.int64)
        self.goal_windows = torch.cat(goal_chunks, dim = 0)

        self.horizon = (self.clips[0].num_frames - 1) if is_eval else horizon
        self.datas = [mujoco.MjData(model) for _ in range(self.num_envs)]
        self.frames = np.zeros(self.num_envs, dtype = np.int64)
        self.steps = np.zeros(self.num_envs, dtype = np.int64)
        self.states = np.zeros((self.num_envs, 2 * model.nq), dtype = np.float32)

        for i in range(self.num_envs):
            self.reset(i)

    def reset(self, index: int, *, clip_idx: int | None = None) -> None:
        import mujoco

        frame = (
            int(self.clip_starts[default(clip_idx, 0)])
            if self.is_eval
            else int(np.random.choice(self.valid_starts))
        )
        data = self.datas[index]
        mujoco.mj_resetData(self.model, data)

        noise = (
            0.0
            if self.is_eval
            else np.random.normal(0.0, self.rsi_pos_noise, self.model.nq)
        )
        vel_scale = (
            1.0
            if self.is_eval
            else float(np.random.uniform(self.rsi_vel_scale_min, 1.0))
        )
        data.qpos[:] = np.clip(self.qpos[frame] + noise, self.jnt_low, self.jnt_high)
        data.qvel[:] = self.qvel[frame] * vel_scale
        mujoco.mj_forward(self.model, data)

        self.frames[index] = frame
        self.steps[index] = 0
        self.states[index] = np.concatenate((data.qpos, data.qvel))

    def normalize(self, states: np.ndarray | None = None) -> np.ndarray:
        return (default(states, self.states) - self.mean) / self.std

    def goals(self) -> Any:
        from torch import as_tensor

        return self.goal_windows[as_tensor(self.frames, device = self.device)]

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        next_states = np.empty_like(self.states)
        dones = np.zeros(self.num_envs, dtype = bool)

        for i, data in enumerate(self.datas):
            data.ctrl[:] = scale_actions_to_ctrl(
                actions[i], self.ctrl_low, self.ctrl_high
            )
            mujoco.mj_step(self.model, data, nstep = self.substeps)
            next_states[i] = np.concatenate((data.qpos, data.qvel))
            self.frames[i] += 1
            self.steps[i] += 1

            clip_end = int(
                self.frame_clip_end_np[min(self.frames[i] - 1, self.total_frames - 1)]
            )
            if self.steps[i] >= self.horizon or self.frames[i] >= clip_end:
                dones[i] = True
                if not self.is_eval:
                    self.reset(i)
            else:
                self.states[i] = next_states[i]

        return next_states, dones

# tracking actor & analytical FK reward

def build_tracking_actor(
    dim_state: int,
    dim_action: int,
    dim_ref: int,
    *,
    obs_window: int = 2,
    action_window: int = 1,
    goal_window: int = 8,
    dim_hidden: int = 256,
    depth: int = 3,
    dim_latent: int = 4
) -> Any:
    import torch
    from einops import rearrange
    from supermimic_pytorch import HistoryWindow
    from torch.nn import Module, SiLU, init
    from torch_einops_utils import pad_right_at_dim, safe_cat
    from torch_einops_utils.shape import size
    from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

    class TrackingActor(Module):
        def __init__(self) -> None:
            super().__init__()
            self.dim_action = dim_action
            self.obs_history = HistoryWindow(
                obs_window, dim_state, pad_mode = 'replicate'
            )
            self.action_history = HistoryWindow(
                action_window, dim_action, lag = 1, pad_mode = 'zero'
            )
            self.goal_window = HistoryWindow(
                goal_window, dim_ref, future = True, pad_mode = 'replicate'
            )

            self.dim_in = (
                obs_window * dim_state
                + action_window * dim_action
                + goal_window * dim_ref
                + dim_latent
            )
            self.net = NormedMLP(
                self.dim_in,
                *([dim_hidden] * depth),
                dim_action,
                activation = SiLU()
            )
            init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
            init.zeros_(self.net.layers[-1][0].bias)

        def forward(self, x: Any) -> Any:
            if isinstance(x, (list, tuple)):
                x = torch.cat(x, dim = -1)
            pad = self.dim_in - size(x, '... [d]')
            if pad > 0:
                x = pad_right_at_dim(x, pad, dim = -1)
            return self.net(x).tanh()

        def step_policy(
            self,
            state: Any,
            goals: Any,
            caches: tuple[Any, Any],
            *,
            noise: float = 0.0,
            random: bool = False
        ) -> tuple[Any, tuple[Any, Any]]:
            obs_cache, act_cache = caches
            obs, obs_cache = self.obs_history.step(state, obs_cache)
            past_act = self.action_history.read(act_cache)

            if random:
                act = torch.empty(
                    (len(state), self.dim_action), device = state.device
                ).uniform_(-1.0, 1.0)
            else:
                features = [
                    rearrange(t, 'b w d -> b (w d)') for t in (obs, past_act, goals)
                ]
                act = self(safe_cat(features, dim = -1))
                if noise > 0.0:
                    act = (act + torch.randn_like(act) * noise).clamp(-1.0, 1.0)

            return act, (obs_cache, self.action_history.push(act, act_cache))

    return TrackingActor()

def make_hand_reward(
    model: Any,
    tip_bodies: Sequence[str],
    mean: Any = None,
    std: Any = None,
    *,
    joint_std: float = 0.25,
    joint_weight: float = 2.0,
    tip_std: float = 0.018,
    tip_weight: float = 3.0,
    joint_limit_margin: float = 0.02,
    joint_limit_weight: float = -0.5,
    action_smoothness_weight: float = -0.01
) -> Any:
    import torch
    from supermimic_pytorch import (
        ActionSmoothnessTerm,
        AnalyticalReward,
        ForwardKinematics,
        JointLimitPenalty,
        TrackingTerm,
    )

    nq = int(model.nq)
    low, high = joint_bounds(model)
    fk_tips = ForwardKinematics.from_mujoco(
        model, tracked_body_names = tuple(tip_bodies)
    )

    def state_transform(state: Any) -> dict[str, Any]:
        raw = (
            state * std.to(state) + mean.to(state)
            if exists(mean) and exists(std)
            else state
        )
        q = raw[..., :nq]
        return dict(joint_pos = q, body_pos = fk_tips(q)['body_pos'])

    terms: dict[str, Any] = dict(
        joint_pos = TrackingTerm(
            'joint_pos',
            std = joint_std,
            weight = joint_weight,
            dim_weights = torch.full((nq,), 1.0 / nq)
        ),
        joint_limit = JointLimitPenalty(
            low - joint_limit_margin,
            high + joint_limit_margin,
            key = 'joint_pos',
            weight = joint_limit_weight
        ),
        action_smoothness = ActionSmoothnessTerm(weight = action_smoothness_weight)
    )

    if tip_weight > 0.0 and len(tip_bodies) > 0:
        terms['fingertips'] = TrackingTerm(
            'body_pos', std = tip_std, weight = tip_weight, reduce_items = True
        )

    return AnalyticalReward(terms, state_transform = state_transform)

# evaluation

def evaluate_clips(
    model: Any,
    clips: Sequence[RetargetedClip],
    mean: np.ndarray,
    std: np.ndarray,
    actor: Any,
    raw_reward_fn: Any,
    device: Any,
    *,
    substeps: int = 8,
    goal_window: int = 8
) -> dict[str, Any]:
    import torch
    from torch import as_tensor

    per_clip: list[dict[str, Any]] = []
    with torch.no_grad():
        for clip in clips:
            env = MultiClipHandEnvs(
                model,
                [clip],
                mean,
                std,
                device,
                substeps = substeps,
                goal_window = goal_window,
                is_eval = True
            )
            env.reset(0, clip_idx = 0)
            caches = (None, actor.action_history.init_cache(1, device = device))
            states: list[np.ndarray] = []
            actions: list[np.ndarray] = []

            for _ in range(env.horizon):
                act, caches = actor.step_policy(
                    as_tensor(env.normalize(), device = device),
                    env.goals(),
                    caches
                )
                next_state, _ = env.step(act.cpu().numpy())
                states.append(next_state[0])
                actions.append(act[0].cpu().numpy())

            states_arr = np.asarray(states, dtype = np.float32)
            states_t = as_tensor(states_arr, device = device)[None]
            actions_t = as_tensor(
                np.asarray(actions, dtype = np.float32), device = device
            )[None]
            ref_q = env.refs[1 : env.horizon + 1][None]
            ref_tips = env.tips[1 : env.horizon + 1][None]

            rewards = raw_reward_fn(
                states_t,
                dict(joint_pos = ref_q, body_pos = ref_tips),
                actions = actions_t
            )
            pred_tips = raw_reward_fn.state_transforms[0](states_t)['body_pos']

            per_clip.append(
                dict(
                    name = clip.name,
                    track = float(rewards.mean().item() / MAX_EVAL_REWARD),
                    q_rmse = float(
                        (states_t[..., :model.nq] - ref_q).square().mean().sqrt().item()
                    ),
                    tip_mm = float(
                        (pred_tips - ref_tips).norm(dim = -1).mean().item() * 1000.0
                    ),
                    qpos = states_arr[:, :model.nq]
                )
            )

    return dict(
        track = float(np.mean([r['track'] for r in per_clip])),
        q_rmse = float(np.mean([r['q_rmse'] for r in per_clip])),
        tip_mm = float(np.mean([r['tip_mm'] for r in per_clip])),
        per_clip = per_clip
    )

# rendering & convergence plotting

def _add_banner(
    frames: list[np.ndarray],
    title: str,
    subtitle: str,
    accent: tuple[int, int, int]
) -> list[np.ndarray]:
    bar = Image.new('RGB', (frames[0].shape[1], 48), (15, 23, 42))
    draw = ImageDraw.Draw(bar)
    font_title = ImageFont.load_default(size = 13)
    font_sub = ImageFont.load_default(size = 11)
    draw.text((10, 6), title, fill = (248, 250, 252), font = font_title)
    draw.text((10, 25), subtitle, fill = (203, 213, 225), font = font_sub)
    draw.rectangle((0, 45, bar.width, 48), fill = accent)
    bar_arr = np.asarray(bar)
    return [np.concatenate((bar_arr, frame), axis = 0) for frame in frames]

def _smooth_hand_crops(
    frames: list[np.ndarray],
    bboxes: np.ndarray,
    render_size: int,
    ema: float = 0.85
) -> list[np.ndarray]:
    height, width = frames[0].shape[:2]
    valid = (bboxes[:, 2] > bboxes[:, 0]) & (bboxes[:, 3] > bboxes[:, 1])

    if np.any(valid):
        b = bboxes[valid]
        side = float(
            min(
                height,
                width,
                max(
                    float(
                        np.percentile(
                            np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]), 90
                        )
                    ) * 2.1,
                    min(height, width) * 0.45
                )
            )
        )
        cx = float(np.median(0.5 * (b[:, 0] + b[:, 2])))
        cy = float(np.median(0.5 * (b[:, 1] + b[:, 3])))
    else:
        cx, cy, side = width * 0.5, height * 0.5, float(min(height, width))

    s = max(2, int(round(min(side, width, height))))
    half = side * 0.5
    crops: list[np.ndarray] = []

    for i, frame in enumerate(frames):
        if i < len(bboxes) and valid[i]:
            tx = float(0.5 * (bboxes[i, 0] + bboxes[i, 2]))
            ty = float(0.5 * (bboxes[i, 1] + bboxes[i, 3]))
            cx = tx if i == 0 else ema * cx + (1.0 - ema) * tx
            cy = ty if i == 0 else ema * cy + (1.0 - ema) * ty

        x1 = int(round(max(0.0, min(width - s, cx - half))))
        y1 = int(round(max(0.0, min(height - s, cy - half))))
        crop = frame[y1 : y1 + s, x1 : x1 + s]
        crops.append(
            np.asarray(
                Image.fromarray(crop).resize(
                    (render_size, render_size), Image.Resampling.BILINEAR
                )
            )
        )

    return crops

def _configure_camera(model: Any, spec: HandAssetSpec) -> Any:
    import mujoco

    cam = mujoco.MjvCamera()
    cam_cfg = spec.camera or {}
    lookat = cam_cfg.get('lookat')
    if isinstance(lookat, (list, tuple)) and len(lookat) == 3:
        cam.lookat[:] = [float(v) for v in lookat]
    else:
        cam.lookat[:] = model.stat.center
    cam.distance = float(
        cam_cfg.get('distance', max(0.25, float(model.stat.extent) * 2.2))
    )
    cam.elevation = float(cam_cfg.get('elevation', -10.0))
    cam.azimuth = float(cam_cfg.get('azimuth', 90.0))
    return cam

def render_eval_comparison_mp4(
    model: Any,
    spec: HandAssetSpec,
    eval_clips: Sequence[RetargetedClip],
    eval_results: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    render_size: int = 320
) -> Path:
    import imageio
    import mujoco

    from hub.processors.wilor_hands import draw_wilor_overlay, pad_even

    renderer = mujoco.Renderer(model, height = render_size, width = render_size)
    data = mujoco.MjData(model)
    cam = _configure_camera(model, spec)
    all_frames: list[np.ndarray] = []

    try:
        for clip, res in zip(eval_clips, eval_results):
            q_mimic = res['qpos']
            n = len(q_mimic)
            if n == 0:
                continue

            src_indices = [int(clip.source_frames[1 + i]) for i in range(n)]
            needed = set(src_indices)
            max_src = max(needed)
            raw_map: dict[int, np.ndarray] = {}

            if clip.video_path.is_file():
                reader = imageio.get_reader(str(clip.video_path))
                try:
                    for idx, frame in enumerate(reader):
                        if idx in needed:
                            raw_map[idx] = np.asarray(frame[..., :3], dtype = np.uint8)
                        if idx >= max_src:
                            break
                finally:
                    reader.close()

            if len(raw_map) == len(needed):
                overlay_raw = [
                    draw_wilor_overlay(
                        raw_map[src_indices[i]],
                        [(
                            'right',
                            clip.kp2d[1 + i],
                            clip.bboxes[1 + i],
                            bool(clip.detected[1 + i])
                        )]
                    )
                    for i in range(n)
                ]
                panel_video = _smooth_hand_crops(
                    overlay_raw, clip.bboxes[1 : 1 + n], render_size
                )
            else:
                panel_video = [
                    np.full(
                        (render_size, render_size, 3),
                        (15, 23, 42),
                        dtype = np.uint8
                    )
                    for _ in range(n)
                ]

            def render_seq(qs: np.ndarray) -> list[np.ndarray]:
                rendered: list[np.ndarray] = []
                for q in qs:
                    data.qpos[:] = q
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera = cam)
                    rendered.append(renderer.render())
                return rendered

            label = clip.name.replace('_eval', '')
            p1 = _add_banner(
                panel_video,
                f'Video + WiLoR ({label})',
                f'MANO 3D ({100.0 * float(clip.detected.mean()):.0f}% det)',
                (22, 163, 74)
            )
            p2 = _add_banner(
                render_seq(clip.qpos[1 : 1 + n]),
                f'Retargeted -> {spec.slug}',
                f'Differentiable FK (cos {clip.mean_bone_cos:.3f})',
                (100, 116, 139)
            )
            p3 = _add_banner(
                render_seq(q_mimic),
                f'SuperMimic ({spec.slug})',
                (
                    f'Track {res["track"]:.3f} | '
                    f'Tips {res["tip_mm"]:.1f}mm | '
                    f'RMSE {res["q_rmse"]:.3f}'
                ),
                (37, 99, 235)
            )

            divider = np.full((p1[0].shape[0], 4, 3), (15, 23, 42), dtype = np.uint8)
            for a, b, c in zip(p1, p2, p3):
                combined = np.concatenate((a, divider, b, divider, c), axis = 1)
                all_frames.append(pad_even(combined))
    finally:
        renderer.close()

    output_path.parent.mkdir(parents = True, exist_ok = True)
    fps = max(1.0, float(eval_clips[0].fps)) if eval_clips else 15.0
    writer = imageio.get_writer(
        str(output_path),
        fps = fps,
        codec = 'libx264',
        pixelformat = 'yuv420p',
        macro_block_size = 1,
        ffmpeg_params = ['-movflags', '+faststart']
    )
    try:
        for out_frame in all_frames:
            writer.append_data(out_frame)
    finally:
        writer.close()

    return output_path

def save_convergence_png(
    output_path: Path,
    title: str,
    history: Sequence[tuple[int, float, float, float]]
) -> Path:
    width, height = 960, 380
    img = Image.new('RGB', (width, height), (11, 16, 32))
    draw = ImageDraw.Draw(img)
    font_h = ImageFont.load_default(size = 14)
    font_s = ImageFont.load_default(size = 11)

    draw.text((24, 14), title, fill = (230, 237, 248), font = font_h)

    if not history:
        output_path.parent.mkdir(parents = True, exist_ok = True)
        img.save(str(output_path))
        return output_path

    steps = [row[0] for row in history]
    tracks = [row[1] for row in history]
    tips = [row[2] for row in history]

    max_step = max(1, max(steps))
    min_step = min(steps)
    span_step = max(1, max_step - min_step)

    def draw_panel(
        box: tuple[int, int, int, int],
        panel_title: str,
        values: list[float],
        y_min: float,
        y_max: float,
        color: tuple[int, int, int],
        unit: str
    ) -> None:
        x0, y0, x1, y1 = box
        draw.rectangle(box, fill = (18, 25, 46), outline = (38, 51, 84), width = 1)
        draw.text((x0 + 12, y0 + 8), panel_title, fill = (147, 163, 193), font = font_s)

        px0, py0, px1, py1 = x0 + 52, y0 + 34, x1 - 18, y1 - 28
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = int(round(py1 - frac * (py1 - py0)))
            draw.line(((px0, gy), (px1, gy)), fill = (30, 41, 68), width = 1)
            val = y_min + frac * (y_max - y_min)
            draw.text(
                (x0 + 8, gy - 6),
                f'{val:.2f}',
                fill = (147, 163, 193),
                font = font_s
            )

        y_span = max(1e-6, y_max - y_min)
        pts = []
        for s, v in zip(steps, values):
            tx = px0 + (s - min_step) / span_step * (px1 - px0)
            clamped = max(y_min, min(y_max, v))
            ty = py1 - (clamped - y_min) / y_span * (py1 - py0)
            pts.append((tx, ty))

        if len(pts) >= 2:
            draw.line(pts, fill = color, width = 3)
        for px, py in pts:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill = color)

        final_label = f'final: {values[-1]:.3f}{unit}'
        draw.text((px1 - 115, y0 + 8), final_label, fill = color, font = font_s)
        draw.text(
            (px0, y1 - 18),
            f'env steps: {min_step} -> {max_step}',
            fill = (147, 163, 193),
            font = font_s
        )

    draw_panel(
        (24, 48, 468, 356),
        'Tracking Return (0 - 1)',
        tracks,
        0.0,
        1.05,
        (96, 165, 250),
        ''
    )
    tip_max = max(20.0, max(tips) * 1.15)
    draw_panel(
        (492, 48, 936, 356),
        'Mean 3D Fingertip Error (mm)',
        tips,
        0.0,
        tip_max,
        (52, 211, 153),
        ' mm'
    )

    output_path.parent.mkdir(parents = True, exist_ok = True)
    img.save(str(output_path))
    return output_path

# main end-to-end training entrypoint

def train_supermimic_policy(
    spec: HandAssetSpec,
    clip_sources: Sequence[VideoClipSource],
    output_dir: Path,
    *,
    config: SuperMimicTrainConfig | None = None,
    checkpoint_dir: Path | None = None,
    export_dir: Path | None = None,
    run_tag: str = ''
) -> SuperMimicTrainResult:
    import mujoco
    import torch
    from ema_pytorch import EMA
    from memmap_replay_buffer import StreamReplayBuffer
    from supermimic_pytorch import (
        Critic,
        SuperMimic,
        WorldModel,
        WorldModelTrainer,
    )
    from torch import as_tensor
    from torch.nn import SiLU
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch_einops_utils import temp_eval

    cfg = default(config, SuperMimicTrainConfig())
    if not clip_sources:
        raise ValueError(
            'At least one processed video with wilor_hands.npz is required.'
        )

    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = resolve_train_device(cfg.device)

    output_dir.mkdir(parents = True, exist_ok = True)

    # load WiLoR tracks & determine simulation FPS
    loaded_tracks: list[tuple[VideoClipSource, dict[str, np.ndarray]]] = []
    for src in clip_sources:
        track = load_wilor_track(src.wilor_npz_path, hand_side = cfg.hand_side)
        det = track['detected']
        if len(det) < 6 or int(det.sum()) == 0:
            continue
        loaded_tracks.append((src, track))

    if not loaded_tracks:
        raise ValueError(
            'No valid hand trajectories found in selected WiLoR keypoints (.npz).'
        )

    sim_fps = max(float(cfg.control_fps), 1.0)
    model = compile_hand_model(spec, fps = sim_fps)

    # stage 1: differentiable FK retargeting & resampling onto control_fps
    from supermimic_pytorch import ForwardKinematics

    fk_tips = ForwardKinematics.from_mujoco(model, tracked_body_names = spec.tip_bodies)
    raw_clips: list[RetargetedClip] = []

    for src, track in loaded_tracks:
        track_fps = max(1.0, float(track['fps']))
        ret = retarget_keypoints_to_hand(
            model,
            spec,
            track['keypoints_3d_canonical'],
            mano_rest_joints = track.get('mano_rest_joints'),
            fps = track_fps,
            retarget_steps = cfg.retarget_steps,
            retarget_lr = cfg.retarget_lr,
            retarget_smooth_weight = cfg.retarget_smooth_weight
        )

        qpos = ret['qpos']
        kp2d = track['keypoints_2d']
        bboxes = track['bboxes']
        detected = track['detected']
        n_orig = len(qpos)
        stride = max(1, int(src.frame_stride))
        orig_src_frames = np.arange(n_orig, dtype = np.int64) * stride

        if abs(track_fps - sim_fps) > 0.5 and n_orig >= 4:
            duration = (n_orig - 1) / track_fps
            new_n = max(n_orig, int(round(duration * sim_fps)) + 1)
            t_old = np.linspace(0.0, 1.0, n_orig, dtype = np.float64)
            t_new = np.linspace(0.0, 1.0, new_n, dtype = np.float64)

            def interp_arr(arr: np.ndarray) -> np.ndarray:
                flat = arr.reshape(n_orig, -1)
                cols = [
                    np.interp(t_new, t_old, flat[:, j]) for j in range(flat.shape[1])
                ]
                return np.column_stack(cols).reshape((new_n, *arr.shape[1:])).astype(
                    np.float32
                )

            qpos = interp_arr(qpos)
            kp2d = interp_arr(kp2d)
            bboxes = interp_arr(bboxes)
            nearest = np.clip(
                np.round(t_new * (n_orig - 1)).astype(np.int64), 0, n_orig - 1
            )
            detected = detected[nearest]
            source_frames = np.round(
                t_new * float(orig_src_frames[-1])
            ).astype(np.int64)
            qvel = np.gradient(qpos, 1.0 / sim_fps, axis = 0).astype(np.float32)
            tips = fk_tips(as_tensor(qpos))['body_pos'].detach().numpy().astype(
                np.float32
            )
        else:
            source_frames = orig_src_frames
            qvel = ret['qvel']
            tips = ret['tips']

        raw_clips.append(
            RetargetedClip(
                name = src.name,
                video_path = src.video_path,
                source_frames = source_frames,
                qpos = qpos,
                qvel = qvel,
                tips = tips,
                kp2d = kp2d,
                bboxes = bboxes,
                detected = detected,
                fps = sim_fps,
                mean_bone_cos = float(ret['mean_bone_cos']),
                task_label = src.task_label
            )
        )

    retargeted_npz_path = output_dir / 'retargeted.npz'
    np.savez_compressed(
        str(retargeted_npz_path),
        qpos = np.concatenate([c.qpos for c in raw_clips], axis = 0),
        qvel = np.concatenate([c.qvel for c in raw_clips], axis = 0),
        tips = np.concatenate([c.tips for c in raw_clips], axis = 0),
        kp2d = np.concatenate([c.kp2d for c in raw_clips], axis = 0),
        source_frames = np.concatenate([c.source_frames for c in raw_clips], axis = 0),
        bboxes = np.concatenate([c.bboxes for c in raw_clips], axis = 0),
        detected = np.concatenate([c.detected for c in raw_clips], axis = 0),
        mean_bone_cos = np.array(
            [c.mean_bone_cos for c in raw_clips], dtype = np.float32
        ),
        clip_lengths = np.array([c.num_frames for c in raw_clips], dtype = np.int32),
        clip_names = np.array([c.name for c in raw_clips], dtype = str),
        video_paths = np.array([str(c.video_path) for c in raw_clips], dtype = str),
        task_labels = np.array([c.task_label for c in raw_clips], dtype = str),
        fps = np.array(sim_fps, dtype = np.float32)
    )

    # split train / held-out eval safely even on short clips
    train_clips: list[RetargetedClip] = []
    eval_clips: list[RetargetedClip] = []
    held_out_eval = True

    for clip in raw_clips:
        split = int(clip.num_frames * cfg.split_frac)
        if split >= 16 and (clip.num_frames - split) >= 12:
            train_clips.append(clip.slice(0, split, '_train'))
            eval_clips.append(clip.slice(split, clip.num_frames, '_eval'))
        else:
            held_out_eval = False
            train_clips.append(clip)
            eval_clips.append(clip)

    min_train_len = min(c.num_frames for c in train_clips)
    min_eval_len = min(c.num_frames for c in eval_clips)
    eff_env_horizon = max(4, min(cfg.env_horizon, min_train_len - 2))
    eff_wm_horizon = max(2, min(cfg.wm_horizon, eff_env_horizon))
    eff_imag_horizon = max(2, min(cfg.imag_horizon, max(2, min_train_len - 1)))
    eff_goal_window = max(
        2, min(cfg.goal_window, max(2, min(min_train_len, min_eval_len) - 1))
    )

    nq = int(model.nq)
    nu = int(model.nu)
    dim_state = 2 * nq
    ctrl_low, ctrl_high = action_ctrl_bounds(model)

    mean, std = norm_stats(
        np.concatenate([c.qpos for c in train_clips], axis = 0),
        np.concatenate([c.qvel for c in train_clips], axis = 0)
    )

    train_envs = MultiClipHandEnvs(
        model,
        train_clips,
        mean,
        std,
        dev,
        substeps = spec.substeps,
        num_envs = cfg.num_envs,
        horizon = eff_env_horizon,
        goal_window = eff_goal_window,
        rsi_pos_noise = cfg.rsi_pos_noise,
        rsi_vel_scale_min = cfg.rsi_vel_scale_min
    )

    # stage 2: SuperMimic world model + tracking policy training
    active_latent_dim = (
        cfg.dim_explorative_latent if cfg.num_explorative_rollouts > 1 else 0
    )

    actor = build_tracking_actor(
        dim_state,
        nu,
        nq,
        obs_window = cfg.obs_window,
        action_window = cfg.action_window,
        goal_window = eff_goal_window,
        dim_hidden = cfg.actor_dim_hidden,
        depth = cfg.actor_depth,
        dim_latent = active_latent_dim
    ).to(dev)

    ema_actor = EMA(
        actor,
        beta = cfg.ema_actor_decay,
        include_online_model = False,
        update_after_step = 0,
        update_every = 1
    ).to(dev)

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = nu,
        dim_sim_context = 0,
        dim_hiddens = cfg.wm_dim_hiddens,
        activation = SiLU(),
        normed_mlp = True,
        pred_terminal = False,
        rollout_loss_decay = cfg.wm_rollout_loss_decay,
        state_noise_scale = cfg.wm_state_noise_scale
    ).to(dev)

    critic = (
        Critic(
            dim_state = dim_state,
            dim_goal = nq,
            dim_sim_context = 0,
            dim_hiddens = cfg.critic_dim_hiddens,
            activation = SiLU(),
            normed_mlp = True
        ).to(dev)
        if cfg.use_critic
        else None
    )

    reward_fn = make_hand_reward(
        model,
        spec.tip_bodies,
        as_tensor(mean, device = dev),
        as_tensor(std, device = dev),
        joint_std = cfg.joint_reward_std,
        joint_weight = cfg.joint_reward_weight,
        tip_std = cfg.tip_reward_std,
        tip_weight = cfg.tip_reward_weight,
        joint_limit_margin = cfg.joint_limit_margin,
        joint_limit_weight = cfg.joint_limit_weight,
        action_smoothness_weight = cfg.action_smoothness_weight
    ).to(dev)

    raw_reward_fn = make_hand_reward(model, spec.tip_bodies).to(dev)

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = cfg.use_critic,
        critic_ema_decay = cfg.critic_ema_decay,
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        goal_window = actor.goal_window,
        reward_fn = reward_fn,
        discount_factor = cfg.discount_factor,
        num_explorative_rollouts = cfg.num_explorative_rollouts,
        dim_explorative_latent = active_latent_dim,
        explorative_latent_scale = (
            cfg.explorative_latent_scale_start if active_latent_dim > 0 else 0.0
        )
    ).to(dev)

    wm_trainer = WorldModelTrainer(
        world_model,
        lr = cfg.wm_lr,
        weight_decay = cfg.wm_weight_decay,
        lr_end = cfg.wm_lr_end,
        total_steps = max(
            1, cfg.warmup_wm_updates + cfg.num_iterations * cfg.wm_updates
        ),
        max_grad_norm = cfg.grad_clip_norm
    )
    actor_opt = AdamW(
        actor.parameters(),
        lr = cfg.actor_lr,
        betas = (0.9, 0.95),
        weight_decay = cfg.weight_decay
    )
    actor_sched = CosineAnnealingLR(
        actor_opt,
        T_max = max(1, cfg.num_iterations * cfg.policy_updates),
        eta_min = cfg.actor_lr_end
    )
    critic_opt = (
        AdamW(critic.parameters(), lr = cfg.critic_lr, weight_decay = cfg.weight_decay)
        if exists(critic)
        else None
    )

    buffer = StreamReplayBuffer(
        num_streams = train_envs.num_envs,
        capacity = cfg.buffer_capacity,
        fields = dict(
            state = ('float', dim_state),
            action = ('float', nu),
            next_state = ('float', dim_state),
            frame = 'int'
        )
    )

    caches = (None, actor.action_history.init_cache(train_envs.num_envs, device = dev))
    total_steps = 0
    history: list[tuple[int, float, float, float]] = []

    def collect(steps: int, *, noise: float = 0.0, random: bool = False) -> None:
        nonlocal caches, total_steps

        with temp_eval(actor), torch.no_grad():
            for _ in range(steps):
                norm_states = train_envs.normalize()
                frames = train_envs.frames.copy()

                act, caches = actor.step_policy(
                    as_tensor(norm_states, device = dev),
                    train_envs.goals(),
                    caches,
                    noise = noise,
                    random = random
                )
                act_np = act.cpu().numpy()
                next_states, dones = train_envs.step(act_np)
                norm_next = train_envs.normalize(next_states)

                for i in range(train_envs.num_envs):
                    buffer.store_step(
                        i,
                        state = norm_states[i],
                        action = act_np[i],
                        next_state = norm_next[i],
                        frame = int(frames[i])
                    )
                    if dones[i]:
                        buffer.end_episode(i)

                total_steps += train_envs.num_envs
                if dones.any():
                    done_t = as_tensor(dones, device = dev)
                    caches = (
                        actor.obs_history.reset(caches[0], done_t),
                        actor.action_history.reset(caches[1], done_t)
                    )

    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f'joint_{i}'
        for i in range(model.njnt)
    ]

    ckpt_root = default(checkpoint_dir, output_dir)
    ckpt_root.mkdir(parents = True, exist_ok = True)
    ckpt_filename = f'{spec.slug}_supermimic.pt'
    ckpt_path = ckpt_root / ckpt_filename

    def build_checkpoint_payload(metrics: dict[str, Any]) -> dict[str, Any]:
        return dict(
            format = 'crowdego_supermimic_v1',
            actor_state_dict = {
                k: v.detach().cpu()
                for k, v in ema_actor.ema_model.state_dict().items()
            },
            world_model_state_dict = {
                k: v.detach().cpu()
                for k, v in world_model.state_dict().items()
            },
            mean = mean,
            std = std,
            nq = nq,
            nu = nu,
            ctrl_low = ctrl_low,
            ctrl_high = ctrl_high,
            obs_window = cfg.obs_window,
            action_window = cfg.action_window,
            goal_window = eff_goal_window,
            actor_dim_hidden = cfg.actor_dim_hidden,
            actor_depth = cfg.actor_depth,
            dim_latent = active_latent_dim,
            sim_fps = sim_fps,
            joint_names = joint_names,
            hand_asset = spec.to_metadata(),
            source_clips = [c.name for c in raw_clips],
            metrics = dict(
                track = metrics['track'],
                q_rmse = metrics['q_rmse'],
                tip_mm = metrics['tip_mm'],
                mean_bone_cos = float(np.mean([c.mean_bone_cos for c in raw_clips])),
                held_out_eval = held_out_eval
            )
        )

    eff_warmup = max(cfg.warmup_steps, eff_wm_horizon + 4)
    collect(eff_warmup, random = True)
    wm_loss = float(
        wm_trainer.fit(
            buffer,
            max(1, cfg.warmup_wm_updates),
            batch_size = cfg.batch_size,
            horizon = eff_wm_horizon
        )
    )

    with temp_eval(ema_actor.ema_model):
        init_metrics = evaluate_clips(
            model,
            eval_clips,
            mean,
            std,
            ema_actor.ema_model,
            raw_reward_fn,
            dev,
            substeps = spec.substeps,
            goal_window = eff_goal_window
        )
    history.append((
        total_steps,
        init_metrics['track'],
        init_metrics['tip_mm'],
        init_metrics['q_rmse']
    ))

    best_track = init_metrics['track']
    torch.save(build_checkpoint_payload(init_metrics), str(ckpt_path))

    for iteration in range(1, cfg.num_iterations + 1):
        frac = (iteration - 1) / max(1, cfg.num_iterations - 1)
        cur_noise = (
            cfg.action_noise_start
            + (cfg.action_noise_end - cfg.action_noise_start) * frac
        )

        collect(cfg.collect_steps, noise = cur_noise)
        wm_loss = float(
            wm_trainer.fit(
                buffer,
                max(1, cfg.wm_updates),
                batch_size = cfg.batch_size,
                horizon = eff_wm_horizon
            )
        )

        actor.train()
        latent_scale = (
            cosine_anneal(
                cfg.explorative_latent_scale_start,
                cfg.explorative_latent_scale_end,
                frac
            )
            if active_latent_dim > 0
            else 0.0
        )

        for _ in range(cfg.policy_updates):
            seed_batch = buffer.sample(
                cfg.batch_size,
                horizon = 2,
                to_named_tuple = ('state', 'action', 'frame'),
                device = dev
            )
            starts = torch.minimum(
                seed_batch.frame[:, -1].long() + 1,
                train_envs.frame_clip_end[seed_batch.frame[:, -1].long()]
            )

            goals = gather_clip_seq(
                train_envs.refs,
                train_envs.frame_clip_end,
                starts,
                eff_imag_horizon + eff_goal_window
            )
            refs = dict(
                joint_pos = gather_clip_seq(
                    train_envs.refs, train_envs.frame_clip_end, starts, eff_imag_horizon
                ),
                body_pos = gather_clip_seq(
                    train_envs.tips, train_envs.frame_clip_end, starts, eff_imag_horizon
                )
            )
            critic_goals = goals[:, : eff_imag_horizon + 1]

            rollout = supermimic(
                seed_batch.state[:, -1],
                actor_goals = goals,
                references = refs,
                past_obs = seed_batch.state[:, :-1],
                past_actions = seed_batch.action[:, :-1],
                num_rollout_timesteps = eff_imag_horizon,
                explorative_latent_scale = latent_scale
            )

            loss_kwargs = (
                dict(
                    final_state = rollout.states[:, -1],
                    final_goal = critic_goals[:, -1]
                )
                if exists(critic)
                else dict()
            )
            step_optimizer(
                actor_opt,
                supermimic.actor_loss(rollout.rewards, **loss_kwargs),
                actor.parameters(),
                max_norm = cfg.grad_clip_norm,
                clip_value = cfg.actor_grad_clip_value
            )
            actor_sched.step()
            ema_actor.update()

            if exists(critic) and exists(critic_opt):
                for _ in range(cfg.critic_updates):
                    critic_loss = supermimic.critic_loss(
                        rollout.states,
                        rollout.rewards,
                        goals = critic_goals,
                        lam = cfg.gae_lam
                    )
                    step_optimizer(
                        critic_opt,
                        critic_loss,
                        critic.parameters(),
                        max_norm = cfg.grad_clip_norm
                    )
                    supermimic.update_ema()

        if iteration % max(1, cfg.eval_every) == 0 or iteration == cfg.num_iterations:
            with temp_eval(ema_actor.ema_model):
                metrics = evaluate_clips(
                    model,
                    eval_clips,
                    mean,
                    std,
                    ema_actor.ema_model,
                    raw_reward_fn,
                    dev,
                    substeps = spec.substeps,
                    goal_window = eff_goal_window
                )
            history.append(
                (total_steps, metrics['track'], metrics['tip_mm'], metrics['q_rmse'])
            )
            if metrics['track'] >= best_track:
                best_track = metrics['track']
                torch.save(build_checkpoint_payload(metrics), str(ckpt_path))

    # load best checkpoint for final eval + rendering
    best_saved = torch.load(str(ckpt_path), map_location = dev, weights_only = False)
    ema_actor.ema_model.load_state_dict(best_saved['actor_state_dict'])

    with temp_eval(ema_actor.ema_model):
        final = evaluate_clips(
            model,
            eval_clips,
            mean,
            std,
            ema_actor.ema_model,
            raw_reward_fn,
            dev,
            substeps = spec.substeps,
            goal_window = eff_goal_window
        )

    # export .pt copy to user-specified / configured directory if requested
    exported_path: Path | None = None
    if exists(export_dir):
        export_root = export_dir.expanduser().resolve()
        export_root.mkdir(parents = True, exist_ok = True)
        prefix = f'{run_tag}_' if run_tag else ''
        candidate = export_root / f'{prefix}{ckpt_filename}'
        if candidate.resolve() != ckpt_path.resolve():
            shutil.copy2(ckpt_path, candidate)
        exported_path = candidate

    # render eval rollout video & convergence curve
    eval_video_path: Path | None = None
    render_warning = ''
    if cfg.render_eval_video:
        try:
            eval_video_path = render_eval_comparison_mp4(
                model,
                spec,
                eval_clips,
                final['per_clip'],
                output_dir / 'supermimic_eval.mp4',
                render_size = cfg.render_size
            )
        except Exception as exc:
            render_warning = f'{type(exc).__name__}: {exc}'

    convergence_png_path = save_convergence_png(
        output_dir / 'convergence.png',
        f'SuperMimic ({spec.name}) - {len(raw_clips)} clip(s)',
        history
    )

    elapsed = round(time.perf_counter() - t0, 2)
    mean_bone_cos = float(np.mean([c.mean_bone_cos for c in raw_clips]))
    ckpt_kb = round(ckpt_path.stat().st_size / 1024.0, 1)

    metrics_payload = dict(
        hand_asset = spec.to_metadata(),
        device = str(dev),
        nq = nq,
        nu = nu,
        num_clips = len(raw_clips),
        train_frames = sum(c.num_frames for c in train_clips),
        eval_frames = sum(c.num_frames for c in eval_clips),
        held_out_eval = held_out_eval,
        mean_bone_cos = round(mean_bone_cos, 4),
        init_track = round(init_metrics['track'], 4),
        final_track = round(final['track'], 4),
        init_tip_mm = round(init_metrics['tip_mm'], 2),
        final_tip_mm = round(final['tip_mm'], 2),
        final_q_rmse = round(final['q_rmse'], 4),
        final_wm_loss = round(wm_loss, 5),
        env_steps = total_steps,
        checkpoint_size_kb = ckpt_kb,
        saved_pt_path = str(default(exported_path, ckpt_path)),
        history = [
            dict(
                steps = s,
                track = round(tr, 4),
                tip_mm = round(mm, 2),
                q_rmse = round(qr, 4)
            )
            for s, tr, mm, qr in history
        ],
        per_clip = [
            {k: v for k, v in item.items() if k != 'qpos'}
            for item in final['per_clip']
        ],
        elapsed_seconds = elapsed
    )
    metrics_json_path = output_dir / 'metrics.json'
    metrics_json_path.write_text(json.dumps(metrics_payload, indent = 2))

    summary: dict[str, Any] = dict(
        hand_asset = spec.slug,
        dof = nq,
        device = str(dev),
        clips = len(raw_clips),
        retarget_bone_cos = round(mean_bone_cos, 4),
        track_return = f'{init_metrics["track"]:.3f} -> {final["track"]:.3f}',
        tip_error_mm = f'{init_metrics["tip_mm"]:.1f} -> {final["tip_mm"]:.1f}',
        q_rmse_rad = round(final['q_rmse'], 4),
        held_out_eval = held_out_eval,
        env_steps = total_steps,
        checkpoint_kb = ckpt_kb,
        saved_pt_path = str(default(exported_path, ckpt_path)),
        elapsed_seconds = elapsed
    )
    if render_warning:
        summary['render_warning'] = render_warning

    return SuperMimicTrainResult(
        summary = summary,
        checkpoint_path = ckpt_path,
        exported_checkpoint_path = exported_path,
        retargeted_npz_path = retargeted_npz_path,
        metrics_json_path = metrics_json_path,
        eval_video_path = eval_video_path,
        convergence_png_path = convergence_png_path
    )

# checkpoint & retargeted clip loaders for downstream VA distillation

def load_supermimic_checkpoint(
    checkpoint_path: Path,
    device: Any
) -> tuple[dict[str, Any], Any]:
    import torch

    payload: dict[str, Any] = torch.load(
        str(checkpoint_path), map_location = device, weights_only = False
    )
    nq = int(payload['nq'])
    nu = int(payload['nu'])
    actor = build_tracking_actor(
        2 * nq,
        nu,
        nq,
        obs_window = int(payload.get('obs_window', 2)),
        action_window = int(payload.get('action_window', 1)),
        goal_window = int(payload.get('goal_window', 8)),
        dim_hidden = int(payload.get('actor_dim_hidden', 256)),
        depth = int(payload.get('actor_depth', 3)),
        dim_latent = int(payload.get('dim_latent', 0))
    ).to(device)
    actor.load_state_dict(payload['actor_state_dict'])
    actor.eval()
    return payload, actor

def load_retargeted_clips(
    retargeted_npz_path: Path,
    *,
    fallback_video_paths: Sequence[Path] = (),
    fallback_task_labels: Sequence[str] = ()
) -> list[RetargetedClip]:
    with np.load(str(retargeted_npz_path), allow_pickle = False) as data:
        qpos_all = np.asarray(data['qpos'], dtype = np.float32)
        qvel_all = np.asarray(data['qvel'], dtype = np.float32)
        tips_all = np.asarray(data['tips'], dtype = np.float32)
        lengths = np.asarray(data['clip_lengths'], dtype = np.int64).reshape(-1)
        cos_all = np.asarray(data['mean_bone_cos'], dtype = np.float32).reshape(-1)
        fps = float(np.asarray(data['fps']).reshape(-1)[0])

        total = len(qpos_all)
        kp2d_all = (
            np.asarray(data['kp2d'], dtype = np.float32)
            if 'kp2d' in data.files
            else np.zeros((total, 21, 2), dtype = np.float32)
        )
        src_frames_all = (
            np.asarray(data['source_frames'], dtype = np.int64)
            if 'source_frames' in data.files
            else np.arange(total, dtype = np.int64)
        )
        bboxes_all = (
            np.asarray(data['bboxes'], dtype = np.float32)
            if 'bboxes' in data.files
            else np.zeros((total, 4), dtype = np.float32)
        )
        detected_all = (
            np.asarray(data['detected'], dtype = bool)
            if 'detected' in data.files
            else np.ones(total, dtype = bool)
        )
        names = (
            [str(x) for x in data['clip_names'].tolist()]
            if 'clip_names' in data.files
            else [f'clip_{i}' for i in range(len(lengths))]
        )
        video_paths = (
            [Path(str(x)) for x in data['video_paths'].tolist()]
            if 'video_paths' in data.files
            else [
                fallback_video_paths[i] if i < len(fallback_video_paths) else Path('')
                for i in range(len(lengths))
            ]
        )
        task_labels = (
            [str(x) for x in data['task_labels'].tolist()]
            if 'task_labels' in data.files
            else [
                fallback_task_labels[i] if i < len(fallback_task_labels) else ''
                for i in range(len(lengths))
            ]
        )

    clips: list[RetargetedClip] = []
    offset = 0
    for idx, length in enumerate(lengths):
        n = int(length)
        end = offset + n
        clips.append(
            RetargetedClip(
                name = names[idx] if idx < len(names) else f'clip_{idx}',
                video_path = video_paths[idx] if idx < len(video_paths) else Path(''),
                source_frames = src_frames_all[offset:end].copy(),
                qpos = qpos_all[offset:end].copy(),
                qvel = qvel_all[offset:end].copy(),
                tips = tips_all[offset:end].copy(),
                kp2d = kp2d_all[offset:end].copy(),
                bboxes = bboxes_all[offset:end].copy(),
                detected = detected_all[offset:end].copy(),
                fps = fps,
                mean_bone_cos = float(cos_all[idx]) if idx < len(cos_all) else 1.0,
                task_label = task_labels[idx] if idx < len(task_labels) else ''
            )
        )
        offset = end

    return clips
