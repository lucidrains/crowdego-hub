from __future__ import annotations

import json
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
from hub.supermimic_trainer import (
    MAX_EVAL_REWARD,
    MultiClipHandEnvs,
    RetargetedClip,
    _add_banner,
    _configure_camera,
    _smooth_hand_crops,
    action_ctrl_bounds,
    joint_bounds,
    load_retargeted_clips,
    load_supermimic_checkpoint,
    make_hand_reward,
    resolve_train_device,
    scale_actions_to_ctrl,
    step_optimizer,
)

# constants

VLA_NUM_TOKENS = 260
VLA_BOS_TOKEN = 1
VLA_PAD_TOKEN = -1
VLA_MAX_TEXT_LEN = 32

# config & result containers

@dataclass(frozen = True, slots = True)
class VLATrainConfig:
    device: str = 'auto'
    seed: int = 42
    obs_source: str = 'sim_render'
    image_size: int = 64
    patch_size: int = 16
    action_chunk_len: int = 4
    exec_horizon: int = 1
    rollouts_per_clip: int = 6
    dagger_rounds: int = 2
    dagger_rollouts_per_clip: int = 3
    rollout_pos_noise: float = 0.05
    rollout_vel_scale_min: float = 0.6
    rollout_action_noise: float = 0.04
    camera_jitter_deg: float = 3.0
    split_frac: float = 0.75
    dim: int = 128
    dim_action: int = 128
    vit_depth: int = 2
    vit_heads: int = 4
    depth: int = 4
    heads: int = 4
    dim_head: int = 32
    num_train_steps: int = 500
    dagger_train_steps: int = 300
    batch_size: int = 64
    lr: float = 1e-3
    lr_end: float = 5e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.97
    sample_steps: int = 6
    use_language: bool = False
    language_dropout_prob: float = 0.15
    render_eval_video: bool = True
    render_size: int = 320

@dataclass(slots = True)
class RolloutDataset:
    images: np.ndarray          # uint8 (N, H, W, 3)
    qpos: np.ndarray            # float32 (N, nq) raw joint positions
    qvel: np.ndarray            # float32 (N, nq) raw joint velocities
    states: np.ndarray          # float32 (N, 2*dim_state + nu) [prev_s, cur_s, prev_a]
    actions: np.ndarray         # float32 (N, nu) single-step teacher actions [-1, 1]
    action_chunks: np.ndarray   # float32 (N, chunk_len, nu) teacher chunks
    token_ids: np.ndarray       # int64 (N, L) language or BOS-only tokens
    task_labels: list[str]
    rollout_lengths: np.ndarray # int32 (R,)

@dataclass(slots = True)
class VLATrainResult:
    summary: dict[str, Any]
    checkpoint_path: Path
    exported_checkpoint_path: Path | None
    rollouts_npz_path: Path
    metrics_json_path: Path
    eval_video_path: Path | None
    loss_png_path: Path | None

# tokenization & image helpers

def encode_task_labels(
    labels: Sequence[str],
    *,
    use_language: bool = False
) -> np.ndarray:
    if not use_language or not any(lbl.strip() for lbl in labels):
        return np.full((len(labels), 1), VLA_BOS_TOKEN, dtype = np.int64)

    encoded: list[list[int]] = []
    for raw in labels:
        text = raw.strip().lower().encode('utf-8')[: VLA_MAX_TEXT_LEN - 1]
        seq = [VLA_BOS_TOKEN, *[b + 2 for b in text]]
        encoded.append(seq)

    max_len = max(len(seq) for seq in encoded)
    out = np.full((len(labels), max_len), VLA_PAD_TOKEN, dtype = np.int64)
    for i, seq in enumerate(encoded):
        out[i, : len(seq)] = seq
    return out

def images_uint8_to_tensor(imgs: np.ndarray, device: Any) -> Any:
    import torch

    t = torch.from_numpy(imgs).to(device = device, dtype = torch.float32)
    return t.permute(0, 3, 1, 2).div_(127.5).sub_(1.0)

def augment_vision_batch(imgs: Any) -> Any:
    import torch

    b = imgs.shape[0]
    scale = torch.empty((b, 1, 1, 1), device = imgs.device).uniform_(0.88, 1.12)
    shift = torch.empty((b, 1, 1, 1), device = imgs.device).uniform_(-0.06, 0.06)
    return (imgs * scale + shift).clamp_(-1.0, 1.0)

def build_action_chunks(actions: np.ndarray, chunk_len: int) -> np.ndarray:
    n, nu = actions.shape
    chunks = np.empty((n, chunk_len, nu), dtype = np.float32)
    for t in range(n):
        end = min(n, t + chunk_len)
        span = end - t
        chunks[t, :span] = actions[t:end]
        if span < chunk_len:
            chunks[t, span:] = actions[end - 1]
    return chunks

def _load_video_crop_frames(clip: RetargetedClip, image_size: int) -> list[np.ndarray]:
    import imageio

    n = clip.num_frames
    if n == 0:
        return []
    src_indices = [int(clip.source_frames[i]) for i in range(n)]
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
        raw_frames = [raw_map[idx] for idx in src_indices]
        return _smooth_hand_crops(raw_frames, clip.bboxes, image_size)

    return [
        np.full((image_size, image_size, 3), (15, 23, 42), dtype = np.uint8)
        for _ in range(n)
    ]

# lucidrains SigLIP + PiZero VLA module

def build_pizero_vla(
    vit_kwargs: dict[str, Any],
    pizero_kwargs: dict[str, Any]
) -> Any:
    from pi_zero_pytorch import PiZero, SigLIP
    from torch.nn import Module

    class PiZeroVLA(Module):
        def __init__(self) -> None:
            super().__init__()
            self.vit = SigLIP(**vit_kwargs)
            self.pizero = PiZero(**pizero_kwargs, vit = None)

        def forward(
            self,
            images: Any,
            token_ids: Any,
            joint_state: Any,
            actions: Any
        ) -> Any:
            visual_tokens = self.vit(images)
            loss, _ = self.pizero(
                visual_tokens,
                token_ids,
                joint_state,
                actions,
                return_language_loss = False
            )
            return loss

        def sample(
            self,
            images: Any,
            token_ids: Any,
            joint_state: Any,
            *,
            trajectory_length: int,
            steps: int = 8
        ) -> Any:
            visual_tokens = self.vit(images)
            return self.pizero.sample_actions(
                visual_tokens,
                token_ids,
                joint_state,
                trajectory_length = trajectory_length,
                steps = steps,
                show_pbar = False
            )

    return PiZeroVLA()

def load_vla_checkpoint(
    checkpoint_path: Path,
    device: Any = 'cpu'
) -> tuple[dict[str, Any], Any]:
    import torch

    payload: dict[str, Any] = torch.load(
        str(checkpoint_path), map_location = device, weights_only = False
    )
    model = build_pizero_vla(payload['vit_kwargs'], payload['pizero_kwargs']).to(device)
    model.vit.load_state_dict(payload['vit_state_dict'])
    model.pizero.load_state_dict(payload['pizero_state_dict'])
    model.eval()
    return payload, model

# stage A: collect DAgger-perturbed rollouts from SuperMimic RL teacher

def collect_rl_teacher_rollouts(
    model: Any,
    spec: HandAssetSpec,
    clips: Sequence[RetargetedClip],
    teacher_actor: Any,
    mean: np.ndarray,
    std: np.ndarray,
    device: Any,
    *,
    goal_window: int,
    action_chunk_len: int,
    rollouts_per_clip: int,
    obs_source: str,
    image_size: int,
    pos_noise: float,
    vel_scale_min: float,
    action_noise: float,
    camera_jitter_deg: float,
    use_language: bool,
    clean_only: bool = False
) -> tuple[RolloutDataset, list[dict[str, Any]]]:
    import mujoco
    import torch
    from torch import as_tensor

    jnt_low, jnt_high = joint_bounds(model)
    ctrl_low, ctrl_high = action_ctrl_bounds(model)
    base_cam = _configure_camera(model, spec)
    renderer = (
        mujoco.Renderer(model, height = image_size, width = image_size)
        if obs_source == 'sim_render'
        else None
    )

    all_images: list[np.ndarray] = []
    all_qpos: list[np.ndarray] = []
    all_qvel: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_chunks: list[np.ndarray] = []
    all_labels: list[str] = []
    rollout_lengths: list[int] = []
    clean_rollouts: list[dict[str, Any]] = []

    num_rollouts = 1 if clean_only else max(1, int(rollouts_per_clip))

    try:
        with torch.no_grad():
            for clip in clips:
                env = MultiClipHandEnvs(
                    model,
                    [clip],
                    mean,
                    std,
                    device,
                    substeps = spec.substeps,
                    goal_window = goal_window,
                    is_eval = True
                )
                video_crops = (
                    _load_video_crop_frames(clip, image_size)
                    if obs_source == 'video_crop'
                    else []
                )

                for r_idx in range(num_rollouts):
                    is_clean = r_idx == 0
                    env.reset(0, clip_idx = 0)
                    data = env.datas[0]

                    if not is_clean:
                        data.qpos[:] = np.clip(
                            clip.qpos[0] + np.random.normal(0.0, pos_noise, model.nq),
                            jnt_low,
                            jnt_high
                        )
                        data.qvel[:] = clip.qvel[0] * float(
                            np.random.uniform(vel_scale_min, 1.0)
                        )
                        mujoco.mj_forward(model, data)
                        env.states[0] = np.concatenate((data.qpos, data.qvel))

                    cam = mujoco.MjvCamera()
                    cam.lookat[:] = base_cam.lookat
                    cam.distance = base_cam.distance
                    cam.elevation = base_cam.elevation
                    cam.azimuth = base_cam.azimuth
                    if not is_clean and camera_jitter_deg > 0.0:
                        cam.azimuth += float(
                            np.random.uniform(-camera_jitter_deg, camera_jitter_deg)
                        )
                        cam.elevation += float(
                            np.random.uniform(
                                -0.5 * camera_jitter_deg, 0.5 * camera_jitter_deg
                            )
                        )

                    caches = (
                        None,
                        teacher_actor.action_history.init_cache(1, device = device)
                    )
                    r_imgs: list[np.ndarray] = []
                    r_qpos: list[np.ndarray] = []
                    r_qvel: list[np.ndarray] = []
                    r_states: list[np.ndarray] = []
                    r_teacher_acts: list[np.ndarray] = []
                    r_next_qpos: list[np.ndarray] = []
                    prev_norm_state = env.normalize()[0].astype(np.float32)
                    prev_exec_act = np.zeros(model.nu, dtype = np.float32)

                    for t in range(env.horizon):
                        norm_state = env.normalize()[0].astype(np.float32)
                        if exists(renderer):
                            renderer.update_scene(data, camera = cam)
                            obs_img = renderer.render().copy()
                        else:
                            crop_idx = min(t, max(0, len(video_crops) - 1))
                            obs_img = video_crops[crop_idx]

                        # always supervise with the clean RL teacher action (DAgger)
                        clean_act, caches = teacher_actor.step_policy(
                            as_tensor(norm_state[None], device = device),
                            env.goals(),
                            caches,
                            noise = 0.0
                        )
                        teacher_act_np = clean_act[0].cpu().numpy().astype(np.float32)

                        exec_act_np = teacher_act_np
                        if not is_clean and action_noise > 0.0:
                            exec_act_np = np.clip(
                                teacher_act_np
                                + np.random.normal(
                                    0.0, action_noise, size = teacher_act_np.shape
                                ).astype(np.float32),
                                -1.0,
                                1.0
                            )

                        r_imgs.append(obs_img)
                        r_qpos.append(data.qpos.copy().astype(np.float32))
                        r_qvel.append(data.qvel.copy().astype(np.float32))
                        r_states.append(
                            np.concatenate(
                                (prev_norm_state, norm_state, prev_exec_act)
                            ).astype(np.float32)
                        )
                        r_teacher_acts.append(teacher_act_np)

                        data.ctrl[:] = scale_actions_to_ctrl(
                            exec_act_np, ctrl_low, ctrl_high
                        )
                        mujoco.mj_step(model, data, nstep = spec.substeps)
                        next_state = np.concatenate((data.qpos, data.qvel)).astype(
                            np.float32
                        )
                        prev_norm_state = norm_state
                        prev_exec_act = exec_act_np
                        env.states[0] = next_state
                        env.frames[0] = min(env.frames[0] + 1, env.total_frames - 1)
                        env.steps[0] += 1
                        r_next_qpos.append(data.qpos.copy().astype(np.float32))

                    if not r_teacher_acts:
                        continue

                    acts_arr = np.asarray(r_teacher_acts, dtype = np.float32)
                    chunks_arr = build_action_chunks(acts_arr, action_chunk_len)

                    all_images.append(np.asarray(r_imgs, dtype = np.uint8))
                    all_qpos.append(np.asarray(r_qpos, dtype = np.float32))
                    all_qvel.append(np.asarray(r_qvel, dtype = np.float32))
                    all_states.append(np.asarray(r_states, dtype = np.float32))
                    all_actions.append(acts_arr)
                    all_chunks.append(chunks_arr)
                    all_labels.extend([clip.task_label] * len(acts_arr))
                    rollout_lengths.append(len(acts_arr))

                    if is_clean:
                        clean_rollouts.append(
                            dict(
                                name = clip.name,
                                qpos = np.asarray(r_next_qpos, dtype = np.float32),
                                actions = acts_arr
                            )
                        )
    finally:
        if exists(renderer):
            renderer.close()

    if not all_actions:
        raise ValueError('RL teacher produced zero rollout frames for VLA training.')

    dataset = RolloutDataset(
        images = np.concatenate(all_images, axis = 0),
        qpos = np.concatenate(all_qpos, axis = 0),
        qvel = np.concatenate(all_qvel, axis = 0),
        states = np.concatenate(all_states, axis = 0),
        actions = np.concatenate(all_actions, axis = 0),
        action_chunks = np.concatenate(all_chunks, axis = 0),
        token_ids = encode_task_labels(all_labels, use_language = use_language),
        task_labels = all_labels,
        rollout_lengths = np.asarray(rollout_lengths, dtype = np.int32)
    )
    return dataset, clean_rollouts

def collect_dagger_rollouts(
    model: Any,
    spec: HandAssetSpec,
    clips: Sequence[RetargetedClip],
    teacher_actor: Any,
    student_vla: Any,
    mean: np.ndarray,
    std: np.ndarray,
    device: Any,
    *,
    goal_window: int,
    action_chunk_len: int,
    rollouts_per_clip: int,
    image_size: int,
    pos_noise: float,
    camera_jitter_deg: float,
    sample_steps: int,
    use_language: bool
) -> RolloutDataset:
    import mujoco
    import torch
    from torch import as_tensor

    jnt_low, jnt_high = joint_bounds(model)
    ctrl_low, ctrl_high = action_ctrl_bounds(model)
    base_cam = _configure_camera(model, spec)
    renderer = mujoco.Renderer(model, height = image_size, width = image_size)

    all_images: list[np.ndarray] = []
    all_qpos: list[np.ndarray] = []
    all_qvel: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_chunks: list[np.ndarray] = []
    all_labels: list[str] = []
    rollout_lengths: list[int] = []

    student_vla.eval()
    try:
        with torch.no_grad():
            for clip in clips:
                env = MultiClipHandEnvs(
                    model,
                    [clip],
                    mean,
                    std,
                    device,
                    substeps = spec.substeps,
                    goal_window = goal_window,
                    is_eval = True
                )
                toks = torch.from_numpy(
                    encode_task_labels([clip.task_label], use_language = use_language)
                ).to(device)

                for r_idx in range(max(1, int(rollouts_per_clip))):
                    env.reset(0, clip_idx = 0)
                    data = env.datas[0]
                    if r_idx > 0:
                        data.qpos[:] = np.clip(
                            clip.qpos[0] + np.random.normal(0.0, pos_noise, model.nq),
                            jnt_low,
                            jnt_high
                        )
                        mujoco.mj_forward(model, data)
                        env.states[0] = np.concatenate((data.qpos, data.qvel))

                    cam = mujoco.MjvCamera()
                    cam.lookat[:] = base_cam.lookat
                    cam.distance = base_cam.distance
                    cam.elevation = base_cam.elevation
                    cam.azimuth = base_cam.azimuth
                    if r_idx > 0 and camera_jitter_deg > 0.0:
                        cam.azimuth += float(
                            np.random.uniform(-camera_jitter_deg, camera_jitter_deg)
                        )

                    t_caches = (
                        None,
                        teacher_actor.action_history.init_cache(1, device = device)
                    )
                    cur_norm = env.normalize()[0].astype(np.float32)
                    prev_norm = cur_norm.copy()
                    prev_act = np.zeros(model.nu, dtype = np.float32)

                    r_imgs: list[np.ndarray] = []
                    r_qpos: list[np.ndarray] = []
                    r_qvel: list[np.ndarray] = []
                    r_states: list[np.ndarray] = []
                    r_teacher_acts: list[np.ndarray] = []

                    for _ in range(env.horizon):
                        renderer.update_scene(data, camera = cam)
                        obs_img = renderer.render().copy()
                        joint_feat = np.concatenate(
                            (prev_norm, cur_norm, prev_act)
                        ).astype(np.float32)

                        # query RL teacher for exact corrective action at student state
                        t_act, t_caches = teacher_actor.step_policy(
                            as_tensor(cur_norm[None], device = device),
                            env.goals(),
                            t_caches,
                            noise = 0.0
                        )
                        t_act_np = t_act[0].cpu().numpy().astype(np.float32)

                        # step MuJoCo with the VA student's own predicted action
                        s_pred = student_vla.sample(
                            images_uint8_to_tensor(obs_img[None], device),
                            toks,
                            as_tensor(joint_feat[None], device = device),
                            trajectory_length = action_chunk_len,
                            steps = sample_steps
                        )
                        exec_act = (
                            s_pred[0, 0].clamp(-1.0, 1.0).cpu().numpy().astype(
                                np.float32
                            )
                        )

                        r_imgs.append(obs_img)
                        r_qpos.append(data.qpos.copy().astype(np.float32))
                        r_qvel.append(data.qvel.copy().astype(np.float32))
                        r_states.append(joint_feat)
                        r_teacher_acts.append(t_act_np)

                        data.ctrl[:] = scale_actions_to_ctrl(
                            exec_act, ctrl_low, ctrl_high
                        )
                        mujoco.mj_step(model, data, nstep = spec.substeps)
                        nxt = np.concatenate((data.qpos, data.qvel)).astype(np.float32)
                        prev_norm = cur_norm
                        cur_norm = ((nxt - mean) / std).astype(np.float32)
                        prev_act = exec_act
                        env.states[0] = nxt
                        env.frames[0] = min(env.frames[0] + 1, env.total_frames - 1)
                        env.steps[0] += 1

                    if not r_teacher_acts:
                        continue
                    acts_arr = np.asarray(r_teacher_acts, dtype = np.float32)
                    all_images.append(np.asarray(r_imgs, dtype = np.uint8))
                    all_qpos.append(np.asarray(r_qpos, dtype = np.float32))
                    all_qvel.append(np.asarray(r_qvel, dtype = np.float32))
                    all_states.append(np.asarray(r_states, dtype = np.float32))
                    all_actions.append(acts_arr)
                    all_chunks.append(build_action_chunks(acts_arr, action_chunk_len))
                    all_labels.extend([clip.task_label] * len(acts_arr))
                    rollout_lengths.append(len(acts_arr))
    finally:
        renderer.close()

    return RolloutDataset(
        images = np.concatenate(all_images, axis = 0),
        qpos = np.concatenate(all_qpos, axis = 0),
        qvel = np.concatenate(all_qvel, axis = 0),
        states = np.concatenate(all_states, axis = 0),
        actions = np.concatenate(all_actions, axis = 0),
        action_chunks = np.concatenate(all_chunks, axis = 0),
        token_ids = encode_task_labels(all_labels, use_language = use_language),
        task_labels = all_labels,
        rollout_lengths = np.asarray(rollout_lengths, dtype = np.int32)
    )

# evaluation & visualization

def evaluate_vla_open_loop(
    vla_model: Any,
    eval_ds: RolloutDataset,
    device: Any,
    *,
    action_chunk_len: int,
    sample_steps: int,
    batch_size: int = 32
) -> dict[str, float]:
    import torch

    n = len(eval_ds.actions)
    sq_err = 0.0
    abs_err = 0.0
    total = 0

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            imgs = images_uint8_to_tensor(eval_ds.images[start:end], device)
            toks = torch.from_numpy(eval_ds.token_ids[start:end]).to(device)
            states = torch.from_numpy(eval_ds.states[start:end]).to(device)
            target = torch.from_numpy(eval_ds.action_chunks[start:end]).to(device)

            pred = vla_model.sample(
                imgs,
                toks,
                states,
                trajectory_length = action_chunk_len,
                steps = sample_steps
            ).clamp(-1.0, 1.0)

            diff = pred - target
            sq_err += float(diff.square().sum().item())
            abs_err += float(diff.abs().sum().item())
            total += int(diff.numel())

    return dict(
        action_mse = sq_err / max(1, total),
        action_mae = abs_err / max(1, total)
    )

def evaluate_vla_closed_loop(
    model: Any,
    spec: HandAssetSpec,
    eval_clips: Sequence[RetargetedClip],
    vla_model: Any,
    mean: np.ndarray,
    std: np.ndarray,
    raw_reward_fn: Any,
    device: Any,
    *,
    image_size: int,
    action_chunk_len: int,
    exec_horizon: int,
    sample_steps: int,
    use_language: bool
) -> dict[str, Any]:
    import mujoco
    import torch
    from torch import as_tensor

    ctrl_low, ctrl_high = action_ctrl_bounds(model)
    cam = _configure_camera(model, spec)
    renderer = mujoco.Renderer(model, height = image_size, width = image_size)
    per_clip: list[dict[str, Any]] = []

    try:
        with torch.no_grad():
            for clip in eval_clips:
                data = mujoco.MjData(model)
                mujoco.mj_resetData(model, data)
                data.qpos[:] = clip.qpos[0]
                data.qvel[:] = clip.qvel[0]
                mujoco.mj_forward(model, data)

                toks = torch.from_numpy(
                    encode_task_labels([clip.task_label], use_language = use_language)
                ).to(device)

                horizon = max(1, clip.num_frames - 1)
                states_out: list[np.ndarray] = []
                actions_out: list[np.ndarray] = []
                chunk_buf: np.ndarray | None = None
                chunk_cursor = 0
                cur_norm = (
                    (np.concatenate((data.qpos, data.qvel)) - mean) / std
                ).astype(np.float32)
                prev_norm = cur_norm.copy()
                prev_act = np.zeros(model.nu, dtype = np.float32)

                for _ in range(horizon):
                    if not exists(chunk_buf) or chunk_cursor >= min(
                        exec_horizon, len(chunk_buf)
                    ):
                        renderer.update_scene(data, camera = cam)
                        obs_rgb = renderer.render().copy()[None]
                        joint_feat = np.concatenate(
                            (prev_norm, cur_norm, prev_act)
                        ).astype(np.float32)

                        pred_chunk = vla_model.sample(
                            images_uint8_to_tensor(obs_rgb, device),
                            toks,
                            as_tensor(joint_feat[None], device = device),
                            trajectory_length = action_chunk_len,
                            steps = sample_steps
                        )
                        chunk_buf = (
                            pred_chunk[0].clamp(-1.0, 1.0).cpu().numpy().astype(
                                np.float32
                            )
                        )
                        chunk_cursor = 0

                    act = chunk_buf[chunk_cursor]
                    chunk_cursor += 1
                    data.ctrl[:] = scale_actions_to_ctrl(act, ctrl_low, ctrl_high)
                    mujoco.mj_step(model, data, nstep = spec.substeps)

                    next_raw = np.concatenate((data.qpos, data.qvel)).astype(np.float32)
                    prev_norm = cur_norm
                    cur_norm = ((next_raw - mean) / std).astype(np.float32)
                    prev_act = act
                    states_out.append(next_raw)
                    actions_out.append(act)

                states_arr = np.asarray(states_out, dtype = np.float32)
                states_t = as_tensor(states_arr, device = device)[None]
                actions_t = as_tensor(
                    np.asarray(actions_out, dtype = np.float32), device = device
                )[None]
                ref_q = as_tensor(clip.qpos[1 : horizon + 1], device = device)[None]
                ref_tips = as_tensor(clip.tips[1 : horizon + 1], device = device)[None]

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
                            (states_t[..., : model.nq] - ref_q)
                            .square()
                            .mean()
                            .sqrt()
                            .item()
                        ),
                        tip_mm = float(
                            (pred_tips - ref_tips).norm(dim = -1).mean().item() * 1000.0
                        ),
                        qpos = states_arr[:, : model.nq]
                    )
                )
    finally:
        renderer.close()

    return dict(
        track = float(np.mean([r['track'] for r in per_clip])),
        q_rmse = float(np.mean([r['q_rmse'] for r in per_clip])),
        tip_mm = float(np.mean([r['tip_mm'] for r in per_clip])),
        per_clip = per_clip
    )

def render_vla_eval_mp4(
    model: Any,
    spec: HandAssetSpec,
    eval_clips: Sequence[RetargetedClip],
    teacher_results: Sequence[dict[str, Any]],
    student_results: Sequence[dict[str, Any]],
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

    def render_seq(qs: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for q in qs:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera = cam)
            out.append(renderer.render())
        return out

    try:
        for clip, teacher, student in zip(eval_clips, teacher_results, student_results):
            q_stu = student['qpos']
            q_tch = teacher['qpos']
            n = min(len(q_stu), len(q_tch), clip.num_frames - 1)
            if n <= 0:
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

            panels: list[list[np.ndarray]] = []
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
                panels.append(
                    _add_banner(
                        panel_video,
                        '1. Video + WiLoR 3D',
                        f'MANO ({100.0 * float(clip.detected.mean()):.0f}% det)',
                        (22, 163, 74)
                    )
                )

            panels.append(
                _add_banner(
                    render_seq(clip.qpos[1 : 1 + n]),
                    f'2. FK Retarget ({spec.slug})',
                    f'Bone cos {clip.mean_bone_cos:.3f}',
                    (100, 116, 139)
                )
            )
            panels.append(
                _add_banner(
                    render_seq(q_tch[:n]),
                    '3. SuperMimic RL Teacher',
                    f'Track {teacher["track"]:.3f} | Tips {teacher["tip_mm"]:.1f}mm',
                    (37, 99, 235)
                )
            )
            panels.append(
                _add_banner(
                    render_seq(q_stu[:n]),
                    '4. PiZero VLA Student',
                    f'Track {student["track"]:.3f} | Tips {student["tip_mm"]:.1f}mm',
                    (16, 185, 129)
                )
            )

            divider = np.full(
                (panels[0][0].shape[0], 4, 3), (15, 23, 42), dtype = np.uint8
            )
            for i in range(n):
                row_parts: list[np.ndarray] = []
                for p_idx, panel in enumerate(panels):
                    if p_idx > 0:
                        row_parts.append(divider)
                    row_parts.append(panel[i])
                all_frames.append(pad_even(np.concatenate(row_parts, axis = 1)))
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

def save_vla_loss_png(
    output_path: Path,
    title: str,
    history: Sequence[tuple[int, float]]
) -> Path:
    width, height = 720, 320
    img = Image.new('RGB', (width, height), (11, 16, 32))
    draw = ImageDraw.Draw(img)
    font_h = ImageFont.load_default(size = 14)
    font_s = ImageFont.load_default(size = 11)
    draw.text((20, 12), title, fill = (230, 237, 248), font = font_h)

    if history:
        steps = [row[0] for row in history]
        losses = [row[1] for row in history]
        x0, y0, x1, y1 = 60, 46, width - 24, height - 34
        draw.rectangle(
            (x0, y0, x1, y1), fill = (18, 25, 46), outline = (38, 51, 84), width = 1
        )
        max_loss = max(1e-4, max(losses) * 1.1)
        min_step, max_step = min(steps), max(steps)
        span_step = max(1, max_step - min_step)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = int(round(y1 - frac * (y1 - y0)))
            draw.line(((x0, gy), (x1, gy)), fill = (30, 41, 68), width = 1)
            draw.text(
                (10, gy - 6),
                f'{frac * max_loss:.3f}',
                fill = (147, 163, 193),
                font = font_s
            )

        pts = [
            (
                x0 + (s - min_step) / span_step * (x1 - x0),
                y1 - min(max_loss, max(0.0, v)) / max_loss * (y1 - y0)
            )
            for s, v in zip(steps, losses)
        ]
        if len(pts) >= 2:
            draw.line(pts, fill = (52, 211, 153), width = 3)
        draw.text(
            (x1 - 150, y0 + 8),
            f'final loss: {losses[-1]:.4f}',
            fill = (52, 211, 153),
            font = font_s
        )
        draw.text(
            (x0, height - 22),
            f'train steps: {min_step} -> {max_step}',
            fill = (147, 163, 193),
            font = font_s
        )

    output_path.parent.mkdir(parents = True, exist_ok = True)
    img.save(str(output_path))
    return output_path

# main distillation entrypoint

def train_vla_policy(
    spec: HandAssetSpec,
    teacher_checkpoint_path: Path,
    retargeted_npz_path: Path,
    output_dir: Path,
    *,
    config: VLATrainConfig | None = None,
    checkpoint_dir: Path | None = None,
    export_dir: Path | None = None,
    run_tag: str = '',
    fallback_video_paths: Sequence[Path] = (),
    fallback_task_labels: Sequence[str] = ()
) -> VLATrainResult:
    import torch
    from ema_pytorch import EMA
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    cfg = default(config, VLATrainConfig())
    t0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = resolve_train_device(cfg.device)
    output_dir.mkdir(parents = True, exist_ok = True)

    teacher_payload, teacher_actor = load_supermimic_checkpoint(
        teacher_checkpoint_path, dev
    )
    raw_clips = load_retargeted_clips(
        retargeted_npz_path,
        fallback_video_paths = fallback_video_paths,
        fallback_task_labels = fallback_task_labels
    )
    if not raw_clips:
        raise ValueError('No retargeted clips found for VLA distillation.')

    sim_fps = float(teacher_payload.get('sim_fps', raw_clips[0].fps))
    model = compile_hand_model(spec, fps = sim_fps)
    nq = int(model.nq)
    nu = int(model.nu)
    mean = np.asarray(teacher_payload['mean'], dtype = np.float32)
    std = np.asarray(teacher_payload['std'], dtype = np.float32)
    ctrl_low = np.asarray(teacher_payload['ctrl_low'], dtype = np.float32)
    ctrl_high = np.asarray(teacher_payload['ctrl_high'], dtype = np.float32)
    goal_window = int(teacher_payload.get('goal_window', 8))

    # Train the goal-free VA across full clips so it sees the complete skill;
    # evaluate open-loop on freshly perturbed held-out rollouts + closed-loop
    # apples-to-apples against the RL teacher on the full clips.
    train_clips = list(raw_clips)
    eval_clips = list(raw_clips)

    min_len = min(c.num_frames for c in raw_clips)
    eff_chunk = max(1, min(cfg.action_chunk_len, max(1, min_len - 1)))
    eff_exec = max(1, min(cfg.exec_horizon, eff_chunk))
    eff_goal_window = max(2, min(goal_window, max(2, min_len - 1)))

    # stage A: acquire robot actions via SuperMimic RL teacher rollouts in MuJoCo
    train_ds, _ = collect_rl_teacher_rollouts(
        model,
        spec,
        train_clips,
        teacher_actor,
        mean,
        std,
        dev,
        goal_window = eff_goal_window,
        action_chunk_len = eff_chunk,
        rollouts_per_clip = cfg.rollouts_per_clip,
        obs_source = cfg.obs_source,
        image_size = cfg.image_size,
        pos_noise = cfg.rollout_pos_noise,
        vel_scale_min = cfg.rollout_vel_scale_min,
        action_noise = cfg.rollout_action_noise,
        camera_jitter_deg = cfg.camera_jitter_deg,
        use_language = cfg.use_language,
        clean_only = False
    )
    eval_ds, _ = collect_rl_teacher_rollouts(
        model,
        spec,
        eval_clips,
        teacher_actor,
        mean,
        std,
        dev,
        goal_window = eff_goal_window,
        action_chunk_len = eff_chunk,
        rollouts_per_clip = 2,
        obs_source = cfg.obs_source,
        image_size = cfg.image_size,
        pos_noise = cfg.rollout_pos_noise,
        vel_scale_min = cfg.rollout_vel_scale_min,
        action_noise = 0.0,
        camera_jitter_deg = cfg.camera_jitter_deg,
        use_language = cfg.use_language,
        clean_only = False
    )

    rollouts_npz_path = output_dir / 'sim_rollouts.npz'
    joint_names = list(teacher_payload.get('joint_names', []))

    # stage B: train lucidrains SigLIP + PiZero VLA flow policy
    eff_patch = cfg.patch_size
    if cfg.image_size % eff_patch != 0:
        eff_patch = max(4, min(16, cfg.image_size // 4))
    dim_joint_feat = int(train_ds.states.shape[-1])

    vit_kwargs: dict[str, Any] = dict(
        image_size = cfg.image_size,
        patch_size = eff_patch,
        dim = cfg.dim,
        depth = cfg.vit_depth,
        heads = cfg.vit_heads,
        mlp_dim = cfg.dim * 2
    )
    pizero_kwargs: dict[str, Any] = dict(
        dim = cfg.dim,
        dim_action = cfg.dim_action,
        num_tokens = VLA_NUM_TOKENS,
        dim_action_input = nu,
        dim_joint_state = dim_joint_feat,
        depth = cfg.depth,
        heads = cfg.heads,
        dim_head = cfg.dim_head,
        lm_pad_id = VLA_PAD_TOKEN,
        layer_time_cond = True,
        model_predict_output = 'flow'
    )

    vla_model = build_pizero_vla(vit_kwargs, pizero_kwargs).to(dev)
    ema_vla = EMA(
        vla_model,
        beta = cfg.ema_decay,
        include_online_model = False,
        update_after_step = 0,
        update_every = 1
    ).to(dev)

    eff_dagger_rounds = (
        max(0, int(cfg.dagger_rounds)) if cfg.obs_source == 'sim_render' else 0
    )
    eff_dagger_steps = min(cfg.dagger_train_steps, cfg.num_train_steps)
    total_train_steps = cfg.num_train_steps + eff_dagger_rounds * eff_dagger_steps
    optimizer = AdamW(
        vla_model.parameters(), lr = cfg.lr, weight_decay = cfg.weight_decay
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max = max(1, total_train_steps), eta_min = cfg.lr_end
    )

    imgs_pool: list[np.ndarray] = [train_ds.images]
    qpos_pool: list[np.ndarray] = [train_ds.qpos]
    qvel_pool: list[np.ndarray] = [train_ds.qvel]
    states_pool: list[np.ndarray] = [train_ds.states]
    actions_pool: list[np.ndarray] = [train_ds.actions]
    chunks_pool: list[np.ndarray] = [train_ds.action_chunks]
    toks_pool: list[np.ndarray] = [train_ds.token_ids]
    labels_pool: list[str] = list(train_ds.task_labels)
    lengths_pool: list[np.ndarray] = [train_ds.rollout_lengths]

    loss_history: list[tuple[int, float]] = []
    global_step = 0
    log_every = max(1, total_train_steps // 24)

    for round_idx in range(eff_dagger_rounds + 1):
        round_imgs = np.concatenate(imgs_pool, axis = 0)
        round_states = np.concatenate(states_pool, axis = 0)
        round_chunks = np.concatenate(chunks_pool, axis = 0)
        round_toks = np.concatenate(toks_pool, axis = 0)
        round_n = len(round_states)
        eff_batch = min(cfg.batch_size, round_n)
        round_steps = cfg.num_train_steps if round_idx == 0 else eff_dagger_steps

        vla_model.train()
        for _ in range(round_steps):
            global_step += 1
            idx = np.random.randint(0, round_n, size = eff_batch)
            imgs = augment_vision_batch(images_uint8_to_tensor(round_imgs[idx], dev))
            toks = torch.from_numpy(round_toks[idx]).to(dev)
            if (
                cfg.use_language
                and toks.shape[1] > 1
                and cfg.language_dropout_prob > 0.0
            ):
                drop = torch.rand(len(toks), device = dev) < cfg.language_dropout_prob
                if drop.any():
                    toks = toks.clone()
                    toks[drop, 1:] = VLA_PAD_TOKEN
            states = torch.from_numpy(round_states[idx]).to(dev)
            chunks = torch.from_numpy(round_chunks[idx]).to(dev)

            loss = vla_model(imgs, toks, states, chunks)
            step_optimizer(
                optimizer, loss, vla_model.parameters(), max_norm = cfg.grad_clip_norm
            )
            scheduler.step()
            ema_vla.update()

            if (
                global_step == 1
                or global_step == total_train_steps
                or global_step % log_every == 0
            ):
                loss_history.append((global_step, float(loss.item())))

        if round_idx < eff_dagger_rounds:
            dagger_ds = collect_dagger_rollouts(
                model,
                spec,
                train_clips,
                teacher_actor,
                ema_vla.ema_model,
                mean,
                std,
                dev,
                goal_window = eff_goal_window,
                action_chunk_len = eff_chunk,
                rollouts_per_clip = cfg.dagger_rollouts_per_clip,
                image_size = cfg.image_size,
                pos_noise = cfg.rollout_pos_noise,
                camera_jitter_deg = cfg.camera_jitter_deg,
                sample_steps = cfg.sample_steps,
                use_language = cfg.use_language
            )
            imgs_pool.append(dagger_ds.images)
            qpos_pool.append(dagger_ds.qpos)
            qvel_pool.append(dagger_ds.qvel)
            states_pool.append(dagger_ds.states)
            actions_pool.append(dagger_ds.actions)
            chunks_pool.append(dagger_ds.action_chunks)
            toks_pool.append(dagger_ds.token_ids)
            labels_pool.extend(dagger_ds.task_labels)
            lengths_pool.append(dagger_ds.rollout_lengths)

    all_qpos_final = np.concatenate(qpos_pool, axis = 0)
    all_qvel_final = np.concatenate(qvel_pool, axis = 0)
    all_states_final = np.concatenate(states_pool, axis = 0)
    all_actions_final = np.concatenate(actions_pool, axis = 0)
    all_actions_ctrl_final = scale_actions_to_ctrl(
        all_actions_final, ctrl_low, ctrl_high
    ).astype(np.float32)
    all_chunks_final = np.concatenate(chunks_pool, axis = 0)
    all_lengths_final = np.concatenate(lengths_pool, axis = 0)
    num_samples = len(all_actions_final)

    np.savez_compressed(
        str(rollouts_npz_path),
        qpos = all_qpos_final,
        qvel = all_qvel_final,
        states = all_states_final,
        actions = all_actions_final,
        actions_ctrl = all_actions_ctrl_final,
        action_chunks = all_chunks_final,
        mean = mean,
        std = std,
        ctrl_low = ctrl_low,
        ctrl_high = ctrl_high,
        joint_names = np.array(joint_names, dtype = str),
        task_labels = np.array(labels_pool, dtype = str),
        rollout_lengths = all_lengths_final,
        obs_source = np.array(cfg.obs_source),
        dagger_rounds = np.array(eff_dagger_rounds, dtype = np.int32),
        fps = np.array(sim_fps, dtype = np.float32)
    )

    eval_vla = ema_vla.ema_model
    eval_vla.eval()

    open_loop = evaluate_vla_open_loop(
        eval_vla,
        eval_ds,
        dev,
        action_chunk_len = eff_chunk,
        sample_steps = cfg.sample_steps,
        batch_size = min(32, len(eval_ds.actions))
    )

    from hub.supermimic_trainer import evaluate_clips

    closed_loop: dict[str, Any] | None = None
    teacher_eval: dict[str, Any] | None = None
    if cfg.obs_source == 'sim_render':
        raw_reward_fn = make_hand_reward(model, spec.tip_bodies).to(dev)
        teacher_eval = evaluate_clips(
            model,
            eval_clips,
            mean,
            std,
            teacher_actor,
            raw_reward_fn,
            dev,
            substeps = spec.substeps,
            goal_window = eff_goal_window
        )
        closed_loop = evaluate_vla_closed_loop(
            model,
            spec,
            eval_clips,
            eval_vla,
            mean,
            std,
            raw_reward_fn,
            dev,
            image_size = cfg.image_size,
            action_chunk_len = eff_chunk,
            exec_horizon = eff_exec,
            sample_steps = cfg.sample_steps,
            use_language = cfg.use_language
        )

    # save checkpoint
    ckpt_root = default(checkpoint_dir, output_dir)
    ckpt_root.mkdir(parents = True, exist_ok = True)
    ckpt_filename = f'{spec.slug}_pizero_vla.pt'
    ckpt_path = ckpt_root / ckpt_filename

    metrics_summary: dict[str, Any] = dict(
        init_flow_loss = round(loss_history[0][1], 5) if loss_history else 0.0,
        final_flow_loss = round(loss_history[-1][1], 5) if loss_history else 0.0,
        eval_action_mse = round(open_loop['action_mse'], 5),
        eval_action_mae = round(open_loop['action_mae'], 5)
    )
    if exists(teacher_eval):
        metrics_summary['teacher_track'] = round(teacher_eval['track'], 4)
        metrics_summary['teacher_tip_mm'] = round(teacher_eval['tip_mm'], 2)
    if exists(closed_loop):
        metrics_summary['closed_loop_track'] = round(closed_loop['track'], 4)
        metrics_summary['closed_loop_tip_mm'] = round(closed_loop['tip_mm'], 2)
        metrics_summary['closed_loop_q_rmse'] = round(closed_loop['q_rmse'], 4)

    ckpt_payload = dict(
        format = 'crowdego_pizero_vla_v1',
        model_family = 'lucidrains/pi-zero-pytorch',
        vit_kwargs = vit_kwargs,
        pizero_kwargs = pizero_kwargs,
        vit_state_dict = {
            k: v.detach().cpu() for k, v in eval_vla.vit.state_dict().items()
        },
        pizero_state_dict = {
            k: v.detach().cpu() for k, v in eval_vla.pizero.state_dict().items()
        },
        mean = mean,
        std = std,
        ctrl_low = ctrl_low,
        ctrl_high = ctrl_high,
        nq = nq,
        nu = nu,
        joint_names = joint_names,
        dim_joint_state = dim_joint_feat,
        joint_state_layout = 'prev_state_cur_state_prev_action',
        sim_fps = sim_fps,
        obs_source = cfg.obs_source,
        image_size = cfg.image_size,
        action_chunk_len = eff_chunk,
        exec_horizon = eff_exec,
        sample_steps = cfg.sample_steps,
        use_language = cfg.use_language,
        hand_asset = spec.to_metadata(),
        source_clips = [c.name for c in raw_clips],
        task_labels = sorted({c.task_label for c in raw_clips if c.task_label}),
        metrics = metrics_summary
    )
    torch.save(ckpt_payload, str(ckpt_path))

    exported_path: Path | None = None
    if exists(export_dir):
        export_root = export_dir.expanduser().resolve()
        export_root.mkdir(parents = True, exist_ok = True)
        prefix = f'{run_tag}_' if run_tag else ''
        candidate = export_root / f'{prefix}{ckpt_filename}'
        if candidate.resolve() != ckpt_path.resolve():
            shutil.copy2(ckpt_path, candidate)
        exported_path = candidate

    # render eval comparison mp4 & loss plot
    eval_video_path: Path | None = None
    render_warning = ''
    if cfg.render_eval_video and exists(closed_loop) and exists(teacher_eval):
        try:
            eval_video_path = render_vla_eval_mp4(
                model,
                spec,
                eval_clips,
                teacher_eval['per_clip'],
                closed_loop['per_clip'],
                output_dir / 'vla_eval.mp4',
                render_size = cfg.render_size
            )
        except Exception as exc:
            render_warning = f'{type(exc).__name__}: {exc}'

    loss_png_path = save_vla_loss_png(
        output_dir / 'vla_loss.png',
        f'PiZero VLA ({spec.name}) - {num_samples} sim rollout steps',
        loss_history
    )

    elapsed = round(time.perf_counter() - t0, 2)
    ckpt_kb = round(ckpt_path.stat().st_size / 1024.0, 1)

    metrics_payload = dict(
        hand_asset = spec.to_metadata(),
        model_family = 'lucidrains/pi-zero-pytorch (SigLIP + PiZero)',
        device = str(dev),
        obs_source = cfg.obs_source,
        use_language = cfg.use_language,
        nq = nq,
        nu = nu,
        num_clips = len(raw_clips),
        rollout_samples = num_samples,
        rollouts_per_clip = cfg.rollouts_per_clip,
        action_chunk_len = eff_chunk,
        train_steps = cfg.num_train_steps,
        checkpoint_size_kb = ckpt_kb,
        saved_pt_path = str(default(exported_path, ckpt_path)),
        loss_history = [
            dict(step = s, flow_loss = round(v, 5)) for s, v in loss_history
        ],
        elapsed_seconds = elapsed,
        **metrics_summary
    )
    metrics_json_path = output_dir / 'vla_metrics.json'
    metrics_json_path.write_text(json.dumps(metrics_payload, indent = 2))

    summary: dict[str, Any] = dict(
        model = 'PiZero VLA (SigLIP + pi0)',
        hand_asset = spec.slug,
        obs_source = cfg.obs_source,
        device = str(dev),
        rollout_samples = num_samples,
        action_chunk = eff_chunk,
        flow_loss = (
            f'{metrics_summary["init_flow_loss"]:.4f} -> '
            f'{metrics_summary["final_flow_loss"]:.4f}'
        ),
        eval_action_mae = metrics_summary['eval_action_mae'],
        checkpoint_kb = ckpt_kb,
        saved_pt_path = str(default(exported_path, ckpt_path)),
        elapsed_seconds = elapsed
    )
    if exists(closed_loop) and exists(teacher_eval):
        summary['vla_track_return'] = (
            f'{metrics_summary["teacher_track"]:.3f} (RL) -> '
            f'{metrics_summary["closed_loop_track"]:.3f} (VLA)'
        )
        summary['vla_tip_error_mm'] = (
            f'{metrics_summary["teacher_tip_mm"]:.1f} (RL) -> '
            f'{metrics_summary["closed_loop_tip_mm"]:.1f} (VLA)'
        )
    if render_warning:
        summary['render_warning'] = render_warning

    return VLATrainResult(
        summary = summary,
        checkpoint_path = ckpt_path,
        exported_checkpoint_path = exported_path,
        rollouts_npz_path = rollouts_npz_path,
        metrics_json_path = metrics_json_path,
        eval_video_path = eval_video_path,
        loss_png_path = loss_png_path
    )
