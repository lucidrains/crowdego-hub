from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from django.conf import settings

from hub.helpers import exists
from hub.models import ProcessorKind
from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)

_DETECTOR_LOCK = threading.Lock()
_DETECTOR_CACHE: dict[tuple[str, str], tuple[Any, str]] = {}

# helpers

def resolve_torch_device(requested: str = 'auto') -> str:
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    import torch

    if requested == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        if torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'
    return str(torch.device(requested).type)

def ensure_hand_detector_checkpoint(cache_dir: str | Path, repo_id: str) -> Path:
    from huggingface_hub import hf_hub_download

    root = Path(cache_dir).expanduser().resolve()
    dst = root / 'pretrained_models' / 'detector.pt'
    if not dst.exists():
        hf_hub_download(
            repo_id = repo_id,
            subfolder = 'pretrained_models',
            filename = 'detector.pt',
            local_dir = str(root)
        )
    return dst

def get_cached_hand_detector() -> tuple[Any, str]:
    from ultralytics import YOLO

    from hub.processors.wilor_vit import DEFAULT_WILOR_CACHE, WILOR_HF_REPO

    requested = str(getattr(settings, 'CROWDEGO_WILOR_DEVICE', 'auto'))
    device_type = resolve_torch_device(requested)
    cache_dir = Path(
        getattr(settings, 'CROWDEGO_WILOR_CACHE_DIR', DEFAULT_WILOR_CACHE)
    )
    key = (device_type, str(cache_dir.expanduser().resolve()))

    with _DETECTOR_LOCK:
        cached = _DETECTOR_CACHE.get(key)
        if not exists(cached):
            det_path = ensure_hand_detector_checkpoint(cache_dir, WILOR_HF_REPO)
            cached = (YOLO(str(det_path)), device_type)
            _DETECTOR_CACHE[key] = cached
        return cached

def sample_video_frames_bgr(
    video_path: Path,
    num_samples: int
) -> tuple[list[tuple[int, np.ndarray]], int, int]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Could not open video: {video_path.name}')

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sampled: list[tuple[int, np.ndarray]] = []

        if total >= 2:
            count = min(max(1, num_samples), total)
            indices = sorted(
                {int(round(i)) for i in np.linspace(0, total - 1, count)}
            )
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
                ok, frame = cap.read()
                if ok and exists(frame):
                    sampled.append((idx, frame))

        if not sampled:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            all_frames: list[tuple[int, np.ndarray]] = []
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or not exists(frame):
                    break
                all_frames.append((idx, frame))
                idx += 1

            if not all_frames:
                raise ValueError(
                    f'Video {video_path.name} contains 0 readable frames.'
                )

            count = min(max(1, num_samples), len(all_frames))
            picks = np.linspace(0, len(all_frames) - 1, count, dtype = int)
            sampled = [all_frames[int(i)] for i in sorted(set(picks.tolist()))]

        height, width = sampled[0][1].shape[:2]
        return sampled, width, height
    finally:
        cap.release()

def detect_hands_in_samples(
    video_path: Path,
    *,
    sample_frames: int = 12,
    hand_conf: float = 0.3
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sampled, width, height = sample_video_frames_bgr(video_path, sample_frames)
    detector, device_type = get_cached_hand_detector()

    batch_bgr = [frame for _, frame in sampled]
    predictions: list[Any] = list(
        detector.predict(
            batch_bgr,
            conf = hand_conf,
            device = device_type,
            verbose = False
        )
    )

    frame_records: list[dict[str, Any]] = []
    detected_frames = 0
    left_count, right_count = 0, 0
    confs: list[float] = []
    areas: list[float] = []
    img_area = float(max(width * height, 1))

    for (frame_idx, _), res in zip(sampled, predictions):
        res_boxes = getattr(res, 'boxes', None)
        hands: list[dict[str, Any]] = []

        if exists(res_boxes) and len(res_boxes) > 0:
            xyxy = np.asarray(res_boxes.xyxy.cpu(), dtype = np.float32)
            cls_arr = np.asarray(res_boxes.cls.cpu(), dtype = np.float32)
            conf_arr = np.asarray(res_boxes.conf.cpu(), dtype = np.float32)

            for box, cls_val, conf_val in zip(xyxy, cls_arr, conf_arr):
                x0, y0, x1, y1 = (float(c) for c in box)
                side = 'right' if int(round(float(cls_val))) == 1 else 'left'
                area_ratio = max(0.0, x1 - x0) * max(0.0, y1 - y0) / img_area
                cx_norm = ((x0 + x1) * 0.5) / max(width, 1)
                cy_norm = ((y0 + y1) * 0.5) / max(height, 1)

                left_count += int(side == 'left')
                right_count += int(side == 'right')
                confs.append(float(conf_val))
                areas.append(area_ratio)

                hands.append(dict(
                    side = side,
                    conf = round(float(conf_val), 4),
                    bbox_norm = [
                        round(x0 / max(width, 1), 4),
                        round(y0 / max(height, 1), 4),
                        round(x1 / max(width, 1), 4),
                        round(y1 / max(height, 1), 4)
                    ],
                    center_norm = [round(cx_norm, 4), round(cy_norm, 4)],
                    area_ratio = round(area_ratio, 5)
                ))

        if hands:
            detected_frames += 1
        frame_records.append(dict(frame_index = int(frame_idx), hands = hands))

    n_sampled = len(sampled)
    return dict(
        device = device_type,
        frame_size = [width, height],
        sampled_frames = n_sampled,
        detected_frames = detected_frames,
        hand_frame_ratio = round(detected_frames / max(n_sampled, 1), 4),
        left_detections = left_count,
        right_detections = right_count,
        max_confidence = round(max(confs), 4) if confs else 0.0,
        mean_confidence = round(float(np.mean(confs)), 4) if confs else 0.0,
        mean_box_area_ratio = round(float(np.mean(areas)), 5) if areas else 0.0,
        elapsed_seconds = round(time.perf_counter() - t0, 2),
        frames = frame_records
    )

# processor

class HandPresenceGateProcessor(VideoProcessor):
    slug = 'hand_detect'
    display_name = 'Stage 1: Hand Detection Gate (YOLO)'
    description = (
        'Fast sparse-frame YOLO hand detector that checks whether hands appear '
        'in the video and short-circuits downstream ViT-H processing if absent.'
    )
    kind = ProcessorKind.NEURAL
    version = 'yolo-hand-gate-1.0'
    default_enabled = True
    param_specs = (
        ParamSpec(
            name = 'sample_frames',
            label = 'Sampled frames',
            param_type = 'int',
            default = 12,
            min_value = 2,
            max_value = 60,
            help_text = 'Evenly spaced frames probed for hand presence.'
        ),
        ParamSpec(
            name = 'hand_conf',
            label = 'Detector confidence',
            param_type = 'float',
            default = 0.3,
            min_value = 0.05,
            max_value = 0.95,
            help_text = 'YOLO hand confidence threshold.'
        ),
        ParamSpec(
            name = 'min_hand_frames',
            label = 'Min hand frames',
            param_type = 'int',
            default = 2,
            min_value = 1,
            max_value = 30,
            help_text = 'Minimum sampled frames containing >=1 hand to pass.'
        ),
        ParamSpec(
            name = 'halt_on_no_hands',
            label = 'Skip downstream if no hands',
            param_type = 'bool',
            default = True,
            help_text = 'Short-circuit Stage 2 and WiLoR ViT-H when no hands are found.'
        )
    )

    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        report = detect_hands_in_samples(
            ctx.video_path,
            sample_frames = int(ctx.params.get('sample_frames', 12)),
            hand_conf = float(ctx.params.get('hand_conf', 0.3))
        )

        detected_frames = int(report['detected_frames'])
        min_frames = int(ctx.params.get('min_hand_frames', 2))
        effective_min = min(min_frames, max(1, int(report['sampled_frames'])))
        has_hands = detected_frames >= effective_min
        halt_on_no_hands = bool(ctx.params.get('halt_on_no_hands', True))

        report['has_hands'] = has_hands
        report['verdict'] = 'pass' if has_hands else 'no_hands'

        det_path = ctx.artifact_path('hand_detections.json')
        det_path.write_text(json.dumps(report, indent = 2), encoding = 'utf-8')

        summary = dict(
            verdict = report['verdict'],
            has_hands = has_hands,
            detected_frames = f"{detected_frames}/{report['sampled_frames']}",
            hand_frame_ratio = report['hand_frame_ratio'],
            left_detections = report['left_detections'],
            right_detections = report['right_detections'],
            max_confidence = report['max_confidence'],
            elapsed_seconds = report['elapsed_seconds']
        )

        halt = halt_on_no_hands and not has_hands
        halt_reason = (
            f"Only {detected_frames}/{report['sampled_frames']} sampled frames "
            f'contained hands (threshold: {effective_min}).'
            if halt
            else ''
        )

        video_updates: dict[str, Any] = dict(has_hands = has_hands)
        if not has_hands:
            video_updates.update(is_egocentric = False, egocentric_score = 0.0)

        return ProcessorOutput(
            summary = summary,
            artifacts = dict(detections_json = ctx.relative_media_path(det_path)),
            video_updates = video_updates,
            halt_dependents = halt,
            halt_reason = halt_reason
        )
