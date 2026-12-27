from __future__ import annotations

import json
from typing import Any

import numpy as np

from hub import trajectory
from hub.models import ProcessorKind
from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)

FINGERTIP_INDICES = dict(
    thumb = 4,
    index = 8,
    middle = 12,
    ring = 16,
    pinky = 20
)

# helpers

def count_pinch_events(
    aperture_m: np.ndarray,
    *,
    close_threshold_m: float,
    release_ratio: float = 1.4
) -> int:
    open_threshold = close_threshold_m * release_ratio
    in_pinch = False
    events = 0

    for dist in aperture_m:
        val = float(dist)
        if not in_pinch and val <= close_threshold_m:
            in_pinch = True
            events += 1
        elif in_pinch and val >= open_threshold:
            in_pinch = False

    return events

def analyze_hand_track(
    kp2d: np.ndarray,
    kp3d_can: np.ndarray,
    frame_size: tuple[int, int],
    detected: np.ndarray,
    dt: float,
    pinch_threshold_m: float
) -> dict[str, Any]:
    detected_count = int(detected.sum())
    coverage = detected_count / max(len(detected), 1)

    if detected_count == 0:
        return dict(
            coverage = 0.0,
            wrist_2d_path = 0.0,
            wrist_2d_speed = 0.0,
            wrist_2d_peak_speed = 0.0,
            wrist_2d_jerk = 0.0,
            pinch_events = 0,
            min_pinch_mm = None,
            mean_pinch_mm = None,
            mean_fingertip_path_mm = 0.0,
            fingertip_paths_mm = {name: 0.0 for name in FINGERTIP_INDICES}
        )

    # normalized 2D wrist trajectory (frame-widths) via Nim

    norm_scale = float(max(frame_size[0], frame_size[1], 1))
    wrist_norm: list[list[float]] = (kp2d[:, 0, :] / norm_scale).tolist()

    # canonical MANO 3D fingertips (anatomical meters -> mm) via Nim

    tip_paths_mm = {
        name: round(
            float(trajectory.path_length(kp3d_can[:, idx, :].tolist())) * 1000.0, 1
        )
        for name, idx in FINGERTIP_INDICES.items()
    }

    aperture = np.linalg.norm(
        kp3d_can[:, FINGERTIP_INDICES['thumb'], :]
        - kp3d_can[:, FINGERTIP_INDICES['index'], :],
        axis = -1
    )

    return dict(
        coverage = round(coverage, 4),
        wrist_2d_path = round(float(trajectory.path_length(wrist_norm)), 4),
        wrist_2d_speed = round(float(trajectory.mean_speed(wrist_norm, dt)), 4),
        wrist_2d_peak_speed = round(float(trajectory.peak_speed(wrist_norm, dt)), 4),
        wrist_2d_jerk = round(float(trajectory.mean_jerk(wrist_norm, dt)), 2),
        pinch_events = count_pinch_events(
            aperture, close_threshold_m = pinch_threshold_m
        ),
        min_pinch_mm = round(float(aperture.min()) * 1000.0, 1),
        mean_pinch_mm = round(float(aperture.mean()) * 1000.0, 1),
        mean_fingertip_path_mm = round(
            float(np.mean(list(tip_paths_mm.values()))), 1
        ),
        fingertip_paths_mm = tip_paths_mm
    )

def quality_verdict(
    coverage: float,
    wrist_2d_path: float,
    fingertip_mm: float,
    min_detection_rate: float
) -> str:
    if coverage == 0.0:
        return 'no_hands'
    if coverage < min_detection_rate:
        return 'low_coverage'
    if wrist_2d_path < 0.03 and fingertip_mm < 20.0:
        return 'nearly_static'
    return 'pass'

# processor

class HandKinematicsProcessor(VideoProcessor):
    slug = 'hand_kinematics'
    display_name = 'Hand Kinematics & Quality (Nim)'
    description = (
        'Symbolic trajectory analysis over WiLoR 3D keypoints using the Nim '
        'extension for canonical fingertip motion (mm), normalized wrist path, '
        'pinch events, and coverage gating.'
    )
    kind = ProcessorKind.SYMBOLIC
    version = '1.2'
    requires = ('wilor_hands',)
    default_enabled = True
    param_specs = (
        ParamSpec(
            name = 'pinch_threshold_m',
            label = 'Pinch threshold (m)',
            param_type = 'float',
            default = 0.035,
            min_value = 0.005,
            max_value = 0.15,
            help_text = 'Thumb-to-index tip distance threshold for pinch counting.'
        ),
        ParamSpec(
            name = 'min_detection_rate',
            label = 'Min coverage',
            param_type = 'float',
            default = 0.5,
            min_value = 0.0,
            max_value = 1.0,
            help_text = 'Minimum fraction of frames with hands to pass quality check.'
        )
    )

    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        npz_path = ctx.upstream_artifact('wilor_hands', 'keypoints_npz')
        pinch_threshold_m = float(ctx.params.get('pinch_threshold_m', 0.035))
        min_detection_rate = float(ctx.params.get('min_detection_rate', 0.5))

        with np.load(npz_path, allow_pickle = False) as data:
            fps = float(np.asarray(data['fps']).reshape(-1)[0])
            dt = 1.0 / max(fps, 1e-3)
            fs = np.asarray(data['frame_size']).reshape(-1)
            frame_size = (int(fs[0]), int(fs[1]))

            has_bimanual = (
                'left_detected' in data.files and 'right_detected' in data.files
            )
            primary = analyze_hand_track(
                np.asarray(data['keypoints_2d'], dtype = np.float64),
                np.asarray(data['keypoints_3d_canonical'], dtype = np.float64),
                frame_size,
                np.asarray(data['detected'], dtype = bool),
                dt,
                pinch_threshold_m
            )

            per_hand = (
                {
                    side: analyze_hand_track(
                        np.asarray(data[f'{side}_keypoints_2d'], dtype = np.float64),
                        np.asarray(
                            data[f'{side}_keypoints_3d_canonical'], dtype = np.float64
                        ),
                        frame_size,
                        np.asarray(data[f'{side}_detected'], dtype = bool),
                        dt,
                        pinch_threshold_m
                    )
                    for side in ('left', 'right')
                }
                if has_bimanual
                else {}
            )

        if has_bimanual:
            left_m, right_m = per_hand['left'], per_hand['right']
            quality = quality_verdict(
                max(left_m['coverage'], right_m['coverage']),
                max(left_m['wrist_2d_path'], right_m['wrist_2d_path']),
                max(
                    left_m['mean_fingertip_path_mm'],
                    right_m['mean_fingertip_path_mm']
                ),
                min_detection_rate
            )
            summary: dict[str, Any] = dict(
                quality = quality,
                left_coverage = left_m['coverage'],
                right_coverage = right_m['coverage'],
                left_fingertip_mm = left_m['mean_fingertip_path_mm'],
                right_fingertip_mm = right_m['mean_fingertip_path_mm'],
                left_pinch_events = left_m['pinch_events'],
                right_pinch_events = right_m['pinch_events'],
                wrist_2d_path = primary['wrist_2d_path'],
                wrist_2d_speed = primary['wrist_2d_speed'],
                min_pinch_aperture_mm = primary['min_pinch_mm']
            )
            full_report: dict[str, Any] = dict(
                quality = quality,
                fps = round(fps, 2),
                left = left_m,
                right = right_m
            )
        else:
            quality = quality_verdict(
                primary['coverage'],
                primary['wrist_2d_path'],
                primary['mean_fingertip_path_mm'],
                min_detection_rate
            )
            summary = dict(
                quality = quality,
                detection_coverage = primary['coverage'],
                wrist_2d_path = primary['wrist_2d_path'],
                wrist_2d_speed = primary['wrist_2d_speed'],
                pinch_events = primary['pinch_events'],
                min_pinch_aperture_mm = primary['min_pinch_mm'],
                mean_fingertip_mm = primary['mean_fingertip_path_mm']
            )
            full_report = dict(
                quality = quality,
                fps = round(fps, 2),
                primary = primary
            )

        report_path = ctx.artifact_path('hand_kinematics.json')
        report_path.write_text(json.dumps(full_report, indent = 2), encoding = 'utf-8')

        return ProcessorOutput(
            summary = summary,
            artifacts = dict(kinematics_json = ctx.relative_media_path(report_path))
        )
