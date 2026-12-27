from __future__ import annotations

import json
from typing import Any

import numpy as np

from hub.models import ProcessorKind
from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)

# scoring

def score_egocentric_signals(frames: list[dict[str, Any]]) -> dict[str, Any]:
    bimanual_ego, bimanual_total = 0, 0
    single_ego, single_total = 0, 0
    areas: list[float] = []
    lower_anchored, total_hands = 0, 0

    for item in frames:
        hands = item.get('hands') or []
        if not hands:
            continue

        left_hands = [h for h in hands if h.get('side') == 'left']
        right_hands = [h for h in hands if h.get('side') == 'right']

        # first-person POV invariant: left hand sits left of right hand (x_l < x_r)

        if left_hands and right_hands:
            best_l = max(left_hands, key = lambda h: float(h.get('conf', 0.0)))
            best_r = max(right_hands, key = lambda h: float(h.get('conf', 0.0)))
            bimanual_total += 1
            bimanual_ego += int(
                float(best_l['center_norm'][0]) < float(best_r['center_norm'][0])
            )
        else:
            for h in hands:
                cx = float(h['center_norm'][0])
                single_total += 1
                is_ego_side = (h.get('side') == 'right' and cx >= 0.45) or (
                    h.get('side') == 'left' and cx <= 0.55
                )
                single_ego += int(is_ego_side)

        for h in hands:
            total_hands += 1
            areas.append(float(h.get('area_ratio', 0.0)))
            cy = float(h['center_norm'][1])
            y1 = float(h['bbox_norm'][3])
            lower_anchored += int(cy >= 0.42 or y1 >= 0.85)

    if bimanual_total > 0 and single_total > 0:
        lr_polarity = (
            0.75 * (bimanual_ego / bimanual_total)
            + 0.25 * (single_ego / single_total)
        )
    elif bimanual_total > 0:
        lr_polarity = bimanual_ego / bimanual_total
    elif single_total > 0:
        lr_polarity = single_ego / single_total
    else:
        lr_polarity = 0.5

    mean_area = float(np.mean(areas)) if areas else 0.0
    hand_scale_score = float(np.clip((mean_area - 0.01) / 0.03, 0.0, 1.0))
    lower_anchor_score = lower_anchored / max(total_hands, 1)

    egocentric_score = (
        0.60 * lr_polarity
        + 0.25 * hand_scale_score
        + 0.15 * lower_anchor_score
    )

    return dict(
        egocentric_score = round(egocentric_score, 4),
        lr_polarity_score = round(lr_polarity, 4),
        hand_scale_score = round(hand_scale_score, 4),
        lower_anchor_score = round(lower_anchor_score, 4),
        mean_hand_area_ratio = round(mean_area, 5),
        bimanual_sample_frames = bimanual_total
    )

# processor

class EgocentricClassifierProcessor(VideoProcessor):
    slug = 'egocentric_classify'
    display_name = 'Stage 2: Egocentric Classifier'
    description = (
        'Symbolic viewpoint classifier using L/R hand lateral polarity, '
        'viewport scale, and lower-workspace anchoring from Stage 1 detections. '
        'Tags videos by default; optionally gates non-egocentric uploads.'
    )
    kind = ProcessorKind.SYMBOLIC
    version = 'ego-geom-1.0'
    requires = ('hand_detect',)
    default_enabled = True
    param_specs = (
        ParamSpec(
            name = 'egocentric_threshold',
            label = 'Egocentric threshold',
            param_type = 'float',
            default = 0.6,
            min_value = 0.1,
            max_value = 0.95,
            help_text = 'Minimum composite score in [0, 1] to classify as egocentric.'
        ),
        ParamSpec(
            name = 'require_egocentric',
            label = 'Skip WiLoR if non-egocentric',
            param_type = 'bool',
            default = False,
            help_text = 'If enabled, halts downstream ViT-H on non-egocentric clips.'
        )
    )

    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        det_path = ctx.upstream_artifact('hand_detect', 'detections_json')
        det_data = json.loads(det_path.read_text(encoding = 'utf-8'))
        frames = list(det_data.get('frames') or [])

        threshold = float(ctx.params.get('egocentric_threshold', 0.6))
        require_egocentric = bool(ctx.params.get('require_egocentric', False))

        signals = score_egocentric_signals(frames)
        score = float(signals['egocentric_score'])
        is_egocentric = score >= threshold
        viewpoint = 'egocentric' if is_egocentric else 'non_egocentric'

        report = dict(
            **signals,
            is_egocentric = is_egocentric,
            viewpoint = viewpoint,
            threshold = threshold,
            require_egocentric = require_egocentric
        )
        report_path = ctx.artifact_path('egocentric_report.json')
        report_path.write_text(json.dumps(report, indent = 2), encoding = 'utf-8')

        summary = dict(
            viewpoint = viewpoint,
            egocentric_score = score,
            lr_polarity = signals['lr_polarity_score'],
            hand_scale_score = signals['hand_scale_score'],
            lower_anchor_score = signals['lower_anchor_score'],
            bimanual_samples = signals['bimanual_sample_frames']
        )

        halt = require_egocentric and not is_egocentric
        halt_reason = (
            f'Classified as non-egocentric (score={score:.2f} < {threshold:.2f}).'
            if halt
            else ''
        )

        return ProcessorOutput(
            summary = summary,
            artifacts = dict(egocentric_json = ctx.relative_media_path(report_path)),
            video_updates = dict(
                is_egocentric = is_egocentric,
                egocentric_score = score
            ),
            halt_dependents = halt,
            halt_reason = halt_reason
        )
