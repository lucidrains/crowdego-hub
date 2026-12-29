from __future__ import annotations

from pathlib import Path
from typing import Any

from django.conf import settings

from hub.hand_assets import list_hand_asset_slugs, resolve_hand_asset
from hub.helpers import exists
from hub.models import ProcessorKind
from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)
from hub.supermimic_trainer import (
    SuperMimicTrainConfig,
    VideoClipSource,
    train_supermimic_policy,
)

# helpers

def resolve_policy_dirs(
    media_root: Path,
    run_id: str,
    save_dir: str = ''
) -> tuple[Path, Path | None]:
    checkpoint_dir = (media_root / 'policies' / run_id).resolve()

    explicit_dir = save_dir.strip()
    if explicit_dir:
        return checkpoint_dir, Path(explicit_dir).expanduser().resolve()

    configured = Path(
        getattr(settings, 'CROWDEGO_POLICIES_DIR', media_root / 'policies')
    ).expanduser().resolve()
    default_policies = (media_root / 'policies').resolve()
    if configured != default_policies:
        return checkpoint_dir, configured

    return checkpoint_dir, None

# processor

class SuperMimicPolicyProcessor(VideoProcessor):
    slug = 'supermimic_policy'
    display_name = 'SuperMimic Policy Trainer'
    description = (
        'Retargets WiLoR 3D MANO trajectories onto any configured MuJoCo hand '
        'asset via differentiable FK, trains a SuperMimic world model + tracking '
        'policy, and saves the .pt checkpoint.'
    )
    kind = ProcessorKind.NEURAL
    version = 'supermimic-0.5.2'
    requires = ('wilor_hands',)
    default_enabled = False
    param_specs = (
        ParamSpec(
            name = 'hand_asset',
            label = 'Hand asset',
            param_type = 'select',
            default = 'ruka_v2',
            choices = (),
            help_text = (
                'Target robot hand slug (presets or custom asset from /hand-assets/).'
            )
        ),
        ParamSpec(
            name = 'hand_side',
            label = 'Hand side',
            param_type = 'select',
            default = 'auto',
            choices = ('auto', 'right', 'left'),
            help_text = 'Select which reconstructed WiLoR hand track to retarget.'
        ),
        ParamSpec(
            name = 'retarget_steps',
            label = 'FK retarget steps',
            param_type = 'int',
            default = 200,
            min_value = 10,
            max_value = 1000,
            help_text = 'Differentiable forward-kinematics optimization steps.'
        ),
        ParamSpec(
            name = 'num_iterations',
            label = 'Training iterations',
            param_type = 'int',
            default = 32,
            min_value = 1,
            max_value = 500,
            help_text = 'SuperMimic world-model + policy update iterations.'
        ),
        ParamSpec(
            name = 'warmup_steps',
            label = 'Warmup env steps',
            param_type = 'int',
            default = 96,
            min_value = 8,
            max_value = 512,
            help_text = 'Random exploration steps before world-model warmup.'
        ),
        ParamSpec(
            name = 'warmup_wm_updates',
            label = 'Warmup WM updates',
            param_type = 'int',
            default = 240,
            min_value = 5,
            max_value = 1000,
            help_text = 'Initial world-model gradient updates before actor training.'
        ),
        ParamSpec(
            name = 'device',
            label = 'Device',
            param_type = 'select',
            default = 'auto',
            choices = ('auto', 'cpu', 'mps', 'cuda'),
            help_text = 'Torch device for world model and policy training.'
        ),
        ParamSpec(
            name = 'save_dir',
            label = 'Export .pt directory',
            param_type = 'str',
            default = '',
            help_text = 'Optional extra directory path to save a copy of the .pt file.'
        ),
        ParamSpec(
            name = 'render_eval_video',
            label = 'Render 3-panel eval MP4',
            param_type = 'bool',
            default = True,
            help_text = (
                'Render side-by-side WiLoR, retargeted reference, and policy rollout.'
            )
        )
    )

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        available = list(list_hand_asset_slugs())
        for param in info['params']:
            if param['name'] == 'hand_asset':
                param['choices'] = available
        return info

    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        npz_path = ctx.upstream_artifact('wilor_hands', 'keypoints_npz')
        wilor_run = ctx.upstream_runs.get('wilor_hands')
        frame_stride = (
            int((wilor_run.params or {}).get('frame_stride', 1))
            if exists(wilor_run)
            else 1
        )

        asset_slug = str(ctx.params.get('hand_asset', 'ruka_v2'))
        _, spec = resolve_hand_asset(asset_slug)

        default_device = str(getattr(settings, 'CROWDEGO_SUPERMIMIC_DEVICE', 'auto'))
        requested_device = str(ctx.params.get('device', 'auto'))
        device = default_device if requested_device == 'auto' else requested_device

        cfg = SuperMimicTrainConfig(
            hand_side = str(ctx.params.get('hand_side', 'auto')),
            device = device,
            retarget_steps = int(ctx.params.get('retarget_steps', 200)),
            num_iterations = int(ctx.params.get('num_iterations', 32)),
            warmup_steps = int(ctx.params.get('warmup_steps', 96)),
            warmup_wm_updates = int(ctx.params.get('warmup_wm_updates', 240)),
            render_eval_video = bool(ctx.params.get('render_eval_video', True))
        )

        checkpoint_dir, export_dir = resolve_policy_dirs(
            ctx.media_root,
            str(ctx.run.id),
            save_dir = str(ctx.params.get('save_dir', ''))
        )

        result = train_supermimic_policy(
            spec,
            [
                VideoClipSource(
                    name = ctx.video.display_title,
                    video_path = ctx.video_path,
                    wilor_npz_path = npz_path,
                    frame_stride = frame_stride,
                    task_label = ctx.video.task_label
                )
            ],
            ctx.output_dir,
            config = cfg,
            checkpoint_dir = checkpoint_dir,
            export_dir = export_dir,
            run_tag = str(ctx.run.id)[:8]
        )

        artifacts: dict[str, str] = dict(
            policy_pt = ctx.relative_media_path(result.checkpoint_path),
            retargeted_npz = ctx.relative_media_path(result.retargeted_npz_path),
            metrics_json = ctx.relative_media_path(result.metrics_json_path)
        )
        if exists(result.eval_video_path) and result.eval_video_path.exists():
            artifacts['eval_mp4'] = ctx.relative_media_path(result.eval_video_path)
        if exists(result.convergence_png_path) and result.convergence_png_path.exists():
            artifacts['convergence_png'] = ctx.relative_media_path(
                result.convergence_png_path
            )

        return ProcessorOutput(summary = result.summary, artifacts = artifacts)
