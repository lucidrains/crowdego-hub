from __future__ import annotations

from pathlib import Path

from django.conf import settings

from hub.hand_assets import resolve_hand_asset
from hub.helpers import exists
from hub.models import ProcessorKind
from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)
from hub.processors.supermimic_policy import resolve_policy_dirs
from hub.vla_trainer import VLATrainConfig, train_vla_policy


class VLAPolicyProcessor(VideoProcessor):
    slug = 'vla_policy'
    display_name = 'PiZero VLA Trainer'
    description = (
        'Acquires DAgger-perturbed robot actions + proprio from the SuperMimic RL '
        'teacher in MuJoCo and trains a lucidrains SigLIP + PiZero VLA policy (.pt) '
        'with optional language conditioning.'
    )
    kind = ProcessorKind.NEURAL
    version = 'pizero-0.6.9'
    requires = ('supermimic_policy',)
    default_enabled = False
    param_specs = (
        ParamSpec(
            name = 'obs_source',
            label = 'Visual obs source',
            param_type = 'select',
            default = 'sim_render',
            choices = ('sim_render', 'video_crop'),
            help_text = (
                'sim_render pairs exact MuJoCo state renders with DAgger actions '
                '(enables closed-loop eval); video_crop uses real hand crops.'
            )
        ),
        ParamSpec(
            name = 'rollouts_per_clip',
            label = 'Sim rollouts / clip',
            param_type = 'int',
            default = 6,
            min_value = 1,
            max_value = 32,
            help_text = (
                '1 clean + (K-1) perturbed DAgger rollouts collected from the RL '
                'teacher.'
            )
        ),
        ParamSpec(
            name = 'action_chunk_len',
            label = 'Action chunk length',
            param_type = 'int',
            default = 4,
            min_value = 1,
            max_value = 32,
            help_text = 'Future action horizon predicted per PiZero flow sample.'
        ),
        ParamSpec(
            name = 'dagger_rounds',
            label = 'Online DAgger rounds',
            param_type = 'int',
            default = 2,
            min_value = 0,
            max_value = 10,
            help_text = (
                'Student sim rollouts relabeled by the RL teacher to eliminate '
                'closed-loop drift.'
            )
        ),
        ParamSpec(
            name = 'num_train_steps',
            label = 'VLA train steps',
            param_type = 'int',
            default = 500,
            min_value = 10,
            max_value = 5000,
            help_text = 'Initial flow-matching gradient steps for SigLIP + PiZero.'
        ),
        ParamSpec(
            name = 'image_size',
            label = 'Image size (px)',
            param_type = 'int',
            default = 64,
            min_value = 32,
            max_value = 224,
            help_text = 'Square RGB input resolution for SigLIP.'
        ),
        ParamSpec(
            name = 'use_language',
            label = 'Enable language conditioning',
            param_type = 'bool',
            default = False,
            help_text = (
                'Optional: when enabled, conditions PiZero on task_label byte '
                'tokens (with dropout).'
            )
        ),
        ParamSpec(
            name = 'device',
            label = 'Device',
            param_type = 'select',
            default = 'auto',
            choices = ('auto', 'cpu', 'mps', 'cuda'),
            help_text = 'Torch device for PiZero VLA training.'
        ),
        ParamSpec(
            name = 'save_dir',
            label = 'Export .pt directory',
            param_type = 'str',
            default = '',
            help_text = 'Optional extra directory path to copy the VLA .pt checkpoint.'
        ),
        ParamSpec(
            name = 'render_eval_video',
            label = 'Render 4-panel flow MP4',
            param_type = 'bool',
            default = True,
            help_text = 'Render Video+WiLoR | FK Ref | RL Teacher | PiZero VLA.'
        )
    )

    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        teacher_pt = ctx.upstream_artifact('supermimic_policy', 'policy_pt')
        retargeted_npz = ctx.upstream_artifact('supermimic_policy', 'retargeted_npz')

        sm_run = ctx.upstream_runs.get('supermimic_policy')
        asset_slug = 'ruka_v2'
        if exists(sm_run):
            asset_slug = str(
                (sm_run.summary or {}).get('hand_asset')
                or (sm_run.params or {}).get('hand_asset')
                or 'ruka_v2'
            )
        _, spec = resolve_hand_asset(asset_slug)

        default_device = str(getattr(settings, 'CROWDEGO_SUPERMIMIC_DEVICE', 'auto'))
        requested_device = str(ctx.params.get('device', 'auto'))
        device = default_device if requested_device == 'auto' else requested_device

        cfg = VLATrainConfig(
            device = device,
            obs_source = str(ctx.params.get('obs_source', 'sim_render')),
            rollouts_per_clip = int(ctx.params.get('rollouts_per_clip', 6)),
            dagger_rounds = int(ctx.params.get('dagger_rounds', 2)),
            action_chunk_len = int(ctx.params.get('action_chunk_len', 4)),
            num_train_steps = int(ctx.params.get('num_train_steps', 500)),
            image_size = int(ctx.params.get('image_size', 64)),
            use_language = bool(ctx.params.get('use_language', False)),
            render_eval_video = bool(ctx.params.get('render_eval_video', True))
        )

        checkpoint_dir, export_dir = resolve_policy_dirs(
            ctx.media_root,
            str(ctx.run.id),
            save_dir = str(ctx.params.get('save_dir', ''))
        )

        result = train_vla_policy(
            spec,
            teacher_pt,
            retargeted_npz,
            ctx.output_dir,
            config = cfg,
            checkpoint_dir = checkpoint_dir,
            export_dir = export_dir,
            run_tag = str(ctx.run.id)[:8],
            fallback_video_paths = (Path(ctx.video_path),),
            fallback_task_labels = (ctx.video.task_label,)
        )

        artifacts: dict[str, str] = dict(
            vla_policy_pt = ctx.relative_media_path(result.checkpoint_path),
            sim_rollouts_npz = ctx.relative_media_path(result.rollouts_npz_path),
            vla_metrics_json = ctx.relative_media_path(result.metrics_json_path)
        )
        if exists(result.eval_video_path) and result.eval_video_path.exists():
            artifacts['vla_eval_mp4'] = ctx.relative_media_path(result.eval_video_path)
        if exists(result.loss_png_path) and result.loss_png_path.exists():
            artifacts['vla_loss_png'] = ctx.relative_media_path(result.loss_png_path)

        return ProcessorOutput(summary = result.summary, artifacts = artifacts)
