from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db import transaction
from django.utils import timezone
from procrastinate.contrib.django import app

from hub.hand_assets import hand_asset_to_spec
from hub.helpers import default, exists
from hub.models import ProcessingRun, RunStatus, TrainingJob
from hub.processors import ProcessingContext, get_processor
from hub.processors.supermimic_policy import resolve_policy_dirs
from hub.supermimic_trainer import (
    SuperMimicTrainConfig,
    VideoClipSource,
    train_supermimic_policy,
)
from hub.vla_trainer import VLATrainConfig, train_vla_policy

ALLOWED_VIDEO_UPDATE_FIELDS = frozenset({
    'duration_seconds',
    'fps',
    'width',
    'height',
    'frame_count',
    'has_hands',
    'is_egocentric',
    'egocentric_score',
    'thumbnail'
})

# procrastinate task

@app.task(name = 'hub.run_processor', queue = 'symbolic')
def run_processor_job(run_id: str) -> dict[str, Any]:
    return execute_processing_run(run_id)

@app.task(name = 'hub.run_training_job', queue = 'neural')
def run_training_job_task(job_id: str) -> dict[str, Any]:
    return execute_training_job(job_id)

def defer_run_job(run_id: UUID | str, queue: str) -> int:
    job_id = run_processor_job.configure(queue = queue).defer(run_id = str(run_id))
    return int(job_id)

def defer_training_job(job_id: UUID | str, queue: str = 'neural') -> int:
    pid = run_training_job_task.configure(queue = queue).defer(job_id = str(job_id))
    return int(pid)

# dag helpers

def resolve_upstream_runs(
    run: ProcessingRun,
    required_slugs: tuple[str, ...]
) -> dict[str, ProcessingRun]:
    upstream: dict[str, ProcessingRun] = {}
    dep_ids = [str(dep_id) for dep_id in (run.depends_on or [])]

    if dep_ids:
        for dep_run in ProcessingRun.objects.filter(
            pk__in = dep_ids, status = RunStatus.SUCCEEDED
        ):
            upstream[dep_run.processor] = dep_run

    for slug in required_slugs:
        if slug in upstream:
            continue
        latest = (
            ProcessingRun.objects.filter(
                video_id = run.video_id,
                processor = slug,
                status = RunStatus.SUCCEEDED
            )
            .order_by('-finished_at', '-created_at')
            .first()
        )
        if exists(latest):
            upstream[slug] = latest

    return upstream

def collect_ready_dependents(completed_run: ProcessingRun) -> list[tuple[UUID, str]]:
    completed_id = str(completed_run.id)
    waiting_runs = list(
        ProcessingRun.objects.select_for_update().filter(
            video_id = completed_run.video_id,
            status = RunStatus.WAITING
        )
    )
    candidates = [
        run for run in waiting_runs
        if completed_id in [str(dep) for dep in (run.depends_on or [])]
    ]
    if not candidates:
        return []

    all_dep_ids = {
        str(dep)
        for run in candidates
        for dep in (run.depends_on or [])
    }
    succeeded_ids = {
        str(pk)
        for pk in ProcessingRun.objects.filter(
            pk__in = all_dep_ids, status = RunStatus.SUCCEEDED
        ).values_list('pk', flat = True)
    }

    ready: list[tuple[UUID, str]] = []
    for run in candidates:
        deps = [str(dep) for dep in (run.depends_on or [])]
        if all(dep in succeeded_ids for dep in deps):
            run.status = RunStatus.QUEUED
            run.save(update_fields = ['status'])
            ready.append((run.id, run.queue))

    return ready

def cascade_skip_dependents(
    source_run: ProcessingRun,
    *,
    reason: str | None = None
) -> None:
    waiting_runs = list(
        ProcessingRun.objects.select_for_update().filter(
            video_id = source_run.video_id,
            status = RunStatus.WAITING
        )
    )
    if not waiting_runs:
        return

    skip_message = reason or (
        f"Skipped because upstream processor '{source_run.processor}' failed."
    )
    blocked_ids = {str(source_run.id)}
    changed = True
    now = timezone.now()

    while changed:
        changed = False
        for run in waiting_runs:
            if run.status != RunStatus.WAITING:
                continue
            deps = [str(dep) for dep in (run.depends_on or [])]
            if any(dep in blocked_ids for dep in deps):
                run.status = RunStatus.SKIPPED
                run.error = skip_message
                run.finished_at = now
                run.save(update_fields = ['status', 'error', 'finished_at'])
                blocked_ids.add(str(run.id))
                changed = True

# execution

def execute_processing_run(run_id: str) -> dict[str, Any]:
    with transaction.atomic():
        run = (
            ProcessingRun.objects.select_related('video')
            .select_for_update()
            .get(pk = run_id)
        )
        if run.status in {RunStatus.SUCCEEDED, RunStatus.SKIPPED}:
            return dict(run.summary)

        run.status = RunStatus.RUNNING
        run.started_at = timezone.now()
        run.error = ''
        run.save(update_fields = ['status', 'started_at', 'error'])

    try:
        processor = get_processor(run.processor)
        upstream_runs = resolve_upstream_runs(run, processor.requires)
        media_root = Path(settings.MEDIA_ROOT).resolve()
        output_dir = media_root / 'artifacts' / str(run.video_id) / str(run.id)

        ctx = ProcessingContext(
            video = run.video,
            run = run,
            video_path = Path(run.video.file.path),
            output_dir = output_dir,
            media_root = media_root,
            params = processor.coerce_params(run.params),
            upstream_runs = upstream_runs
        )
        output = processor.run(ctx)
    except Exception as exc:
        tb = traceback.format_exc()
        with transaction.atomic():
            failed = ProcessingRun.objects.select_for_update().get(pk = run_id)
            failed.status = RunStatus.FAILED
            failed.error = f'{type(exc).__name__}: {exc}\n\n{tb}'
            failed.finished_at = timezone.now()
            failed.save(update_fields = ['status', 'error', 'finished_at'])
            cascade_skip_dependents(failed)
        raise

    with transaction.atomic():
        completed = (
            ProcessingRun.objects.select_related('video')
            .select_for_update()
            .get(pk = run_id)
        )
        completed.status = RunStatus.SUCCEEDED
        completed.summary = output.summary
        completed.artifacts = output.artifacts
        completed.finished_at = timezone.now()
        completed.save(
            update_fields = ['status', 'summary', 'artifacts', 'finished_at']
        )

        if output.video_updates:
            video = completed.video
            updated_fields: list[str] = []
            for field_name, value in output.video_updates.items():
                if field_name in ALLOWED_VIDEO_UPDATE_FIELDS and exists(value):
                    setattr(video, field_name, value)
                    updated_fields.append(field_name)
            if updated_fields:
                video.save(update_fields = updated_fields)

        if output.halt_dependents:
            gate_reason = (
                f"Skipped by gate '{completed.processor}': {output.halt_reason}"
                if output.halt_reason
                else f"Skipped by gate '{completed.processor}'."
            )
            cascade_skip_dependents(completed, reason = gate_reason)
            ready_dependents: list[tuple[UUID, str]] = []
        else:
            ready_dependents = collect_ready_dependents(completed)

    for dep_id, queue in ready_dependents:
        job_id = defer_run_job(dep_id, queue)
        ProcessingRun.objects.filter(pk = dep_id).update(procrastinate_job_id = job_id)

    return output.summary

# supermimic training job execution

def execute_training_job(job_id: str) -> dict[str, Any]:
    with transaction.atomic():
        job = (
            TrainingJob.objects.select_related('hand_asset')
            .select_for_update()
            .get(pk = job_id)
        )
        if job.status == RunStatus.SUCCEEDED:
            return dict(job.summary)

        job.status = RunStatus.RUNNING
        job.started_at = timezone.now()
        job.error = ''
        job.save(update_fields = ['status', 'started_at', 'error'])

    try:
        media_root = Path(settings.MEDIA_ROOT).resolve()
        output_dir = media_root / 'trainings' / str(job.id)
        videos = list(job.videos.all().order_by('created_at'))
        if not videos:
            raise ValueError('TrainingJob has no videos attached.')

        clip_sources: list[VideoClipSource] = []
        for video in videos:
            wilor_run = (
                ProcessingRun.objects.filter(
                    video = video,
                    processor = 'wilor_hands',
                    status = RunStatus.SUCCEEDED
                )
                .order_by('-finished_at', '-created_at')
                .first()
            )
            if not exists(wilor_run):
                continue
            rel_npz = (wilor_run.artifacts or {}).get('keypoints_npz')
            if not rel_npz:
                continue
            npz_path = (media_root / str(rel_npz)).resolve()
            if not npz_path.is_file():
                continue

            stride = int((wilor_run.params or {}).get('frame_stride', 1))
            clip_sources.append(
                VideoClipSource(
                    name = video.display_title,
                    video_path = Path(video.file.path),
                    wilor_npz_path = npz_path,
                    frame_stride = stride,
                    task_label = video.task_label
                )
            )

        if not clip_sources:
            raise FileNotFoundError(
                'None of the selected videos have a succeeded wilor_hands '
                'keypoints_npz artifact.'
            )

        spec = hand_asset_to_spec(job.hand_asset)
        params = dict(job.params or {})
        default_device = str(getattr(settings, 'CROWDEGO_SUPERMIMIC_DEVICE', 'auto'))
        requested_device = str(params.get('device', 'auto'))
        device = default_device if requested_device == 'auto' else requested_device

        cfg = SuperMimicTrainConfig(
            hand_side = str(params.get('hand_side', 'auto')),
            device = device,
            seed = int(params.get('seed', 42)),
            retarget_steps = int(params.get('retarget_steps', 200)),
            num_iterations = int(params.get('num_iterations', 32)),
            num_envs = int(params.get('num_envs', 16)),
            warmup_steps = int(params.get('warmup_steps', 96)),
            warmup_wm_updates = int(params.get('warmup_wm_updates', 240)),
            batch_size = int(params.get('batch_size', 256)),
            wm_updates = int(params.get('wm_updates', 18)),
            policy_updates = int(params.get('policy_updates', 6)),
            render_eval_video = bool(params.get('render_eval_video', True))
        )

        checkpoint_dir, export_dir = resolve_policy_dirs(
            media_root, str(job.id), save_dir = job.save_dir
        )

        result = train_supermimic_policy(
            spec,
            clip_sources,
            output_dir,
            config = cfg,
            checkpoint_dir = checkpoint_dir,
            export_dir = export_dir,
            run_tag = str(job.id)[:8]
        )

        vla_result = None
        if bool(params.get('train_vla', False)):
            vla_cfg = VLATrainConfig(
                device = device,
                seed = int(params.get('seed', 42)),
                obs_source = str(params.get('vla_obs_source', 'sim_render')),
                rollouts_per_clip = int(params.get('vla_rollouts_per_clip', 6)),
                dagger_rounds = int(params.get('vla_dagger_rounds', 2)),
                action_chunk_len = int(params.get('vla_action_chunk_len', 4)),
                num_train_steps = int(params.get('vla_train_steps', 500)),
                image_size = int(params.get('vla_image_size', 64)),
                use_language = bool(params.get('vla_use_language', False)),
                render_eval_video = bool(params.get('render_eval_video', True))
            )
            vla_result = train_vla_policy(
                spec,
                result.checkpoint_path,
                result.retargeted_npz_path,
                output_dir / 'vla',
                config = vla_cfg,
                checkpoint_dir = checkpoint_dir,
                export_dir = export_dir,
                run_tag = str(job.id)[:8],
                fallback_video_paths = [src.video_path for src in clip_sources],
                fallback_task_labels = [src.task_label for src in clip_sources]
            )
    except Exception as exc:
        tb = traceback.format_exc()
        with transaction.atomic():
            failed = TrainingJob.objects.select_for_update().get(pk = job_id)
            failed.status = RunStatus.FAILED
            failed.error = f'{type(exc).__name__}: {exc}\n\n{tb}'
            failed.finished_at = timezone.now()
            failed.save(update_fields = ['status', 'error', 'finished_at'])
        raise

    def rel(path: Path) -> str:
        return path.resolve().relative_to(media_root).as_posix()

    ckpt_rel = rel(result.checkpoint_path)
    artifacts: dict[str, str] = dict(
        policy_pt = ckpt_rel,
        retargeted_npz = rel(result.retargeted_npz_path),
        metrics_json = rel(result.metrics_json_path)
    )
    if exists(result.eval_video_path) and result.eval_video_path.exists():
        artifacts['eval_mp4'] = rel(result.eval_video_path)
    if exists(result.convergence_png_path) and result.convergence_png_path.exists():
        artifacts['convergence_png'] = rel(result.convergence_png_path)

    merged_summary = dict(result.summary)
    if exists(vla_result):
        artifacts['vla_policy_pt'] = rel(vla_result.checkpoint_path)
        artifacts['sim_rollouts_npz'] = rel(vla_result.rollouts_npz_path)
        artifacts['vla_metrics_json'] = rel(vla_result.metrics_json_path)
        if exists(vla_result.eval_video_path) and vla_result.eval_video_path.exists():
            artifacts['vla_eval_mp4'] = rel(vla_result.eval_video_path)
        if exists(vla_result.loss_png_path) and vla_result.loss_png_path.exists():
            artifacts['vla_loss_png'] = rel(vla_result.loss_png_path)
        merged_summary['vla_model'] = vla_result.summary.get('model', 'PiZero VLA')
        merged_summary['vla_flow_loss'] = vla_result.summary.get('flow_loss', '')
        merged_summary['vla_action_mae'] = vla_result.summary.get('eval_action_mae')
        if 'vla_track_return' in vla_result.summary:
            merged_summary['vla_track_return'] = vla_result.summary['vla_track_return']
        if 'vla_tip_error_mm' in vla_result.summary:
            merged_summary['vla_tip_error_mm'] = vla_result.summary['vla_tip_error_mm']
        merged_summary['vla_saved_pt_path'] = vla_result.summary.get(
            'saved_pt_path', ''
        )

    exported_str = str(default(result.exported_checkpoint_path, result.checkpoint_path))

    with transaction.atomic():
        completed = TrainingJob.objects.select_for_update().get(pk = job_id)
        completed.status = RunStatus.SUCCEEDED
        completed.checkpoint_path = ckpt_rel
        completed.exported_checkpoint_path = exported_str
        completed.summary = merged_summary
        completed.artifacts = artifacts
        completed.finished_at = timezone.now()
        completed.save(
            update_fields = [
                'status',
                'checkpoint_path',
                'exported_checkpoint_path',
                'summary',
                'artifacts',
                'finished_at'
            ]
        )

    return merged_summary
