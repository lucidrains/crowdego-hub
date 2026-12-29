from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from django.db import transaction
from django.utils.text import slugify

from hub.hand_assets import (
    HandAssetError,
    ensure_builtin_hand_assets,
    hand_asset_to_spec,
    inspect_hand_asset,
)
from hub.helpers import exists
from hub.models import (
    ActuatorMode,
    AssetFormat,
    HandAsset,
    ProcessingRun,
    ProcessorKind,
    RunStatus,
    TrainingJob,
    Video,
)
from hub.processors import registry, resolve_execution_order
from hub.tasks import defer_run_job, defer_training_job

ALLOWED_VIDEO_EXTENSIONS = frozenset({'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'})
ALLOWED_HAND_ASSET_EXTENSIONS = frozenset({'.xml', '.urdf'})
FULL_PIPELINE_SLUGS = ('video_metadata', 'hand_kinematics', 'vla_policy')

class UploadValidationError(ValueError):
    pass

# validation

def validate_video_upload(uploaded_file: UploadedFile) -> None:
    ext = Path(uploaded_file.name or '').suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise UploadValidationError(
            f"Unsupported video format '{ext or '(none)'}'. Allowed: {allowed}."
        )

    size = uploaded_file.size or 0
    if size <= 0:
        raise UploadValidationError('Uploaded video file is empty.')

    max_bytes = int(
        getattr(settings, 'CROWDEGO_MAX_VIDEO_UPLOAD_BYTES', 500 * 1024 * 1024)
    )
    if size > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise UploadValidationError(
            f'Video exceeds the {limit_mb:.0f} MB upload limit.'
        )

# pipeline dispatch

def enqueue_pipeline(
    video: Video,
    processor_slugs: Sequence[str],
    *,
    params_by_processor: Mapping[str, Mapping[str, Any]] | None = None,
    reuse_succeeded: bool = False
) -> list[ProcessingRun]:
    selected = [slug for slug in processor_slugs if slug] or registry.default_slugs()
    ordered_processors = resolve_execution_order(selected)
    explicit_set = set(selected)
    raw_params = params_by_processor or {}

    existing_succeeded: dict[str, ProcessingRun] = {}
    if reuse_succeeded:
        for existing in ProcessingRun.objects.filter(
            video = video, status = RunStatus.SUCCEEDED
        ).order_by('finished_at', 'created_at'):
            existing_succeeded[existing.processor] = existing

        needed_slugs: set[str] = set()
        proc_map = {proc.slug: proc for proc in ordered_processors}
        stack = list(selected)
        while stack:
            slug = stack.pop()
            if slug in needed_slugs:
                continue
            needed_slugs.add(slug)
            if slug not in explicit_set and slug in existing_succeeded:
                continue
            for req in proc_map[slug].requires:
                stack.append(req)
        ordered_processors = [
            proc for proc in ordered_processors if proc.slug in needed_slugs
        ]

    created_runs: list[ProcessingRun] = []
    run_by_slug: dict[str, ProcessingRun] = {}

    with transaction.atomic():
        for proc in ordered_processors:
            if (
                reuse_succeeded
                and proc.slug not in explicit_set
                and proc.slug in existing_succeeded
            ):
                run_by_slug[proc.slug] = existing_succeeded[proc.slug]
                continue

            dep_runs = [run_by_slug[req] for req in proc.requires if req in run_by_slug]
            has_pending = any(dep.status != RunStatus.SUCCEEDED for dep in dep_runs)

            run = ProcessingRun.objects.create(
                video = video,
                processor = proc.slug,
                kind = proc.kind,
                queue = proc.queue,
                processor_version = proc.version,
                status = RunStatus.WAITING if has_pending else RunStatus.QUEUED,
                depends_on = [str(dep.id) for dep in dep_runs],
                params = proc.coerce_params(raw_params.get(proc.slug))
            )
            run_by_slug[proc.slug] = run
            created_runs.append(run)

        for run in created_runs:
            if run.status == RunStatus.QUEUED:
                run.procrastinate_job_id = defer_run_job(run.id, run.queue)
                run.save(update_fields = ['procrastinate_job_id'])

    return created_runs

def resolve_pipeline_preset(
    preset: str,
    processor_slugs: Sequence[str] | None,
    params_by_processor: Mapping[str, Mapping[str, Any]] | None,
    *,
    hand_asset: str = ''
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    clean_preset = preset.strip().lower()
    merged_params: dict[str, dict[str, Any]] = {
        str(slug): dict(cfg)
        for slug, cfg in (params_by_processor or {}).items()
    }

    if clean_preset in {'full', 'full_vla', 'rl_vla'}:
        selected = list(FULL_PIPELINE_SLUGS)
    elif clean_preset in {'rl', 'supermimic'}:
        selected = ['video_metadata', 'hand_kinematics', 'supermimic_policy']
    else:
        selected = (
            list(processor_slugs) if processor_slugs else registry.default_slugs()
        )

    if hand_asset.strip() and (
        'supermimic_policy' in selected or 'vla_policy' in selected
    ):
        sm_params = dict(merged_params.get('supermimic_policy', {}))
        sm_params.setdefault('hand_asset', hand_asset.strip())
        merged_params['supermimic_policy'] = sm_params

    return selected, merged_params

def create_video_and_enqueue(
    uploaded_file: UploadedFile,
    *,
    title: str = '',
    task_label: str = '',
    processor_slugs: Sequence[str] | None = None,
    params_by_processor: Mapping[str, Mapping[str, Any]] | None = None,
    preset: str = '',
    hand_asset: str = ''
) -> tuple[Video, list[ProcessingRun]]:
    validate_video_upload(uploaded_file)

    selected, raw_params = resolve_pipeline_preset(
        preset, processor_slugs, params_by_processor, hand_asset = hand_asset
    )

    for proc in resolve_execution_order(selected):
        proc.coerce_params(raw_params.get(proc.slug))

    with transaction.atomic():
        video = Video.objects.create(
            title = title.strip(),
            task_label = task_label.strip(),
            file = uploaded_file,
            original_filename = uploaded_file.name or 'upload.mp4',
            content_type = getattr(uploaded_file, 'content_type', '') or '',
            file_size = uploaded_file.size or 0
        )
        runs = enqueue_pipeline(
            video,
            selected,
            params_by_processor = raw_params,
            reuse_succeeded = False
        )

    return video, runs

# hand asset management

def create_or_update_hand_asset(
    *,
    slug: str = '',
    name: str,
    description: str = '',
    asset_format: str = AssetFormat.MJCF,
    source_path: str = '',
    uploaded_file: UploadedFile | None = None,
    mesh_dir: str = '',
    actuator_mode: str = ActuatorMode.AUTO,
    actuator_gear: float = 0.32,
    joint_damping: float = 0.015,
    joint_armature: float = 0.002,
    substeps: int = 8,
    config: Mapping[str, Any] | None = None,
    clone_from_slug: str = '',
    validate_mujoco: bool = False
) -> tuple[HandAsset, dict[str, Any] | None]:
    ensure_builtin_hand_assets()

    clean_name = name.strip()
    if not clean_name:
        raise HandAssetError('Hand asset name is required.')

    clean_slug = slugify(slug.strip() or clean_name).replace('-', '_')
    if not clean_slug:
        raise HandAssetError('Hand asset slug could not be derived from name.')

    if asset_format not in AssetFormat.values:
        raise HandAssetError(f"Unsupported asset_format '{asset_format}'.")
    if actuator_mode not in ActuatorMode.values:
        raise HandAssetError(f"Unsupported actuator_mode '{actuator_mode}'.")

    if exists(uploaded_file):
        ext = Path(uploaded_file.name or '').suffix.lower()
        if ext not in ALLOWED_HAND_ASSET_EXTENSIONS:
            raise HandAssetError(
                f"Unsupported hand asset file '{ext or '(none)'}'. Use .xml or .urdf."
            )

    merged_config: dict[str, Any] = {}
    if clone_from_slug.strip():
        base = HandAsset.objects.filter(slug = clone_from_slug.strip()).first()
        if not exists(base):
            raise HandAssetError(f"Base preset '{clone_from_slug}' does not exist.")
        if isinstance(base.config, dict):
            merged_config = dict(base.config)
            merged_config.pop('preset_downloader', None)

    if exists(config):
        merged_config.update(dict(config))

    existing = HandAsset.objects.filter(slug = clean_slug).first()
    if exists(existing):
        existing.name = clean_name
        if description:
            existing.description = description.strip()
        existing.asset_format = asset_format
        if source_path.strip():
            existing.source_path = source_path.strip()
        if exists(uploaded_file):
            existing.asset_file = uploaded_file
        existing.mesh_dir = mesh_dir.strip()
        existing.actuator_mode = actuator_mode
        existing.actuator_gear = float(actuator_gear)
        existing.joint_damping = float(joint_damping)
        existing.joint_armature = float(joint_armature)
        existing.substeps = max(1, int(substeps))
        if merged_config:
            existing.config = merged_config
        existing.save()
        asset = existing
    else:
        asset = HandAsset.objects.create(
            slug = clean_slug,
            name = clean_name,
            description = description.strip(),
            asset_format = asset_format,
            source_path = source_path.strip(),
            asset_file = uploaded_file or '',
            mesh_dir = mesh_dir.strip(),
            actuator_mode = actuator_mode,
            actuator_gear = float(actuator_gear),
            joint_damping = float(joint_damping),
            joint_armature = float(joint_armature),
            substeps = max(1, int(substeps)),
            config = merged_config,
            is_builtin = False
        )

    inspection: dict[str, Any] | None = None
    if validate_mujoco:
        inspection = inspect_hand_asset(hand_asset_to_spec(asset))
        if not inspection['valid']:
            raise HandAssetError('; '.join(inspection['errors']))

    return asset, inspection

# supermimic multi-video training dispatch

def coerce_training_params(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    src = raw or {}
    hand_side = str(src.get('hand_side', 'auto')).strip().lower() or 'auto'
    if hand_side not in {'auto', 'right', 'left'}:
        raise ValueError("hand_side must be 'auto', 'right', or 'left'.")

    device = str(src.get('device', 'auto')).strip().lower() or 'auto'
    if device not in {'auto', 'cpu', 'mps', 'cuda'}:
        raise ValueError("device must be 'auto', 'cpu', 'mps', or 'cuda'.")

    def bounded_int(key: str, default_val: int, lo: int, hi: int) -> int:
        raw_val = src.get(key, default_val)
        val = int(default_val if raw_val in (None, '') else raw_val)
        if val < lo or val > hi:
            raise ValueError(f'{key} must be between {lo} and {hi}.')
        return val

    def coerce_bool(key: str, default_val: bool) -> bool:
        raw_val = src.get(key, default_val)
        if isinstance(raw_val, bool):
            return raw_val
        if raw_val in (None, ''):
            return default_val
        return str(raw_val).strip().lower() in {'1', 'true', 'yes', 'on'}

    vla_obs_source = str(src.get('vla_obs_source', 'sim_render')).strip().lower()
    if vla_obs_source not in {'sim_render', 'video_crop'}:
        raise ValueError("vla_obs_source must be 'sim_render' or 'video_crop'.")

    return dict(
        hand_side = hand_side,
        device = device,
        seed = bounded_int('seed', 42, 0, 1_000_000),
        retarget_steps = bounded_int('retarget_steps', 200, 10, 1000),
        num_iterations = bounded_int('num_iterations', 32, 1, 500),
        num_envs = bounded_int('num_envs', 16, 1, 64),
        warmup_steps = bounded_int('warmup_steps', 96, 8, 512),
        warmup_wm_updates = bounded_int('warmup_wm_updates', 240, 5, 1000),
        batch_size = bounded_int('batch_size', 256, 16, 1024),
        wm_updates = bounded_int('wm_updates', 18, 1, 200),
        policy_updates = bounded_int('policy_updates', 6, 1, 100),
        render_eval_video = coerce_bool('render_eval_video', True),
        train_vla = coerce_bool('train_vla', False),
        vla_obs_source = vla_obs_source,
        vla_rollouts_per_clip = bounded_int('vla_rollouts_per_clip', 6, 1, 32),
        vla_dagger_rounds = bounded_int('vla_dagger_rounds', 2, 0, 10),
        vla_action_chunk_len = bounded_int('vla_action_chunk_len', 4, 1, 32),
        vla_train_steps = bounded_int('vla_train_steps', 500, 10, 5000),
        vla_image_size = bounded_int('vla_image_size', 64, 32, 224),
        vla_use_language = coerce_bool('vla_use_language', False)
    )

def enqueue_training_job(
    *,
    hand_asset_slug: str,
    video_ids: Sequence[str],
    name: str = '',
    save_dir: str = '',
    params: Mapping[str, Any] | None = None
) -> TrainingJob:
    ensure_builtin_hand_assets()

    asset = HandAsset.objects.filter(slug = hand_asset_slug.strip()).first()
    if not exists(asset):
        raise HandAssetError(f"Unknown hand asset '{hand_asset_slug}'.")

    clean_ids = [str(vid).strip() for vid in video_ids if str(vid).strip()]
    if not clean_ids:
        raise ValueError('Select at least one processed video for SuperMimic training.')

    videos = list(Video.objects.filter(pk__in = clean_ids))
    if not videos:
        raise ValueError('None of the selected video IDs exist.')

    coerced = coerce_training_params(params)

    with transaction.atomic():
        job = TrainingJob.objects.create(
            name = name.strip(),
            hand_asset = asset,
            status = RunStatus.QUEUED,
            queue = ProcessorKind.NEURAL,
            params = coerced,
            save_dir = save_dir.strip()
        )
        job.videos.set(videos)
        job.procrastinate_job_id = defer_training_job(job.id, queue = job.queue)
        job.save(update_fields = ['procrastinate_job_id'])

    return job
