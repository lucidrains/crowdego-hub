from __future__ import annotations

import json
import mimetypes
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from django.http import (
    FileResponse,
    Http404,
    HttpRequest,
    HttpResponse,
    JsonResponse,
    StreamingHttpResponse,
)
from django.http.response import HttpResponseBase
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils._os import safe_join
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from hub.hand_assets import (
    HandAssetError,
    ensure_builtin_hand_assets,
    hand_asset_to_spec,
    inspect_hand_asset,
)
from hub.helpers import exists, parse_bool_flag
from hub.models import (
    ActuatorMode,
    AssetFormat,
    HandAsset,
    ProcessingRun,
    RunStatus,
    TrainingJob,
    Video,
)
from hub.processors import ProcessorError, list_processors
from hub.services import (
    UploadValidationError,
    create_or_update_hand_asset,
    create_video_and_enqueue,
    enqueue_pipeline,
    enqueue_training_job,
)

RANGE_HEADER_RE = re.compile(r'bytes=(\d*)-(\d*)')

VALID_LIBRARY_FILTERS = frozenset({
    'all',
    'has_hands',
    'egocentric',
    'non_egocentric',
    'no_hands'
})

UPLOAD_ERRORS = (
    UploadValidationError,
    ProcessorError,
    ValueError,
    json.JSONDecodeError
)

# serialization & parsing helpers

def serialize_run(run: ProcessingRun) -> dict[str, Any]:
    return dict(
        id = str(run.id),
        video_id = str(run.video_id),
        processor = run.processor,
        kind = run.kind,
        queue = run.queue,
        processor_version = run.processor_version,
        status = run.status,
        depends_on = list(run.depends_on or []),
        params = dict(run.params or {}),
        summary = dict(run.summary or {}),
        artifacts = dict(run.artifacts or {}),
        artifact_urls = run.artifact_urls,
        procrastinate_job_id = run.procrastinate_job_id,
        error = run.error,
        elapsed_seconds = run.elapsed_seconds,
        created_at = run.created_at.isoformat(),
        started_at = run.started_at.isoformat() if exists(run.started_at) else None,
        finished_at = run.finished_at.isoformat() if exists(run.finished_at) else None
    )

def serialize_video(
    video: Video,
    runs: list[ProcessingRun] | None = None
) -> dict[str, Any]:
    run_list = list(video.runs.all()) if not exists(runs) else runs
    return dict(
        id = str(video.id),
        title = video.display_title,
        task_label = video.task_label,
        original_filename = video.original_filename,
        content_type = video.content_type,
        file_size = video.file_size,
        file_url = video.file.url if video.file else None,
        thumbnail_url = video.thumbnail.url if video.thumbnail else None,
        duration_seconds = video.duration_seconds,
        fps = video.fps,
        width = video.width,
        height = video.height,
        frame_count = video.frame_count,
        has_hands = video.has_hands,
        is_egocentric = video.is_egocentric,
        egocentric_score = video.egocentric_score,
        created_at = video.created_at.isoformat(),
        detail_url = reverse('video_detail', kwargs = dict(video_id = video.id)),
        runs = [serialize_run(r) for r in run_list]
    )

def parse_params_json(raw: str) -> dict[str, dict[str, Any]]:
    if not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError('Processor params must be a JSON object.')
    return {
        str(slug): cfg
        for slug, cfg in parsed.items()
        if isinstance(cfg, dict)
    }

def parse_selected_processors(request: HttpRequest) -> list[str]:
    values = request.POST.getlist('processors')
    if len(values) == 1 and ',' in values[0]:
        return [item.strip() for item in values[0].split(',') if item.strip()]
    return [item.strip() for item in values if item.strip()]

def processor_catalog() -> list[dict[str, Any]]:
    return [proc.describe() for proc in list_processors()]

def latest_wilor_artifact(runs: list[ProcessingRun], key: str) -> str | None:
    for run in reversed(runs):
        if run.processor == 'wilor_hands' and run.status == RunStatus.SUCCEEDED:
            url = run.artifact_urls.get(key)
            if url:
                return url
    return None

def latest_policy_run(runs: list[ProcessingRun]) -> ProcessingRun | None:
    for run in reversed(runs):
        if run.processor == 'supermimic_policy' and run.status == RunStatus.SUCCEEDED:
            return run
    return None

def latest_vla_run(runs: list[ProcessingRun]) -> ProcessingRun | None:
    for run in reversed(runs):
        if run.processor == 'vla_policy' and run.status == RunStatus.SUCCEEDED:
            return run
    return None

def serialize_hand_asset(asset: HandAsset) -> dict[str, Any]:
    return dict(
        id = str(asset.id),
        slug = asset.slug,
        name = asset.name,
        description = asset.description,
        asset_format = asset.asset_format,
        source_path = asset.source_path,
        asset_file_url = asset.asset_file.url if asset.asset_file else None,
        mesh_dir = asset.mesh_dir,
        actuator_mode = asset.actuator_mode,
        actuator_gear = asset.actuator_gear,
        joint_damping = asset.joint_damping,
        joint_armature = asset.joint_armature,
        substeps = asset.substeps,
        config = dict(asset.config or {}),
        is_builtin = asset.is_builtin,
        created_at = asset.created_at.isoformat(),
        updated_at = asset.updated_at.isoformat()
    )

def serialize_training_job(job: TrainingJob) -> dict[str, Any]:
    return dict(
        id = str(job.id),
        name = job.display_name,
        hand_asset = job.hand_asset.slug,
        hand_asset_name = job.hand_asset.name,
        video_ids = [str(v.id) for v in job.videos.all()],
        status = job.status,
        queue = job.queue,
        params = dict(job.params or {}),
        save_dir = job.save_dir,
        checkpoint_path = job.checkpoint_path,
        checkpoint_url = job.checkpoint_url,
        vla_checkpoint_url = job.vla_checkpoint_url,
        exported_checkpoint_path = job.exported_checkpoint_path,
        summary = dict(job.summary or {}),
        artifacts = dict(job.artifacts or {}),
        artifact_urls = job.artifact_urls,
        procrastinate_job_id = job.procrastinate_job_id,
        error = job.error,
        elapsed_seconds = job.elapsed_seconds,
        detail_url = reverse('training_job_detail', kwargs = dict(job_id = job.id)),
        created_at = job.created_at.isoformat(),
        started_at = job.started_at.isoformat() if exists(job.started_at) else None,
        finished_at = job.finished_at.isoformat() if exists(job.finished_at) else None
    )

def filter_videos_qs(request: HttpRequest) -> tuple[Any, str]:
    qs = Video.objects.prefetch_related('runs')
    active_filter = request.GET.get('filter', 'all').strip().lower()
    if active_filter not in VALID_LIBRARY_FILTERS:
        active_filter = 'all'

    filter_clauses: dict[str, dict[str, bool]] = dict(
        has_hands = dict(has_hands = True),
        egocentric = dict(has_hands = True, is_egocentric = True),
        non_egocentric = dict(has_hands = True, is_egocentric = False),
        no_hands = dict(has_hands = False)
    )
    if active_filter in filter_clauses:
        qs = qs.filter(**filter_clauses[active_filter])

    has_hands = parse_bool_flag(request.GET.get('has_hands', ''))
    if exists(has_hands):
        qs = qs.filter(has_hands = has_hands)

    is_ego = parse_bool_flag(request.GET.get('is_egocentric', ''))
    if exists(is_ego):
        qs = qs.filter(is_egocentric = is_ego)

    return qs, active_filter

def home_context(request: HttpRequest, *, error: str = '') -> dict[str, Any]:
    ensure_builtin_hand_assets()
    qs, active_filter = filter_videos_qs(request)
    videos = list(qs[:20])
    has_active_runs = any(run.is_active for video in videos for run in video.runs.all())
    return dict(
        videos = videos,
        active_filter = active_filter,
        has_active_runs = has_active_runs,
        processor_catalog = processor_catalog(),
        hand_assets = list(HandAsset.objects.all()),
        upload_error = error
    )

def render_video_runs_partial(request: HttpRequest, video_id: UUID) -> HttpResponse:
    video = get_object_or_404(Video.objects.prefetch_related('runs'), pk = video_id)
    runs = list(video.runs.all())
    policy_run = latest_policy_run(runs)
    vla_run = latest_vla_run(runs)
    return render(
        request,
        'partials/run_list.html',
        dict(
            video = video,
            runs = runs,
            has_active_runs = any(run.is_active for run in runs),
            overlay_url = latest_wilor_artifact(runs, 'overlay_mp4'),
            keypoints_url = latest_wilor_artifact(runs, 'keypoints_npz'),
            policy_run = policy_run,
            vla_run = vla_run,
            oob_swap = request.headers.get('HX-Request') == 'true'
        )
    )

# html views

@require_GET
def home(request: HttpRequest) -> HttpResponse:
    return render(request, 'home.html', home_context(request))

@require_GET
def greeting(request: HttpRequest) -> HttpResponse:
    return render(request, 'partials/greeting.html')

@require_GET
def video_list_partial(request: HttpRequest) -> HttpResponse:
    qs, active_filter = filter_videos_qs(request)
    videos = list(qs[:20])
    return render(
        request,
        'partials/video_list.html',
        dict(
            videos = videos,
            active_filter = active_filter,
            has_active_runs = any(
                run.is_active for video in videos for run in video.runs.all()
            )
        )
    )

@require_POST
def video_upload(request: HttpRequest) -> HttpResponse:
    uploaded = request.FILES.get('file')
    if not isinstance(uploaded, UploadedFile):
        return render(
            request,
            'home.html',
            home_context(request, error = 'Please choose a video file to upload.'),
            status = 400
        )

    try:
        video, _ = create_video_and_enqueue(
            uploaded,
            title = request.POST.get('title', ''),
            task_label = request.POST.get('task_label', ''),
            processor_slugs = parse_selected_processors(request) or None,
            params_by_processor = parse_params_json(
                request.POST.get('params_json', '')
            ),
            preset = request.POST.get('preset', ''),
            hand_asset = request.POST.get('hand_asset', '')
        )
    except UPLOAD_ERRORS as exc:
        return render(
            request, 'home.html', home_context(request, error = str(exc)), status = 400
        )

    return redirect('video_detail', video_id = video.id)

@require_GET
def video_detail(request: HttpRequest, video_id: UUID) -> HttpResponse:
    ensure_builtin_hand_assets()
    video = get_object_or_404(Video.objects.prefetch_related('runs'), pk = video_id)
    runs = list(video.runs.all())
    policy_run = latest_policy_run(runs)
    vla_run = latest_vla_run(runs)
    return render(
        request,
        'video_detail.html',
        dict(
            video = video,
            runs = runs,
            has_active_runs = any(run.is_active for run in runs),
            overlay_url = latest_wilor_artifact(runs, 'overlay_mp4'),
            keypoints_url = latest_wilor_artifact(runs, 'keypoints_npz'),
            policy_run = policy_run,
            vla_run = vla_run,
            hand_assets = list(HandAsset.objects.all()),
            processors = list_processors()
        )
    )

@require_GET
def video_runs_partial(request: HttpRequest, video_id: UUID) -> HttpResponse:
    return render_video_runs_partial(request, video_id)

@require_POST
def enqueue_video_runs(request: HttpRequest, video_id: UUID) -> HttpResponse:
    video = get_object_or_404(Video, pk = video_id)
    selected = parse_selected_processors(request)
    if not selected:
        return redirect('video_detail', video_id = video.id)

    try:
        enqueue_pipeline(
            video,
            selected,
            params_by_processor = parse_params_json(
                request.POST.get('params_json', '')
            ),
            reuse_succeeded = True
        )
    except (ProcessorError, ValueError, json.JSONDecodeError) as exc:
        return HttpResponse(str(exc), status = 400)

    if request.headers.get('HX-Request') == 'true':
        return render_video_runs_partial(request, video_id)
    return redirect('video_detail', video_id = video.id)

# hand assets & supermimic training html views

def _hand_assets_context(
    *,
    error: str = '',
    notice: str = '',
    inspection: dict[str, Any] | None = None
) -> dict[str, Any]:
    ensure_builtin_hand_assets()
    assets = list(HandAsset.objects.all())
    asset_rows = [
        dict(asset = asset, config_json = json.dumps(asset.config or {}, indent = 2))
        for asset in assets
    ]
    return dict(
        assets = assets,
        asset_rows = asset_rows,
        asset_formats = AssetFormat.choices,
        actuator_modes = ActuatorMode.choices,
        error = error,
        notice = notice,
        inspection = inspection
    )

@require_http_methods(['GET', 'POST'])
def hand_assets_page(request: HttpRequest) -> HttpResponse:
    if request.method == 'GET':
        return render(request, 'hand_assets.html', _hand_assets_context())

    try:
        raw_cfg = request.POST.get('config_json', '').strip()
        cfg = json.loads(raw_cfg) if raw_cfg else None
        if exists(cfg) and not isinstance(cfg, dict):
            raise HandAssetError('Config JSON must be a JSON object.')

        uploaded = request.FILES.get('asset_file')
        asset_file = uploaded if isinstance(uploaded, UploadedFile) else None
        validate_flag = (
            request.POST.get('validate_mujoco') in {'1', 'true', 'on', 'yes'}
        )

        asset, inspection = create_or_update_hand_asset(
            slug = request.POST.get('slug', ''),
            name = request.POST.get('name', ''),
            description = request.POST.get('description', ''),
            asset_format = request.POST.get('asset_format', AssetFormat.MJCF),
            source_path = request.POST.get('source_path', ''),
            uploaded_file = asset_file,
            mesh_dir = request.POST.get('mesh_dir', ''),
            actuator_mode = request.POST.get('actuator_mode', ActuatorMode.AUTO),
            actuator_gear = float(request.POST.get('actuator_gear') or 0.32),
            joint_damping = float(request.POST.get('joint_damping') or 0.015),
            joint_armature = float(request.POST.get('joint_armature') or 0.002),
            substeps = int(request.POST.get('substeps') or 8),
            config = cfg,
            clone_from_slug = request.POST.get('clone_from_slug', ''),
            validate_mujoco = validate_flag
        )
    except (HandAssetError, ValueError, json.JSONDecodeError) as exc:
        return render(
            request,
            'hand_assets.html',
            _hand_assets_context(error = str(exc)),
            status = 400
        )

    return render(
        request,
        'hand_assets.html',
        _hand_assets_context(
            notice = f"Saved hand asset '{asset.name}' ({asset.slug}).",
            inspection = inspection
        )
    )

@require_POST
def validate_hand_asset_view(request: HttpRequest, slug: str) -> HttpResponse:
    ensure_builtin_hand_assets()
    asset = get_object_or_404(HandAsset, slug = slug)
    try:
        inspection = inspect_hand_asset(hand_asset_to_spec(asset))
    except Exception as exc:
        return render(
            request,
            'hand_assets.html',
            _hand_assets_context(error = f"Validation failed for '{slug}': {exc}"),
            status = 400
        )

    notice = (
        f"MuJoCo compiled '{asset.slug}': {inspection['nq']} DOF, "
        f"{inspection['nu']} actuators, {inspection['nbody']} bodies."
        if inspection['valid']
        else ''
    )
    err = '; '.join(inspection['errors']) if not inspection['valid'] else ''
    return render(
        request,
        'hand_assets.html',
        _hand_assets_context(error = err, notice = notice, inspection = inspection),
        status = 200 if inspection['valid'] else 400
    )

def _training_hub_context(*, error: str = '') -> dict[str, Any]:
    ensure_builtin_hand_assets()
    videos = list(Video.objects.prefetch_related('runs')[:50])
    ready_video_ids = {
        v.id
        for v in videos
        if any(
            r.processor == 'wilor_hands' and r.status == RunStatus.SUCCEEDED
            for r in v.runs.all()
        )
    }
    jobs = list(
        TrainingJob.objects.select_related('hand_asset').prefetch_related('videos')[:25]
    )
    return dict(
        hand_assets = list(HandAsset.objects.all()),
        videos = videos,
        ready_video_ids = ready_video_ids,
        jobs = jobs,
        default_policies_dir = str(
            getattr(
                settings,
                'CROWDEGO_POLICIES_DIR',
                Path(settings.MEDIA_ROOT) / 'policies'
            )
        ),
        error = error
    )

@require_http_methods(['GET', 'POST'])
def training_hub(request: HttpRequest) -> HttpResponse:
    if request.method == 'GET':
        return render(request, 'training_hub.html', _training_hub_context())

    try:
        video_ids = request.POST.getlist('video_ids')
        params = dict(
            hand_side = request.POST.get('hand_side', 'auto'),
            device = request.POST.get('device', 'auto'),
            retarget_steps = request.POST.get('retarget_steps', 200),
            num_iterations = request.POST.get('num_iterations', 24),
            warmup_steps = request.POST.get('warmup_steps', 48),
            warmup_wm_updates = request.POST.get('warmup_wm_updates', 100),
            render_eval_video = request.POST.get('render_eval_video', 'true'),
            train_vla = request.POST.get('train_vla', 'false'),
            vla_obs_source = request.POST.get('vla_obs_source', 'sim_render'),
            vla_rollouts_per_clip = request.POST.get('vla_rollouts_per_clip', 6),
            vla_dagger_rounds = request.POST.get('vla_dagger_rounds', 2),
            vla_action_chunk_len = request.POST.get('vla_action_chunk_len', 4),
            vla_train_steps = request.POST.get('vla_train_steps', 500),
            vla_use_language = request.POST.get('vla_use_language', 'false')
        )
        job = enqueue_training_job(
            hand_asset_slug = request.POST.get('hand_asset', 'ruka_v2'),
            video_ids = video_ids,
            name = request.POST.get('name', ''),
            save_dir = request.POST.get('save_dir', ''),
            params = params
        )
    except (HandAssetError, ValueError) as exc:
        return render(
            request,
            'training_hub.html',
            _training_hub_context(error = str(exc)),
            status = 400
        )

    return redirect('training_job_detail', job_id = job.id)

@require_GET
def training_job_detail(request: HttpRequest, job_id: UUID) -> HttpResponse:
    job = get_object_or_404(
        TrainingJob.objects.select_related('hand_asset').prefetch_related('videos'),
        pk = job_id
    )
    return render(
        request,
        'training_detail.html',
        dict(job = job, videos = list(job.videos.all()))
    )

@require_GET
def training_job_partial(request: HttpRequest, job_id: UUID) -> HttpResponse:
    job = get_object_or_404(
        TrainingJob.objects.select_related('hand_asset').prefetch_related('videos'),
        pk = job_id
    )
    return render(request, 'partials/training_job_panel.html', dict(job = job))

# json api

@require_GET
def api_processors(request: HttpRequest) -> JsonResponse:
    return JsonResponse(dict(processors = processor_catalog()))

@csrf_exempt
@require_http_methods(['GET', 'POST'])
def api_videos(request: HttpRequest) -> JsonResponse:
    if request.method == 'GET':
        qs, _ = filter_videos_qs(request)
        return JsonResponse(
            dict(videos = [serialize_video(video) for video in qs[:50]])
        )

    uploaded = request.FILES.get('file')
    if not isinstance(uploaded, UploadedFile):
        return JsonResponse(
            dict(error = "Missing multipart 'file' field."), status = 400
        )

    try:
        params_raw = request.POST.get('params_json') or request.POST.get('params', '')
        video, runs = create_video_and_enqueue(
            uploaded,
            title = request.POST.get('title', ''),
            task_label = request.POST.get('task_label', ''),
            processor_slugs = parse_selected_processors(request) or None,
            params_by_processor = parse_params_json(params_raw),
            preset = request.POST.get('preset', ''),
            hand_asset = request.POST.get('hand_asset', '')
        )
    except UPLOAD_ERRORS as exc:
        return JsonResponse(dict(error = str(exc)), status = 400)

    return JsonResponse(serialize_video(video, runs = runs), status = 201)

@require_GET
def api_video_detail(request: HttpRequest, video_id: UUID) -> JsonResponse:
    video = get_object_or_404(Video.objects.prefetch_related('runs'), pk = video_id)
    return JsonResponse(serialize_video(video))

@csrf_exempt
@require_POST
def api_enqueue_runs(request: HttpRequest, video_id: UUID) -> JsonResponse:
    video = get_object_or_404(Video, pk = video_id)
    try:
        if request.content_type and 'application/json' in request.content_type:
            payload = json.loads(request.body.decode('utf-8') or '{}')
            selected = list(payload.get('processors') or [])
            params_by_processor = payload.get('params') or {}
            reuse_succeeded = bool(payload.get('reuse_succeeded', True))
        else:
            selected = parse_selected_processors(request)
            params_by_processor = parse_params_json(
                request.POST.get('params_json', '')
            )
            reuse_succeeded = True

        runs = enqueue_pipeline(
            video,
            selected,
            params_by_processor = params_by_processor,
            reuse_succeeded = reuse_succeeded
        )
    except (ProcessorError, ValueError, json.JSONDecodeError) as exc:
        return JsonResponse(dict(error = str(exc)), status = 400)

    return JsonResponse(dict(runs = [serialize_run(r) for r in runs]), status = 202)

@csrf_exempt
@require_http_methods(['GET', 'POST'])
def api_hand_assets(request: HttpRequest) -> JsonResponse:
    ensure_builtin_hand_assets()
    if request.method == 'GET':
        return JsonResponse(
            dict(
                hand_assets = [
                    serialize_hand_asset(asset) for asset in HandAsset.objects.all()
                ]
            )
        )

    try:
        if request.content_type and 'application/json' in request.content_type:
            payload = json.loads(request.body.decode('utf-8') or '{}')
            uploaded = None
            cfg = payload.get('config')
        else:
            payload = request.POST
            raw_file = request.FILES.get('asset_file')
            uploaded = raw_file if isinstance(raw_file, UploadedFile) else None
            raw_cfg = str(
                payload.get('config_json') or payload.get('config') or ''
            ).strip()
            cfg = json.loads(raw_cfg) if raw_cfg else None

        asset, inspection = create_or_update_hand_asset(
            slug = str(payload.get('slug', '')),
            name = str(payload.get('name', '')),
            description = str(payload.get('description', '')),
            asset_format = str(payload.get('asset_format', AssetFormat.MJCF)),
            source_path = str(payload.get('source_path', '')),
            uploaded_file = uploaded,
            mesh_dir = str(payload.get('mesh_dir', '')),
            actuator_mode = str(payload.get('actuator_mode', ActuatorMode.AUTO)),
            actuator_gear = float(payload.get('actuator_gear', 0.32)),
            joint_damping = float(payload.get('joint_damping', 0.015)),
            joint_armature = float(payload.get('joint_armature', 0.002)),
            substeps = int(payload.get('substeps', 8)),
            config = cfg,
            clone_from_slug = str(payload.get('clone_from_slug', '')),
            validate_mujoco = bool(payload.get('validate_mujoco', False))
        )
    except (HandAssetError, ValueError, json.JSONDecodeError) as exc:
        return JsonResponse(dict(error = str(exc)), status = 400)

    body = serialize_hand_asset(asset)
    if exists(inspection):
        body['inspection'] = inspection
    return JsonResponse(body, status = 201)

@require_GET
def api_hand_asset_detail(request: HttpRequest, slug: str) -> JsonResponse:
    ensure_builtin_hand_assets()
    asset = get_object_or_404(HandAsset, slug = slug)
    return JsonResponse(serialize_hand_asset(asset))

@csrf_exempt
@require_POST
def api_hand_asset_validate(request: HttpRequest, slug: str) -> JsonResponse:
    ensure_builtin_hand_assets()
    asset = get_object_or_404(HandAsset, slug = slug)
    try:
        inspection = inspect_hand_asset(hand_asset_to_spec(asset))
    except Exception as exc:
        return JsonResponse(dict(valid = False, error = str(exc)), status = 400)
    return JsonResponse(inspection, status = 200 if inspection['valid'] else 400)

@csrf_exempt
@require_http_methods(['GET', 'POST'])
def api_trainings(request: HttpRequest) -> JsonResponse:
    if request.method == 'GET':
        jobs = (
            TrainingJob.objects.select_related('hand_asset')
            .prefetch_related('videos')[:50]
        )
        return JsonResponse(
            dict(trainings = [serialize_training_job(job) for job in jobs])
        )

    try:
        if request.content_type and 'application/json' in request.content_type:
            payload = json.loads(request.body.decode('utf-8') or '{}')
            video_ids = list(payload.get('video_ids') or [])
            hand_asset_slug = str(payload.get('hand_asset', 'ruka_v2'))
            name = str(payload.get('name', ''))
            save_dir = str(payload.get('save_dir', ''))
            params = payload.get('params') or {}
        else:
            video_ids = request.POST.getlist('video_ids')
            hand_asset_slug = request.POST.get('hand_asset', 'ruka_v2')
            name = request.POST.get('name', '')
            save_dir = request.POST.get('save_dir', '')
            raw_params = request.POST.get('params_json', '').strip()
            params = json.loads(raw_params) if raw_params else {}

        job = enqueue_training_job(
            hand_asset_slug = hand_asset_slug,
            video_ids = video_ids,
            name = name,
            save_dir = save_dir,
            params = params
        )
    except (HandAssetError, ValueError, json.JSONDecodeError) as exc:
        return JsonResponse(dict(error = str(exc)), status = 400)

    return JsonResponse(serialize_training_job(job), status = 202)

@require_GET
def api_training_detail(request: HttpRequest, job_id: UUID) -> JsonResponse:
    job = get_object_or_404(
        TrainingJob.objects.select_related('hand_asset').prefetch_related('videos'),
        pk = job_id
    )
    return JsonResponse(serialize_training_job(job))

# local dev range media server

def iter_file_range(
    file_path: Path,
    offset: int,
    remaining: int,
    chunk: int = 65536
) -> Iterator[bytes]:
    with file_path.open('rb') as fh:
        fh.seek(offset)
        left = remaining
        while left > 0:
            data = fh.read(min(chunk, left))
            if not data:
                break
            left -= len(data)
            yield data

@require_GET
def serve_media(request: HttpRequest, path: str) -> HttpResponseBase:
    if not settings.DEBUG and not getattr(settings, 'CROWDEGO_SERVE_MEDIA', False):
        raise Http404('Media serving is disabled.')

    media_root = Path(settings.MEDIA_ROOT).resolve()
    try:
        full_path = Path(safe_join(str(media_root), path))
    except ValueError as exc:
        raise Http404('Invalid media path.') from exc

    if not full_path.is_file():
        raise Http404('Media file not found.')

    content_type, _ = mimetypes.guess_type(str(full_path))
    resolved_type = content_type or 'application/octet-stream'
    file_size = full_path.stat().st_size
    range_header = request.headers.get('Range', '').strip()

    if range_header:
        match = RANGE_HEADER_RE.match(range_header)
        if exists(match):
            start_str, end_str = match.groups()
            start = int(start_str) if start_str else 0
            end = min(int(end_str) if end_str else file_size - 1, file_size - 1)
            if start <= end < file_size:
                length = end - start + 1
                response = StreamingHttpResponse(
                    iter_file_range(full_path, start, length),
                    status = 206,
                    content_type = resolved_type
                )
                response['Content-Length'] = str(length)
                response['Content-Range'] = f'bytes {start}-{end}/{file_size}'
                response['Accept-Ranges'] = 'bytes'
                return response

    response_full = FileResponse(
        full_path.open('rb'), content_type = resolved_type
    )
    response_full['Content-Length'] = str(file_size)
    response_full['Accept-Ranges'] = 'bytes'
    return response_full
