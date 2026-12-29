from __future__ import annotations

import uuid
from pathlib import Path

from django.core.files.storage import default_storage
from django.db import models

from hub.helpers import exists

# enums

class ProcessorKind(models.TextChoices):
    SYMBOLIC = 'symbolic', 'Symbolic'
    NEURAL = 'neural', 'Neural'

class RunStatus(models.TextChoices):
    WAITING = 'waiting', 'Waiting on upstream'
    QUEUED = 'queued', 'Queued'
    RUNNING = 'running', 'Running'
    SUCCEEDED = 'succeeded', 'Succeeded'
    FAILED = 'failed', 'Failed'
    SKIPPED = 'skipped', 'Skipped'

class AssetFormat(models.TextChoices):
    URDF = 'urdf', 'URDF'
    MJCF = 'mjcf', 'MJCF (MuJoCo XML)'

class ActuatorMode(models.TextChoices):
    AUTO = 'auto', 'Auto (native if present, else torque)'
    TORQUE = 'torque', 'Torque motors ([-1, 1])'
    NATIVE = 'native', 'Native XML actuators'

ACTIVE_RUN_STATUSES = frozenset({
    RunStatus.WAITING,
    RunStatus.QUEUED,
    RunStatus.RUNNING
})

TERMINAL_RUN_STATUSES = frozenset({
    RunStatus.SUCCEEDED,
    RunStatus.FAILED,
    RunStatus.SKIPPED
})

# models

class Video(models.Model):
    id = models.UUIDField(primary_key = True, default = uuid.uuid4, editable = False)
    title = models.CharField(max_length = 200, blank = True)
    task_label = models.CharField(max_length = 200, blank = True)
    file = models.FileField(upload_to = 'videos/%Y/%m/%d/')
    original_filename = models.CharField(max_length = 255)
    content_type = models.CharField(max_length = 120, blank = True)
    file_size = models.BigIntegerField(default = 0)
    duration_seconds = models.FloatField(null = True, blank = True)
    fps = models.FloatField(null = True, blank = True)
    width = models.PositiveIntegerField(null = True, blank = True)
    height = models.PositiveIntegerField(null = True, blank = True)
    frame_count = models.PositiveIntegerField(null = True, blank = True)
    has_hands = models.BooleanField(null = True, blank = True, db_index = True)
    is_egocentric = models.BooleanField(null = True, blank = True, db_index = True)
    egocentric_score = models.FloatField(null = True, blank = True)
    thumbnail = models.FileField(upload_to = 'thumbnails/%Y/%m/%d/', blank = True)
    created_at = models.DateTimeField(auto_now_add = True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self) -> str:
        return self.display_title

    @property
    def display_title(self) -> str:
        if self.title:
            return self.title
        if self.original_filename:
            return Path(self.original_filename).stem
        return str(self.id)[:8]

    @property
    def resolution_label(self) -> str:
        if self.width and self.height:
            return f'{self.width}x{self.height}'
        return ''

    @property
    def pipeline_stages(self) -> list[dict[str, str]]:
        latest: dict[str, ProcessingRun] = {}
        for run in self.runs.all():
            latest[run.processor] = run

        def status_of(*slugs: str) -> str:
            for slug in slugs:
                run = latest.get(slug)
                if run is not None:
                    return str(run.status)
            return 'idle'

        # Stage 1: Hand & Ego screen
        ego_run = latest.get('egocentric_classify')
        hand_run = latest.get('hand_detect')
        screen_status = status_of('egocentric_classify', 'hand_detect')
        if self.is_egocentric is True:
            score = (
                f' {self.egocentric_score:.2f}'
                if self.egocentric_score is not None
                else ''
            )
            screen_metric = f'egocentric{score}'
        elif self.has_hands is False:
            screen_metric = 'no hands'
        elif self.is_egocentric is False and self.has_hands is True:
            screen_metric = 'non-egocentric'
        elif ego_run is not None:
            screen_metric = str(ego_run.summary.get('viewpoint') or ego_run.status)
        elif hand_run is not None:
            screen_metric = str(hand_run.status)
        else:
            screen_metric = 'not queued'

        # Stage 2: WiLoR 3D
        wilor_run = latest.get('wilor_hands')
        wilor_status = str(wilor_run.status) if wilor_run else 'idle'
        wilor_metric = 'pending'
        if wilor_run is not None:
            det = wilor_run.summary.get('detected_frames')
            proc = wilor_run.summary.get('processed_frames')
            if det is not None and proc is not None:
                wilor_metric = f'{det}/{proc} frames'
            elif wilor_run.summary.get('hands_detected'):
                wilor_metric = str(wilor_run.summary['hands_detected'])
            else:
                wilor_metric = str(wilor_run.status)

        # Stage 3: SuperMimic RL
        rl_run = latest.get('supermimic_policy')
        rl_status = str(rl_run.status) if rl_run else 'idle'
        rl_metric = 'optional'
        if rl_run is not None:
            tr = rl_run.summary.get('track_return')
            err = rl_run.summary.get('tip_error_mm')
            if tr is not None and err is not None:
                rl_metric = f'{tr} · {err} mm'
            elif tr is not None:
                rl_metric = f'track {tr}'
            else:
                rl_metric = str(rl_run.status)

        # Stage 4: PiZero VLA
        vla_run = latest.get('vla_policy')
        vla_status = str(vla_run.status) if vla_run else 'idle'
        vla_metric = 'optional'
        if vla_run is not None:
            tr = vla_run.summary.get('vla_track_return')
            err = vla_run.summary.get('vla_tip_error_mm')
            loss = vla_run.summary.get('flow_loss')
            if tr is not None:
                tr_str = str(tr)
                if err is not None and len(tr_str) <= 12:
                    vla_metric = f'{tr_str} · {err}'
                else:
                    vla_metric = tr_str
            elif loss is not None:
                vla_metric = f'loss {loss}'
            else:
                vla_metric = str(vla_run.status)

        return [
            dict(
                num = '01',
                label = 'Screen',
                short = 'Screen',
                status = screen_status,
                metric = screen_metric
            ),
            dict(
                num = '02',
                label = 'WiLoR 3D',
                short = 'WiLoR',
                status = wilor_status,
                metric = wilor_metric
            ),
            dict(
                num = '03',
                label = 'SuperMimic RL',
                short = 'RL',
                status = rl_status,
                metric = rl_metric
            ),
            dict(
                num = '04',
                label = 'PiZero VLA',
                short = 'VLA',
                status = vla_status,
                metric = vla_metric
            )
        ]

class ProcessingRun(models.Model):
    id = models.UUIDField(primary_key = True, default = uuid.uuid4, editable = False)
    video = models.ForeignKey(Video, on_delete = models.CASCADE, related_name = 'runs')
    processor = models.CharField(max_length = 80, db_index = True)
    kind = models.CharField(max_length = 16, choices = ProcessorKind.choices)
    queue = models.CharField(max_length = 64, default = ProcessorKind.SYMBOLIC)
    processor_version = models.CharField(max_length = 40, blank = True)
    status = models.CharField(
        max_length = 16,
        choices = RunStatus.choices,
        default = RunStatus.QUEUED,
        db_index = True
    )
    depends_on = models.JSONField(default = list, blank = True)
    params = models.JSONField(default = dict, blank = True)
    summary = models.JSONField(default = dict, blank = True)
    artifacts = models.JSONField(default = dict, blank = True)
    procrastinate_job_id = models.BigIntegerField(
        null = True,
        blank = True,
        db_index = True
    )
    error = models.TextField(blank = True)
    created_at = models.DateTimeField(auto_now_add = True)
    started_at = models.DateTimeField(null = True, blank = True)
    finished_at = models.DateTimeField(null = True, blank = True)

    class Meta:
        ordering = ['created_at']

    def __str__(self) -> str:
        return f'{self.processor} ({self.status}) on {self.video_id}'

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_RUN_STATUSES

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_RUN_STATUSES

    @property
    def elapsed_seconds(self) -> float | None:
        if not (exists(self.started_at) and exists(self.finished_at)):
            return None
        return round((self.finished_at - self.started_at).total_seconds(), 2)

    @property
    def display_summary(self) -> list[tuple[str, object]]:
        if not isinstance(self.summary, dict):
            return []
        return [(str(k).replace('_', ' '), v) for k, v in self.summary.items()]

    @property
    def artifact_urls(self) -> dict[str, str]:
        if not isinstance(self.artifacts, dict):
            return {}
        return {
            name: default_storage.url(str(rel_path))
            for name, rel_path in self.artifacts.items()
            if rel_path
        }

class HandAsset(models.Model):
    id = models.UUIDField(primary_key = True, default = uuid.uuid4, editable = False)
    slug = models.SlugField(max_length = 80, unique = True)
    name = models.CharField(max_length = 160)
    description = models.TextField(blank = True)
    asset_format = models.CharField(
        max_length = 16,
        choices = AssetFormat.choices,
        default = AssetFormat.MJCF
    )
    source_path = models.CharField(max_length = 500, blank = True)
    asset_file = models.FileField(upload_to = 'hand_assets/%Y/%m/%d/', blank = True)
    mesh_dir = models.CharField(max_length = 500, blank = True)
    actuator_mode = models.CharField(
        max_length = 16,
        choices = ActuatorMode.choices,
        default = ActuatorMode.AUTO
    )
    actuator_gear = models.FloatField(default = 0.32)
    joint_damping = models.FloatField(default = 0.015)
    joint_armature = models.FloatField(default = 0.002)
    substeps = models.PositiveIntegerField(default = 8)
    config = models.JSONField(default = dict, blank = True)
    is_builtin = models.BooleanField(default = False)
    created_at = models.DateTimeField(auto_now_add = True)
    updated_at = models.DateTimeField(auto_now = True)

    class Meta:
        ordering = ['-is_builtin', 'name']

    def __str__(self) -> str:
        return f'{self.name} ({self.slug})'

class TrainingJob(models.Model):
    id = models.UUIDField(primary_key = True, default = uuid.uuid4, editable = False)
    name = models.CharField(max_length = 200, blank = True)
    hand_asset = models.ForeignKey(
        HandAsset,
        on_delete = models.PROTECT,
        related_name = 'training_jobs'
    )
    videos = models.ManyToManyField(Video, related_name = 'training_jobs')
    status = models.CharField(
        max_length = 16,
        choices = RunStatus.choices,
        default = RunStatus.QUEUED,
        db_index = True
    )
    queue = models.CharField(max_length = 64, default = ProcessorKind.NEURAL)
    params = models.JSONField(default = dict, blank = True)
    save_dir = models.CharField(max_length = 500, blank = True)
    checkpoint_path = models.CharField(max_length = 500, blank = True)
    exported_checkpoint_path = models.CharField(max_length = 500, blank = True)
    summary = models.JSONField(default = dict, blank = True)
    artifacts = models.JSONField(default = dict, blank = True)
    procrastinate_job_id = models.BigIntegerField(
        null = True,
        blank = True,
        db_index = True
    )
    error = models.TextField(blank = True)
    created_at = models.DateTimeField(auto_now_add = True)
    started_at = models.DateTimeField(null = True, blank = True)
    finished_at = models.DateTimeField(null = True, blank = True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self) -> str:
        return f'{self.display_name} ({self.status})'

    @property
    def display_name(self) -> str:
        if self.name:
            return self.name
        return f'{self.hand_asset.slug} policy {str(self.id)[:8]}'

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_RUN_STATUSES

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_RUN_STATUSES

    @property
    def elapsed_seconds(self) -> float | None:
        if not (exists(self.started_at) and exists(self.finished_at)):
            return None
        return round((self.finished_at - self.started_at).total_seconds(), 2)

    @property
    def display_summary(self) -> list[tuple[str, object]]:
        if not isinstance(self.summary, dict):
            return []
        return [(str(k).replace('_', ' '), v) for k, v in self.summary.items()]

    @property
    def artifact_urls(self) -> dict[str, str]:
        if not isinstance(self.artifacts, dict):
            return {}
        return {
            name: default_storage.url(str(rel_path))
            for name, rel_path in self.artifacts.items()
            if rel_path
        }

    @property
    def checkpoint_url(self) -> str | None:
        if self.checkpoint_path:
            return default_storage.url(self.checkpoint_path)
        return self.artifact_urls.get('policy_pt')

    @property
    def vla_checkpoint_url(self) -> str | None:
        return self.artifact_urls.get('vla_policy_pt')
