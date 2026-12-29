from __future__ import annotations

import json
import tempfile
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import imageio
import numpy as np
import torch
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from procrastinate import testing as procrastinate_testing
from procrastinate.contrib.django import app as procrastinate_app

from hub import trajectory
from hub.helpers import exists
from hub.models import (
    HandAsset,
    ProcessingRun,
    ProcessorKind,
    RunStatus,
    TrainingJob,
    Video,
)
from hub.processors import (
    CyclicPipelineError,
    ProcessingContext,
    ProcessorOutput,
    ProcessorRegistry,
    UnknownProcessorError,
    VideoProcessor,
    list_processors,
    register_processor,
    registry,
)
from hub.processors.egocentric_classify import score_egocentric_signals
from hub.processors.wilor_vit import WiLoR, map_wilor_state_dict
from hub.tasks import execute_processing_run, execute_training_job
from hub.vla_trainer import load_vla_checkpoint

# fixtures

def make_sample_mp4(num_frames: int = 12, size: int = 64, fps: int = 12) -> bytes:
    with tempfile.NamedTemporaryFile(suffix = '.mp4') as tmp:
        writer = imageio.get_writer(
            tmp.name,
            fps = fps,
            codec = 'libx264',
            pixelformat = 'yuv420p',
            macro_block_size = 1
        )
        try:
            for i in range(num_frames):
                frame = np.zeros((size, size, 3), dtype = np.uint8)
                frame[:, :, 0] = (i * 20) % 255
                frame[12:52, 12:52, 1] = 180
                x = (i * 3) % (size - 24)
                frame[20:44, x : x + 24, 2] = 240
                writer.append_data(frame)
        finally:
            writer.close()
        return Path(tmp.name).read_bytes()

def fake_hand_detect_report(
    *,
    egocentric: bool = True,
    has_hands: bool = True
) -> dict[str, Any]:
    if not has_hands:
        return dict(
            device = 'cpu',
            frame_size = [64, 64],
            sampled_frames = 6,
            detected_frames = 0,
            hand_frame_ratio = 0.0,
            left_detections = 0,
            right_detections = 0,
            max_confidence = 0.0,
            mean_confidence = 0.0,
            mean_box_area_ratio = 0.0,
            elapsed_seconds = 0.01,
            frames = [dict(frame_index = i * 2, hands = []) for i in range(6)]
        )

    def sample_hands() -> list[dict[str, Any]]:
        if egocentric:
            return [
                dict(
                    side = 'left',
                    conf = 0.88,
                    bbox_norm = [0.10, 0.55, 0.40, 0.95],
                    center_norm = [0.25, 0.75],
                    area_ratio = 0.12
                ),
                dict(
                    side = 'right',
                    conf = 0.91,
                    bbox_norm = [0.60, 0.50, 0.90, 0.92],
                    center_norm = [0.75, 0.71],
                    area_ratio = 0.126
                )
            ]
        return [
            dict(
                side = 'right',
                conf = 0.85,
                bbox_norm = [0.30, 0.25, 0.40, 0.35],
                center_norm = [0.35, 0.30],
                area_ratio = 0.01
            ),
            dict(
                side = 'left',
                conf = 0.82,
                bbox_norm = [0.60, 0.25, 0.70, 0.35],
                center_norm = [0.65, 0.30],
                area_ratio = 0.01
            )
        ]

    return dict(
        device = 'cpu',
        frame_size = [64, 64],
        sampled_frames = 6,
        detected_frames = 6,
        hand_frame_ratio = 1.0,
        left_detections = 6,
        right_detections = 6,
        max_confidence = 0.91,
        mean_confidence = 0.88,
        mean_box_area_ratio = 0.12 if egocentric else 0.01,
        elapsed_seconds = 0.01,
        frames = [dict(frame_index = i * 2, hands = sample_hands()) for i in range(6)]
    )

class FakeWiLoRExtractor:
    def extract_video(
        self,
        video_path: Path,
        *,
        hand_side: str = 'both',
        hand_conf: float = 0.3,
        max_frames: int = 180,
        frame_stride: int = 2,
        smooth_sigma: float = 0.8,
        overlay_path: Path | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        t_steps = 12
        kp3d_cam = np.zeros((t_steps, 21, 3), dtype = np.float32)
        kp3d_can = np.zeros((t_steps, 21, 3), dtype = np.float32)
        kp2d = np.zeros((t_steps, 21, 2), dtype = np.float32)
        cam_t = np.zeros((t_steps, 3), dtype = np.float32)

        for t in range(t_steps):
            cam_t[t] = [0.02 * t, 0.0, 0.5]
            kp3d_can[t, 4] = [0.0, 0.0, 0.0]
            kp3d_can[t, 8] = [0.015 if t in (4, 5, 6) else 0.06, 0.0, 0.0]
            kp3d_can[t, 12] = [0.0, 0.01 * t, 0.0]
            kp2d[t, :, 0] = 10.0 + 3.0 * t
            kp2d[t, :, 1] = 32.0

        arrays: dict[str, np.ndarray] = dict(
            keypoints_3d_canonical = kp3d_can,
            keypoints_3d_cam = kp3d_cam,
            keypoints_2d = kp2d,
            bboxes = np.tile(np.array([8, 8, 56, 56], np.float32), (t_steps, 1)),
            global_orient = np.broadcast_to(
                np.eye(3, dtype = np.float32), (t_steps, 3, 3)
            ).copy(),
            hand_pose = np.broadcast_to(
                np.eye(3, dtype = np.float32), (t_steps, 15, 3, 3)
            ).copy(),
            betas = np.zeros((t_steps, 10), dtype = np.float32),
            cam_t = cam_t,
            mano_rest_joints = np.zeros((21, 3), dtype = np.float32),
            is_right = np.ones(t_steps, dtype = np.float32),
            conf = np.full(t_steps, 0.92, dtype = np.float32),
            detected = np.ones(t_steps, dtype = bool),
            fps = np.array(12.0 / max(frame_stride, 1), dtype = np.float32),
            frame_size = np.array((64, 64), dtype = np.int32)
        )

        if exists(overlay_path):
            overlay_path.write_bytes(
                make_sample_mp4(num_frames = 4, size = 64, fps = 6)
            )

        summary = dict(
            device = 'cpu',
            hands_detected = 'right',
            processed_frames = t_steps,
            detected_frames = t_steps,
            detection_rate = 1.0,
            mean_confidence = 0.92,
            effective_fps = round(12.0 / max(frame_stride, 1), 2),
            frame_size = '64x64',
            elapsed_seconds = 0.01
        )
        return arrays, summary

# unit tests

class TrajectoryExtensionTests(SimpleTestCase):
    def test_path_length_and_kinematics(self) -> None:
        self.assertEqual(trajectory.path_length([]), 0.0)
        self.assertEqual(trajectory.path_length([[1.0, 2.0, 3.0]]), 0.0)

        corner = [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]]
        self.assertAlmostEqual(trajectory.path_length(corner), 7.0)
        self.assertAlmostEqual(trajectory.mean_speed(corner, 0.5), 7.0)
        self.assertAlmostEqual(trajectory.peak_speed(corner, 0.5), 8.0)

        linear = [[float(t), 0.0, 0.0] for t in range(6)]
        self.assertAlmostEqual(trajectory.mean_jerk(linear, 0.1), 0.0)

        dt = 0.5
        cubic = [[(t * dt) ** 3, 0.0, 0.0] for t in range(6)]
        self.assertAlmostEqual(trajectory.mean_jerk(cubic, dt), 6.0, places = 5)

class NimCheckCommandTests(SimpleTestCase):
    def test_nim_check(self) -> None:
        out = StringIO()
        call_command('nim_check', stdout = out)
        self.assertIn('path_length(4 points) = 3.0', out.getvalue())

class ProcessorRegistryTests(SimpleTestCase):
    def test_builtin_processors_and_two_stage_dag_resolution(self) -> None:
        slugs = [proc.slug for proc in list_processors()]
        for expected in (
            'video_metadata',
            'hand_detect',
            'egocentric_classify',
            'wilor_hands',
            'hand_kinematics',
            'supermimic_policy',
            'vla_policy'
        ):
            self.assertIn(expected, slugs)

        resolved = registry.resolve_execution_order(['hand_kinematics'])
        self.assertEqual(
            [p.slug for p in resolved],
            ['hand_detect', 'egocentric_classify', 'wilor_hands', 'hand_kinematics']
        )

        vla_resolved = registry.resolve_execution_order(['vla_policy'])
        self.assertEqual(
            [p.slug for p in vla_resolved],
            [
                'hand_detect',
                'egocentric_classify',
                'wilor_hands',
                'supermimic_policy',
                'vla_policy'
            ]
        )

    def test_egocentric_signal_scoring_separates_pov(self) -> None:
        ego = score_egocentric_signals(
            fake_hand_detect_report(egocentric = True)['frames']
        )
        self.assertGreaterEqual(ego['egocentric_score'], 0.85)
        self.assertEqual(ego['lr_polarity_score'], 1.0)

        exo = score_egocentric_signals(
            fake_hand_detect_report(egocentric = False)['frames']
        )
        self.assertLess(exo['egocentric_score'], 0.3)
        self.assertEqual(exo['lr_polarity_score'], 0.0)

    def test_unknown_and_cyclic_dependencies(self) -> None:
        local = ProcessorRegistry()

        class ProcA(VideoProcessor):
            slug = 'a'
            display_name = 'A'
            description = 'A'
            kind = ProcessorKind.SYMBOLIC
            requires = ('b',)

            def run(self, ctx: ProcessingContext) -> ProcessorOutput:
                return ProcessorOutput(summary = {})

        class ProcB(VideoProcessor):
            slug = 'b'
            display_name = 'B'
            description = 'B'
            kind = ProcessorKind.NEURAL
            requires = ('a',)

            def run(self, ctx: ProcessingContext) -> ProcessorOutput:
                return ProcessorOutput(summary = {})

        local.register(ProcA())
        local.register(ProcB())

        with self.assertRaises(CyclicPipelineError):
            local.resolve_execution_order(['a'])
        with self.assertRaises(UnknownProcessorError):
            local.resolve_execution_order(['missing'])

    def test_wilor_vit_tiny_forward_and_key_remapping(self) -> None:
        model = WiLoR(dim = 64, depth = 2, heads = 4, mlp_dim = 128).eval()
        rgb = torch.randint(0, 255, (2, 256, 256, 3), dtype = torch.uint8)

        with torch.no_grad():
            out = model(rgb)

        self.assertEqual(tuple(out['pred_keypoints_3d'].shape), (2, 21, 3))
        self.assertEqual(tuple(out['pred_keypoints_3d_canonical'].shape), (2, 21, 3))
        self.assertEqual(tuple(out['pred_vertices'].shape), (2, 778, 3))
        self.assertEqual(tuple(out['global_orient'].shape), (2, 3, 3))
        self.assertEqual(tuple(out['hand_pose'].shape), (2, 15, 3, 3))

        remapped = map_wilor_state_dict({
            'backbone.blocks.0.attn.qkv.weight': torch.zeros(1),
            'backbone.pos_embed': torch.zeros(1),
            'refine_net.dec_pose.weight': torch.zeros(1),
            'discriminator.fc.weight': torch.zeros(1)
        })
        self.assertIn('backbone.transformer.layers.0.0.to_qkv.weight', remapped)
        self.assertIn('backbone.pos_embedding', remapped)
        self.assertIn('refine_net.to_pose_delta.weight', remapped)
        self.assertNotIn('discriminator.fc.weight', remapped)

# integration tests

class VideoProcessingFlowTests(TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.media_dir = Path(self._tmp.name)
        self._media_override = override_settings(MEDIA_ROOT = self.media_dir)
        self._media_override.enable()

        self.connector = procrastinate_testing.InMemoryConnector()
        self._connector_ctx = procrastinate_app.replace_connector(self.connector)
        self._connector_ctx.__enter__()
        self.mp4_bytes = make_sample_mp4()

    def tearDown(self) -> None:
        self._connector_ctx.__exit__(None, None, None)
        self._media_override.disable()
        self._tmp.cleanup()

    def _upload_api(
        self,
        filename: str,
        processors: list[str],
        *,
        title: str = '',
        task_label: str = '',
        params: dict[str, Any] | None = None
    ) -> tuple[str, dict[str, ProcessingRun]]:
        upload = SimpleUploadedFile(
            filename, self.mp4_bytes, content_type = 'video/mp4'
        )
        data: dict[str, Any] = dict(
            file = upload,
            title = title,
            task_label = task_label,
            processors = processors
        )
        if exists(params):
            data['params_json'] = json.dumps(params)

        resp = self.client.post(reverse('api_videos'), data)
        self.assertEqual(resp.status_code, 201)
        video_id = str(resp.json()['id'])
        runs = {
            r.processor: r for r in ProcessingRun.objects.filter(video_id = video_id)
        }
        return video_id, runs

    def test_processors_api_lists_two_stage_neural_and_symbolic(self) -> None:
        resp = self.client.get(reverse('api_processors'))
        self.assertEqual(resp.status_code, 200)
        kinds = {item['slug']: item['kind'] for item in resp.json()['processors']}
        self.assertEqual(
            kinds,
            dict(
                video_metadata = 'symbolic',
                hand_detect = 'neural',
                egocentric_classify = 'symbolic',
                wilor_hands = 'neural',
                hand_kinematics = 'symbolic',
                supermimic_policy = 'neural',
                vla_policy = 'neural'
            )
        )

    def test_upload_validation_rejects_bad_extension(self) -> None:
        bad = SimpleUploadedFile('notes.txt', b'hello', content_type = 'text/plain')
        resp = self.client.post(reverse('api_videos'), dict(file = bad))
        self.assertEqual(resp.status_code, 400)
        self.assertIn('Unsupported video format', resp.json()['error'])

    def test_html_upload_form_redirects_to_video_detail(self) -> None:
        upload = SimpleUploadedFile(
            'form_clip.mp4', self.mp4_bytes, content_type = 'video/mp4'
        )
        resp = self.client.post(
            reverse('video_upload'),
            dict(
                file = upload,
                title = 'Form Clip',
                task_label = 'pour-water',
                processors = ['video_metadata']
            )
        )
        self.assertEqual(resp.status_code, 302)
        video = Video.objects.get(title = 'Form Clip')
        self.assertEqual(
            resp['Location'],
            reverse('video_detail', kwargs = dict(video_id = video.id))
        )
        self.assertEqual(video.runs.count(), 1)

    def test_end_to_end_two_stage_screening_and_wilor_dag(self) -> None:
        video_id, runs = self._upload_api(
            'ego_pinch.mp4',
            ['video_metadata', 'hand_kinematics'],
            title = 'Pinch Demo',
            task_label = 'pinch-cube',
            params = dict(wilor_hands = dict(frame_stride = 1))
        )

        self.assertEqual(
            set(runs.keys()),
            {
                'video_metadata',
                'hand_detect',
                'egocentric_classify',
                'wilor_hands',
                'hand_kinematics'
            }
        )
        self.assertEqual(runs['video_metadata'].status, RunStatus.QUEUED)
        self.assertEqual(runs['hand_detect'].status, RunStatus.QUEUED)
        self.assertEqual(runs['egocentric_classify'].status, RunStatus.WAITING)
        self.assertEqual(runs['wilor_hands'].status, RunStatus.WAITING)
        self.assertEqual(runs['hand_kinematics'].status, RunStatus.WAITING)

        queued_jobs = list(self.connector.jobs.values())
        self.assertEqual(len(queued_jobs), 2)
        self.assertEqual({j['queue_name'] for j in queued_jobs}, {'symbolic', 'neural'})

        # 1. symbolic video_metadata

        meta_summary = execute_processing_run(str(runs['video_metadata'].id))
        self.assertEqual(meta_summary['frame_count'], 12)

        # 2. stage 1: hand_detect -> unlocks stage 2

        with patch(
            'hub.processors.hand_detect.detect_hands_in_samples',
            return_value = fake_hand_detect_report(egocentric = True, has_hands = True)
        ):
            detect_summary = execute_processing_run(str(runs['hand_detect'].id))
        self.assertTrue(detect_summary['has_hands'])
        self.assertEqual(
            ProcessingRun.objects.get(pk = runs['egocentric_classify'].id).status,
            RunStatus.QUEUED
        )

        # 3. stage 2: egocentric_classify -> unlocks wilor_hands

        ego_summary = execute_processing_run(str(runs['egocentric_classify'].id))
        self.assertEqual(ego_summary['viewpoint'], 'egocentric')
        self.assertEqual(
            ProcessingRun.objects.get(pk = runs['wilor_hands'].id).status,
            RunStatus.QUEUED
        )

        # 4. neural wilor_hands -> unlocks symbolic Nim hand_kinematics

        with patch(
            'hub.processors.wilor_hands.get_cached_extractor',
            return_value = FakeWiLoRExtractor()
        ):
            wilor_summary = execute_processing_run(str(runs['wilor_hands'].id))
        self.assertEqual(wilor_summary['detected_frames'], 12)

        kin_run = ProcessingRun.objects.get(pk = runs['hand_kinematics'].id)
        self.assertEqual(kin_run.status, RunStatus.QUEUED)

        kin_summary = execute_processing_run(str(kin_run.id))
        self.assertEqual(kin_summary['quality'], 'pass')
        self.assertEqual(kin_summary['pinch_events'], 1)
        self.assertAlmostEqual(kin_summary['wrist_2d_path'], 33.0 / 64.0, places = 3)

        video = Video.objects.get(pk = video_id)
        self.assertTrue(video.has_hands)
        self.assertTrue(video.is_egocentric)
        self.assertIsNotNone(video.egocentric_score)

        # 5. views, htmx, range media, api filters, and htmx re-run

        detail = self.client.get(
            reverse('video_detail', kwargs = dict(video_id = video_id))
        )
        self.assertEqual(detail.status_code, 200)
        self.assertContains(detail, 'hands detected')
        self.assertContains(detail, 'egocentric')

        partial = self.client.get(
            reverse('video_runs_partial', kwargs = dict(video_id = video_id)),
            HTTP_HX_REQUEST = 'true'
        )
        self.assertEqual(partial.status_code, 200)
        self.assertNotContains(partial, 'hx-trigger="every 2s"')
        self.assertContains(partial, 'hx-swap-oob="true"')

        with override_settings(DEBUG = True):
            media_resp = self.client.get(video.file.url, HTTP_RANGE = 'bytes=0-127')
        self.assertEqual(media_resp.status_code, 206)
        self.assertEqual(media_resp['Accept-Ranges'], 'bytes')

        yes_vids = self.client.get(
            reverse('api_videos') + '?has_hands=true&is_egocentric=true'
        ).json()['videos']
        no_vids = self.client.get(
            reverse('api_videos') + '?has_hands=false'
        ).json()['videos']
        self.assertEqual(len(yes_vids), 1)
        self.assertEqual(len(no_vids), 0)

        htmx_rerun = self.client.post(
            reverse('enqueue_video_runs', kwargs = dict(video_id = video_id)),
            dict(processors = 'hand_kinematics'),
            HTTP_HX_REQUEST = 'true'
        )
        self.assertEqual(htmx_rerun.status_code, 200)
        self.assertContains(htmx_rerun, 'hx-trigger="every 2s"')

    def test_stage1_no_hands_gate_skips_stage2_and_wilor(self) -> None:
        video_id, runs = self._upload_api('empty_room.mp4', ['hand_kinematics'])

        with patch(
            'hub.processors.hand_detect.detect_hands_in_samples',
            return_value = fake_hand_detect_report(has_hands = False)
        ):
            summary = execute_processing_run(str(runs['hand_detect'].id))

        self.assertEqual(summary['verdict'], 'no_hands')
        self.assertFalse(summary['has_hands'])

        video = Video.objects.get(pk = video_id)
        self.assertIs(video.has_hands, False)
        self.assertIs(video.is_egocentric, False)

        for slug in ('egocentric_classify', 'wilor_hands', 'hand_kinematics'):
            downstream = ProcessingRun.objects.get(pk = runs[slug].id)
            self.assertEqual(downstream.status, RunStatus.SKIPPED)
            self.assertIn('hand_detect', downstream.error)

    def test_stage2_optional_egocentric_gate_can_halt_non_egocentric(self) -> None:
        video_id, runs = self._upload_api(
            'third_person.mp4',
            ['hand_kinematics'],
            params = dict(egocentric_classify = dict(require_egocentric = True))
        )

        with patch(
            'hub.processors.hand_detect.detect_hands_in_samples',
            return_value = fake_hand_detect_report(egocentric = False, has_hands = True)
        ):
            execute_processing_run(str(runs['hand_detect'].id))

        ego = execute_processing_run(str(runs['egocentric_classify'].id))
        self.assertEqual(ego['viewpoint'], 'non_egocentric')

        video = Video.objects.get(pk = video_id)
        self.assertIs(video.has_hands, True)
        self.assertIs(video.is_egocentric, False)

        for slug in ('wilor_hands', 'hand_kinematics'):
            downstream = ProcessingRun.objects.get(pk = runs[slug].id)
            self.assertEqual(downstream.status, RunStatus.SKIPPED)
            self.assertIn('egocentric_classify', downstream.error)

    def test_upstream_failure_skips_dependent_runs(self) -> None:
        _, runs = self._upload_api('fail_case.mp4', ['hand_kinematics'])

        with patch(
            'hub.processors.hand_detect.detect_hands_in_samples',
            side_effect = RuntimeError('simulated detector crash')
        ):
            with self.assertRaises(RuntimeError):
                execute_processing_run(str(runs['hand_detect'].id))

        self.assertEqual(
            ProcessingRun.objects.get(pk = runs['hand_detect'].id).status,
            RunStatus.FAILED
        )
        for slug in ('egocentric_classify', 'wilor_hands', 'hand_kinematics'):
            self.assertEqual(
                ProcessingRun.objects.get(pk = runs[slug].id).status,
                RunStatus.SKIPPED
            )

    def test_custom_extensible_processor_plugs_in_cleanly(self) -> None:
        class BrightnessTagProcessor(VideoProcessor):
            slug = 'test_symbolic_tagger'
            display_name = 'Test Symbolic Tagger'
            description = 'Custom symbolic plugin.'
            kind = ProcessorKind.SYMBOLIC
            default_enabled = False

            def run(self, ctx: ProcessingContext) -> ProcessorOutput:
                return ProcessorOutput(summary = dict(tag = 'custom-ok'))

        register_processor(BrightnessTagProcessor(), replace = True)
        try:
            _, runs = self._upload_api('custom.mp4', ['test_symbolic_tagger'])
            summary = execute_processing_run(str(runs['test_symbolic_tagger'].id))
            self.assertEqual(summary['tag'], 'custom-ok')
        finally:
            registry.unregister('test_symbolic_tagger')

# supermimic & customizable hand asset tests

MINI_CUSTOM_HAND_MJCF = '''<mujoco model="mini_two_finger">
  <compiler angle="radian"/>
  <worldbody>
    <light pos="0.2 -0.4 0.5" dir="-0.2 0.4 -0.5"/>
    <body name="palm" pos="0 0 0">
      <geom type="box" size="0.03 0.01 0.04" rgba="0.3 0.5 0.8 1"/>
      <body name="index_mcp" pos="0.02 0 0.045">
        <joint name="index_j1" type="hinge" axis="1 0 0"
               limited="true" range="-0.2 1.4"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.035"
              size="0.007" rgba="0.6 0.8 0.9 1"/>
        <body name="index_pip" pos="0 0 0.035">
          <joint name="index_j2" type="hinge" axis="1 0 0"
                 limited="true" range="-0.1 1.4"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.03"
                size="0.006" rgba="0.6 0.8 0.9 1"/>
          <body name="index_tip" pos="0 0 0.03">
            <inertial pos="0 0 0" mass="0.002" diaginertia="1e-6 1e-6 1e-6"/>
          </body>
        </body>
      </body>
      <body name="pinky_mcp" pos="-0.02 0 0.04">
        <joint name="pinky_j1" type="hinge" axis="1 0 0"
               limited="true" range="-0.2 1.4"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.03"
              size="0.006" rgba="0.6 0.8 0.9 1"/>
        <body name="pinky_pip" pos="0 0 0.03">
          <joint name="pinky_j2" type="hinge" axis="1 0 0"
                 limited="true" range="-0.1 1.4"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.025"
                size="0.005" rgba="0.6 0.8 0.9 1"/>
          <body name="pinky_tip" pos="0 0 0.025">
            <inertial pos="0 0 0" mass="0.002" diaginertia="1e-6 1e-6 1e-6"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
'''

def write_synthetic_wilor_npz(path: Path, num_frames: int = 24) -> None:
    kp3d = np.zeros((num_frames, 21, 3), dtype = np.float32)
    rest = np.zeros((21, 3), dtype = np.float32)

    # open rest palm: +X index->pinky, +Z finger direction
    rest[5] = [0.02, 0.0, 0.05]
    rest[6] = [0.02, 0.0, 0.085]
    rest[8] = [0.02, 0.0, 0.115]
    rest[17] = [-0.02, 0.0, 0.045]
    rest[18] = [-0.02, 0.0, 0.075]
    rest[20] = [-0.02, 0.0, 0.10]

    for t in range(num_frames):
        theta = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / max(1, num_frames - 1)))
        kp3d[t] = rest
        kp3d[t, 6] = rest[5] + np.array(
            [0.0, -0.035 * np.sin(theta), 0.035 * np.cos(theta)],
            dtype = np.float32
        )
        kp3d[t, 8] = kp3d[t, 6] + np.array(
            [0.0, -0.03 * np.sin(1.4 * theta), 0.03 * np.cos(1.4 * theta)],
            dtype = np.float32
        )
        kp3d[t, 18] = rest[17] + np.array(
            [0.0, -0.03 * np.sin(0.8 * theta), 0.03 * np.cos(0.8 * theta)],
            dtype = np.float32
        )
        kp3d[t, 20] = kp3d[t, 18] + np.array(
            [0.0, -0.025 * np.sin(1.2 * theta), 0.025 * np.cos(1.2 * theta)],
            dtype = np.float32
        )

    kp2d = np.full((num_frames, 21, 2), 32.0, dtype = np.float32)
    bboxes = np.tile(np.array([10, 10, 54, 54], np.float32), (num_frames, 1))
    path.parent.mkdir(parents = True, exist_ok = True)
    np.savez_compressed(
        str(path),
        keypoints_3d_canonical = kp3d,
        keypoints_3d_cam = kp3d,
        keypoints_2d = kp2d,
        bboxes = bboxes,
        mano_rest_joints = rest,
        detected = np.ones(num_frames, dtype = bool),
        fps = np.array(15.0, dtype = np.float32),
        frame_size = np.array((64, 64), dtype = np.int32)
    )

class SuperMimicHandAssetTests(TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.media_dir = self.root / 'media'
        self.export_dir = self.root / 'exported_policies'
        self._media_override = override_settings(
            MEDIA_ROOT = self.media_dir,
            CROWDEGO_POLICIES_DIR = self.media_dir / 'policies',
            CROWDEGO_SUPERMIMIC_DEVICE = 'cpu'
        )
        self._media_override.enable()

        self.connector = procrastinate_testing.InMemoryConnector()
        self._connector_ctx = procrastinate_app.replace_connector(self.connector)
        self._connector_ctx.__enter__()

        self.custom_xml = self.root / 'mini_hand.xml'
        self.custom_xml.write_text(MINI_CUSTOM_HAND_MJCF)

    def tearDown(self) -> None:
        self._connector_ctx.__exit__(None, None, None)
        self._media_override.disable()
        self._tmp.cleanup()

    def _register_custom_hand(self) -> dict[str, Any]:
        payload = dict(
            slug = 'mini_two_finger',
            name = 'Mini 2-Finger Custom Hand',
            asset_format = 'mjcf',
            source_path = str(self.custom_xml),
            actuator_mode = 'torque',
            actuator_gear = 0.25,
            joint_damping = 0.02,
            joint_armature = 0.002,
            substeps = 4,
            validate_mujoco = True,
            config = dict(
                tip_bodies = ['index_tip', 'pinky_tip'],
                finger_spans = [
                    ['index_mcp', 'index_tip', 5, 8],
                    ['pinky_mcp', 'pinky_tip', 17, 20]
                ],
                retarget_bones = [
                    ['index_mcp', 'index_pip', 5, 6],
                    ['index_pip', 'index_tip', 6, 8],
                    ['pinky_mcp', 'pinky_pip', 17, 18],
                    ['pinky_pip', 'pinky_tip', 18, 20]
                ],
                palm_across_bodies = ['index_mcp', 'pinky_mcp'],
                strip_collision_geoms = False,
                camera = dict(
                    lookat = [0.0, 0.0, 0.05],
                    distance = 0.28,
                    elevation = -10.0,
                    azimuth = 90.0
                )
            )
        )
        resp = self.client.post(
            reverse('api_hand_assets'),
            data = json.dumps(payload),
            content_type = 'application/json'
        )
        self.assertEqual(resp.status_code, 201, resp.content.decode())
        return resp.json()

    def test_builtin_presets_and_custom_hand_validation(self) -> None:
        resp = self.client.get(reverse('api_hand_assets'))
        self.assertEqual(resp.status_code, 200)
        slugs = {item['slug'] for item in resp.json()['hand_assets']}
        self.assertIn('ruka_v2', slugs)
        self.assertIn('wuji_right', slugs)

        created = self._register_custom_hand()
        self.assertTrue(created['inspection']['valid'])
        self.assertEqual(created['inspection']['nq'], 4)
        self.assertEqual(created['inspection']['nu'], 4)

        bad_payload = dict(
            slug = 'broken_hand',
            name = 'Broken Hand',
            asset_format = 'mjcf',
            source_path = str(self.custom_xml),
            validate_mujoco = True,
            config = dict(
                tip_bodies = ['does_not_exist'],
                retarget_bones = [['palm', 'does_not_exist', 5, 8]]
            )
        )
        bad_resp = self.client.post(
            reverse('api_hand_assets'),
            data = json.dumps(bad_payload),
            content_type = 'application/json'
        )
        self.assertEqual(bad_resp.status_code, 400)
        self.assertIn('does_not_exist', bad_resp.json()['error'])

        page = self.client.get(reverse('hand_assets'))
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, 'Mini 2-Finger Custom Hand')

    def test_e2e_custom_hand_supermimic_training_produces_loadable_pt(self) -> None:
        self._register_custom_hand()

        # create a video with a succeeded wilor_hands NPZ artifact
        mp4_bytes = make_sample_mp4(num_frames = 24, size = 64, fps = 15)
        upload = SimpleUploadedFile(
            'hand_demo.mp4', mp4_bytes, content_type = 'video/mp4'
        )
        video = Video.objects.create(
            title = 'Synthetic Hand Curl',
            file = upload,
            original_filename = 'hand_demo.mp4',
            file_size = len(mp4_bytes),
            has_hands = True,
            is_egocentric = True
        )
        wilor_run = ProcessingRun.objects.create(
            video = video,
            processor = 'wilor_hands',
            kind = ProcessorKind.NEURAL,
            queue = 'neural',
            status = RunStatus.SUCCEEDED,
            params = dict(frame_stride = 1)
        )
        npz_rel = f'artifacts/{video.id}/{wilor_run.id}/wilor_hands.npz'
        write_synthetic_wilor_npz(self.media_dir / npz_rel, num_frames = 24)
        wilor_run.artifacts = dict(keypoints_npz = npz_rel)
        wilor_run.save(update_fields = ['artifacts'])

        # 1. multi-video TrainingJob API -> .pt saved in media + export_dir
        train_resp = self.client.post(
            reverse('api_trainings'),
            data = json.dumps(
                dict(
                    name = 'Mini Hand Policy',
                    hand_asset = 'mini_two_finger',
                    video_ids = [str(video.id)],
                    save_dir = str(self.export_dir),
                    params = dict(
                        device = 'cpu',
                        retarget_steps = 25,
                        num_iterations = 2,
                        num_envs = 4,
                        warmup_steps = 12,
                        warmup_wm_updates = 6,
                        batch_size = 32,
                        wm_updates = 2,
                        policy_updates = 2,
                        render_eval_video = True
                    )
                )
            ),
            content_type = 'application/json'
        )
        self.assertEqual(train_resp.status_code, 202, train_resp.content.decode())
        job_id = train_resp.json()['id']

        summary = execute_training_job(job_id)
        self.assertEqual(summary['hand_asset'], 'mini_two_finger')
        self.assertEqual(summary['dof'], 4)

        job = TrainingJob.objects.get(pk = job_id)
        self.assertEqual(job.status, RunStatus.SUCCEEDED)
        self.assertTrue(job.checkpoint_path.endswith('mini_two_finger_supermimic.pt'))

        media_pt = self.media_dir / job.checkpoint_path
        exported_pt = Path(job.exported_checkpoint_path)
        self.assertTrue(media_pt.is_file())
        self.assertTrue(exported_pt.is_file())
        self.assertEqual(exported_pt.parent.resolve(), self.export_dir.resolve())

        ckpt = torch.load(str(exported_pt), map_location = 'cpu', weights_only = False)
        self.assertEqual(ckpt['format'], 'crowdego_supermimic_v1')
        self.assertEqual(ckpt['nq'], 4)
        self.assertEqual(ckpt['nu'], 4)
        self.assertEqual(ckpt['hand_asset']['slug'], 'mini_two_finger')
        self.assertIn('actor_state_dict', ckpt)
        self.assertIn('world_model_state_dict', ckpt)
        for tensor in ckpt['actor_state_dict'].values():
            self.assertTrue(torch.isfinite(tensor).all())

        # verify HTTP download of .pt + training detail page
        with override_settings(DEBUG = True):
            pt_resp = self.client.get(job.checkpoint_url or '')
        self.assertEqual(pt_resp.status_code, 200)
        self.assertGreater(int(pt_resp['Content-Length']), 1000)

        detail_resp = self.client.get(
            reverse('training_job_detail', kwargs = dict(job_id = job.id))
        )
        self.assertEqual(detail_resp.status_code, 200)
        self.assertContains(detail_resp, 'Download Trained Policy (.pt)')
        self.assertContains(detail_resp, str(exported_pt))

        # 2. per-video supermimic_policy processor path in DAG
        enq_resp = self.client.post(
            reverse('api_enqueue_runs', kwargs = dict(video_id = video.id)),
            data = json.dumps(
                dict(
                    processors = ['supermimic_policy'],
                    reuse_succeeded = True,
                    params = dict(
                        supermimic_policy = dict(
                            hand_asset = 'mini_two_finger',
                            device = 'cpu',
                            retarget_steps = 20,
                            num_iterations = 2,
                            warmup_steps = 12,
                            warmup_wm_updates = 6,
                            render_eval_video = False
                        )
                    )
                )
            ),
            content_type = 'application/json'
        )
        self.assertEqual(enq_resp.status_code, 202, enq_resp.content.decode())
        policy_run_id = enq_resp.json()['runs'][0]['id']

        proc_summary = execute_processing_run(policy_run_id)
        self.assertEqual(proc_summary['hand_asset'], 'mini_two_finger')
        policy_run = ProcessingRun.objects.get(pk = policy_run_id)
        self.assertEqual(policy_run.status, RunStatus.SUCCEEDED)
        self.assertIn('policy_pt', policy_run.artifacts)
        self.assertTrue((self.media_dir / policy_run.artifacts['policy_pt']).is_file())
        self.assertTrue(HandAsset.objects.filter(slug = 'mini_two_finger').exists())

        # 3. downstream vla_policy processor path reusing succeeded supermimic_policy
        vla_enq = self.client.post(
            reverse('api_enqueue_runs', kwargs = dict(video_id = video.id)),
            data = json.dumps(
                dict(
                    processors = ['vla_policy'],
                    reuse_succeeded = True,
                    params = dict(
                        vla_policy = dict(
                            device = 'cpu',
                            obs_source = 'sim_render',
                            rollouts_per_clip = 2,
                            dagger_rounds = 1,
                            action_chunk_len = 4,
                            num_train_steps = 10,
                            image_size = 64,
                            render_eval_video = True
                        )
                    )
                )
            ),
            content_type = 'application/json'
        )
        self.assertEqual(vla_enq.status_code, 202, vla_enq.content.decode())
        vla_runs = vla_enq.json()['runs']
        self.assertEqual(len(vla_runs), 1)
        self.assertEqual(vla_runs[0]['processor'], 'vla_policy')

        vla_summary = execute_processing_run(vla_runs[0]['id'])
        self.assertEqual(vla_summary['hand_asset'], 'mini_two_finger')
        vla_run = ProcessingRun.objects.get(pk = vla_runs[0]['id'])
        self.assertEqual(vla_run.status, RunStatus.SUCCEEDED)
        self.assertIn('vla_policy_pt', vla_run.artifacts)
        self.assertIn('sim_rollouts_npz', vla_run.artifacts)
        self.assertIn('vla_eval_mp4', vla_run.artifacts)

        with np.load(
            self.media_dir / vla_run.artifacts['sim_rollouts_npz'], allow_pickle = False
        ) as rollouts_data:
            for key in ('qpos', 'qvel', 'states', 'actions', 'actions_ctrl', 'mean'):
                self.assertIn(key, rollouts_data.files)
            self.assertEqual(rollouts_data['qpos'].shape[-1], 4)
            self.assertEqual(rollouts_data['qvel'].shape[-1], 4)
            self.assertEqual(rollouts_data['actions_ctrl'].shape[-1], 4)

        vla_pt = self.media_dir / vla_run.artifacts['vla_policy_pt']
        self.assertTrue(vla_pt.is_file())
        vla_payload, vla_model = load_vla_checkpoint(vla_pt, device = 'cpu')
        self.assertEqual(vla_payload['format'], 'crowdego_pizero_vla_v1')
        self.assertEqual(vla_payload['model_family'], 'lucidrains/pi-zero-pytorch')
        self.assertEqual(vla_payload['nq'], 4)
        self.assertEqual(vla_payload['nu'], 4)
        with torch.no_grad():
            sample_out = vla_model.sample(
                torch.zeros((1, 3, 64, 64)),
                torch.ones((1, 1), dtype = torch.long),
                torch.zeros((1, int(vla_payload['dim_joint_state']))),
                trajectory_length = int(vla_payload['action_chunk_len']),
                steps = 2
            )
        self.assertEqual(tuple(sample_out.shape), (1, 4, 4))
        self.assertTrue(torch.isfinite(sample_out).all())

        # 4. combined multi-video TrainingJob with train_vla=True
        combo_resp = self.client.post(
            reverse('api_trainings'),
            data = json.dumps(
                dict(
                    name = 'Mini RL + PiZero VLA',
                    hand_asset = 'mini_two_finger',
                    video_ids = [str(video.id)],
                    params = dict(
                        device = 'cpu',
                        retarget_steps = 15,
                        num_iterations = 1,
                        num_envs = 4,
                        warmup_steps = 12,
                        warmup_wm_updates = 5,
                        batch_size = 32,
                        wm_updates = 2,
                        policy_updates = 1,
                        render_eval_video = False,
                        train_vla = True,
                        vla_rollouts_per_clip = 2,
                        vla_dagger_rounds = 0,
                        vla_action_chunk_len = 4,
                        vla_train_steps = 10
                    )
                )
            ),
            content_type = 'application/json'
        )
        self.assertEqual(combo_resp.status_code, 202, combo_resp.content.decode())
        combo_id = combo_resp.json()['id']
        combo_summary = execute_training_job(combo_id)
        self.assertIn('vla_model', combo_summary)
        combo_job = TrainingJob.objects.get(pk = combo_id)
        self.assertEqual(combo_job.status, RunStatus.SUCCEEDED)
        self.assertIsNotNone(combo_job.vla_checkpoint_url)
        self.assertTrue(
            (self.media_dir / combo_job.artifacts['vla_policy_pt']).is_file()
        )

        # 5. one-tap mobile preset='full' enqueues entire video -> RL -> VLA DAG
        preset_upload = SimpleUploadedFile(
            'phone_take.mp4', mp4_bytes, content_type = 'video/mp4'
        )
        preset_resp = self.client.post(
            reverse('api_videos'),
            dict(
                file = preset_upload,
                task_label = 'pinch-cube',
                preset = 'full',
                hand_asset = 'mini_two_finger'
            )
        )
        self.assertEqual(preset_resp.status_code, 201, preset_resp.content.decode())
        preset_runs = {
            r['processor']: r for r in preset_resp.json()['runs']
        }
        self.assertIn('supermimic_policy', preset_runs)
        self.assertIn('vla_policy', preset_runs)
        self.assertEqual(
            preset_runs['supermimic_policy']['params']['hand_asset'],
            'mini_two_finger'
        )
