from __future__ import annotations

from typing import Any

import imageio
import numpy as np
from PIL import Image

from hub.helpers import exists
from hub.models import ProcessorKind
from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)

# helpers

def frame_luma_and_sharpness(rgb: np.ndarray) -> tuple[float, float | None]:
    gray = (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    )
    luma = float(gray.mean())

    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return luma, None

    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return luma, float(lap.var())

# processor

class VideoMetadataProcessor(VideoProcessor):
    slug = 'video_metadata'
    display_name = 'Video Metadata & Thumbnail'
    description = (
        'Symbolic stream probe extracting resolution, FPS, duration, brightness/'
        'sharpness sanity metrics, and a preview thumbnail.'
    )
    kind = ProcessorKind.SYMBOLIC
    version = '1.0'
    default_enabled = True
    param_specs = (
        ParamSpec(
            name = 'sample_frames',
            label = 'Quality sample frames',
            param_type = 'int',
            default = 12,
            min_value = 1,
            max_value = 60,
            help_text = (
                'Number of evenly spaced frames probed for brightness & sharpness.'
            )
        ),
    )

    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        sample_target = int(ctx.params.get('sample_frames', 12))
        reader = imageio.get_reader(str(ctx.video_path))
        meta: dict[str, Any] = dict(reader.get_meta_data() or {})

        fps = float(meta.get('fps') or 0.0)
        frame_count = 0
        width, height = 0, 0
        thumb_frame: np.ndarray | None = None
        sampled_luma: list[float] = []
        sampled_sharpness: list[float] = []

        meta_nframes = meta.get('nframes')
        if (
            isinstance(meta_nframes, (int, float))
            and np.isfinite(meta_nframes)
            and meta_nframes > 0
        ):
            sample_stride = max(1, int(meta_nframes) // sample_target)
        else:
            sample_stride = 5

        try:
            for idx, frame in enumerate(reader):
                rgb = np.asarray(frame[..., :3], dtype = np.uint8)
                if frame_count == 0:
                    height, width = rgb.shape[:2]
                    thumb_frame = rgb
                elif frame_count == 10:
                    thumb_frame = rgb

                if idx % sample_stride == 0 and len(sampled_luma) < sample_target:
                    luma, sharp = frame_luma_and_sharpness(rgb)
                    sampled_luma.append(luma)
                    if exists(sharp):
                        sampled_sharpness.append(sharp)

                frame_count += 1
        finally:
            reader.close()

        if frame_count == 0:
            raise ValueError(f'Video {ctx.video_path.name} has 0 decodable frames.')

        duration = float(meta.get('duration') or 0.0)
        if duration <= 0.0 and fps > 0.0:
            duration = frame_count / fps

        artifacts: dict[str, str] = {}
        video_updates: dict[str, Any] = dict(
            width = width,
            height = height,
            frame_count = frame_count,
            fps = round(fps, 3) if fps > 0 else None,
            duration_seconds = round(duration, 3) if duration > 0 else None
        )

        if exists(thumb_frame):
            thumb_img = Image.fromarray(thumb_frame)
            thumb_img.thumbnail((640, 640))
            thumb_path = ctx.artifact_path('thumbnail.jpg')
            thumb_img.save(thumb_path, format = 'JPEG', quality = 85)
            rel_thumb = ctx.relative_media_path(thumb_path)
            artifacts['thumbnail_jpg'] = rel_thumb
            video_updates['thumbnail'] = rel_thumb

        summary: dict[str, Any] = dict(
            resolution = f'{width}x{height}',
            fps = round(fps, 2) if fps > 0 else None,
            frame_count = frame_count,
            duration_seconds = round(duration, 2) if duration > 0 else None,
            aspect_ratio = round(width / max(height, 1), 3),
            mean_brightness = (
                round(float(np.mean(sampled_luma)), 1) if sampled_luma else None
            ),
            sharpness_score = (
                round(float(np.mean(sampled_sharpness)), 1)
                if sampled_sharpness
                else None
            )
        )

        return ProcessorOutput(
            summary = summary,
            artifacts = artifacts,
            video_updates = video_updates
        )
