from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from hub.helpers import default, exists
from hub.models import ProcessorKind

if TYPE_CHECKING:
    from hub.models import ProcessingRun, Video

ParamType = Literal['select', 'int', 'float', 'bool', 'str']

# parameter schema

@dataclass(frozen = True, slots = True)
class ParamSpec:
    name: str
    label: str
    param_type: ParamType
    default: Any
    choices: tuple[str, ...] = ()
    min_value: float | None = None
    max_value: float | None = None
    help_text: str = ''

    def coerce(self, value: Any) -> Any:
        if not exists(value) or value == '':
            return self.default

        if self.param_type == 'bool':
            if isinstance(value, bool):
                return value
            return str(value).strip().lower() in {'1', 'true', 'yes', 'on'}

        if self.param_type == 'int':
            val = int(value)
            if exists(self.min_value) and val < self.min_value:
                raise ValueError(f'{self.name} must be >= {int(self.min_value)}')
            if exists(self.max_value) and val > self.max_value:
                raise ValueError(f'{self.name} must be <= {int(self.max_value)}')
            return val

        if self.param_type == 'float':
            val_f = float(value)
            if exists(self.min_value) and val_f < self.min_value:
                raise ValueError(f'{self.name} must be >= {self.min_value}')
            if exists(self.max_value) and val_f > self.max_value:
                raise ValueError(f'{self.name} must be <= {self.max_value}')
            return val_f

        val_s = str(value).strip()
        if self.param_type == 'select' and self.choices and val_s not in self.choices:
            allowed = ', '.join(self.choices)
            raise ValueError(f'{self.name} must be one of: {allowed}')
        return val_s

    def to_dict(self) -> dict[str, Any]:
        return dict(
            name = self.name,
            label = self.label,
            type = self.param_type,
            default = self.default,
            choices = list(self.choices),
            min = self.min_value,
            max = self.max_value,
            help_text = self.help_text
        )

# context & output

@dataclass(slots = True)
class ProcessingContext:
    video: Video
    run: ProcessingRun
    video_path: Path
    output_dir: Path
    media_root: Path
    params: dict[str, Any]
    upstream_runs: dict[str, ProcessingRun] = field(default_factory = dict)

    def artifact_path(self, filename: str) -> Path:
        self.output_dir.mkdir(parents = True, exist_ok = True)
        return self.output_dir / filename

    def relative_media_path(self, path: Path) -> str:
        return path.resolve().relative_to(self.media_root.resolve()).as_posix()

    def upstream_artifact(self, processor_slug: str, artifact_key: str) -> Path:
        upstream = self.upstream_runs.get(processor_slug)
        if not exists(upstream):
            raise FileNotFoundError(
                f"Required upstream processor '{processor_slug}' has not run."
            )

        rel_path = (upstream.artifacts or {}).get(artifact_key)
        if not rel_path:
            raise FileNotFoundError(
                f"Upstream processor '{processor_slug}' missing artifact "
                f"'{artifact_key}'."
            )

        resolved = (self.media_root / str(rel_path)).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f'Upstream artifact missing on disk: {resolved}')
        return resolved

@dataclass(slots = True)
class ProcessorOutput:
    summary: dict[str, Any]
    artifacts: dict[str, str] = field(default_factory = dict)
    video_updates: dict[str, Any] = field(default_factory = dict)
    halt_dependents: bool = False
    halt_reason: str = ''

# base processor

class VideoProcessor(ABC):
    slug: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    kind: ClassVar[ProcessorKind]
    version: ClassVar[str] = '1.0'
    requires: ClassVar[tuple[str, ...]] = ()
    default_enabled: ClassVar[bool] = True
    param_specs: ClassVar[tuple[ParamSpec, ...]] = ()
    queue_name: ClassVar[str | None] = None

    @property
    def queue(self) -> str:
        return default(self.queue_name, str(self.kind))

    def default_params(self) -> dict[str, Any]:
        return {spec.name: spec.default for spec in self.param_specs}

    def coerce_params(self, raw: Mapping[str, Any] | None) -> dict[str, Any]:
        incoming = raw or {}
        return {
            spec.name: spec.coerce(incoming.get(spec.name, spec.default))
            for spec in self.param_specs
        }

    def describe(self) -> dict[str, Any]:
        return dict(
            slug = self.slug,
            display_name = self.display_name,
            description = self.description,
            kind = str(self.kind),
            queue = self.queue,
            version = self.version,
            requires = list(self.requires),
            default_enabled = self.default_enabled,
            params = [spec.to_dict() for spec in self.param_specs]
        )

    @abstractmethod
    def run(self, ctx: ProcessingContext) -> ProcessorOutput:
        ...
