from __future__ import annotations

from collections.abc import Sequence

from hub.helpers import exists
from hub.models import ProcessorKind
from hub.processors.base import VideoProcessor

# errors

class ProcessorError(Exception):
    pass

class UnknownProcessorError(ProcessorError):
    pass

class CyclicPipelineError(ProcessorError):
    pass

# registry

class ProcessorRegistry:
    def __init__(self) -> None:
        self._processors: dict[str, VideoProcessor] = {}

    def register(self, processor: VideoProcessor, *, replace: bool = False) -> None:
        if processor.slug in self._processors and not replace:
            return
        self._processors[processor.slug] = processor

    def unregister(self, slug: str) -> None:
        self._processors.pop(slug, None)

    def get(self, slug: str) -> VideoProcessor:
        proc = self._processors.get(slug)
        if not exists(proc):
            raise UnknownProcessorError(f"Unknown processor: '{slug}'")
        return proc

    def all(self, *, kind: ProcessorKind | None = None) -> list[VideoProcessor]:
        procs = list(self._processors.values())
        if exists(kind):
            procs = [p for p in procs if p.kind == kind]
        return procs

    def default_slugs(self) -> list[str]:
        return [p.slug for p in self._processors.values() if p.default_enabled]

    def resolve_execution_order(
        self,
        selected_slugs: Sequence[str]
    ) -> list[VideoProcessor]:
        ordered: list[VideoProcessor] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(slug: str) -> None:
            if slug in visited:
                return
            if slug in visiting:
                raise CyclicPipelineError(
                    f"Cyclic processor dependency involving '{slug}'"
                )

            proc = self.get(slug)
            visiting.add(slug)

            for dep in proc.requires:
                visit(dep)

            visiting.remove(slug)
            visited.add(slug)
            ordered.append(proc)

        for slug in selected_slugs:
            visit(slug)

        return ordered

registry = ProcessorRegistry()

def register_processor(processor: VideoProcessor, *, replace: bool = False) -> None:
    registry.register(processor, replace = replace)

def get_processor(slug: str) -> VideoProcessor:
    return registry.get(slug)

def list_processors(*, kind: ProcessorKind | None = None) -> list[VideoProcessor]:
    return registry.all(kind = kind)

def resolve_execution_order(selected_slugs: Sequence[str]) -> list[VideoProcessor]:
    return registry.resolve_execution_order(selected_slugs)
