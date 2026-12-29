from __future__ import annotations

from hub.processors.base import (
    ParamSpec,
    ProcessingContext,
    ProcessorOutput,
    VideoProcessor,
)
from hub.processors.registry import (
    CyclicPipelineError,
    ProcessorError,
    ProcessorRegistry,
    UnknownProcessorError,
    get_processor,
    list_processors,
    register_processor,
    registry,
    resolve_execution_order,
)


def register_builtin_processors() -> None:
    from hub.processors.egocentric_classify import EgocentricClassifierProcessor
    from hub.processors.hand_detect import HandPresenceGateProcessor
    from hub.processors.hand_kinematics import HandKinematicsProcessor
    from hub.processors.supermimic_policy import SuperMimicPolicyProcessor
    from hub.processors.video_metadata import VideoMetadataProcessor
    from hub.processors.vla_policy import VLAPolicyProcessor
    from hub.processors.wilor_hands import WiLoRHandProcessor

    for processor in (
        VideoMetadataProcessor(),
        HandPresenceGateProcessor(),
        EgocentricClassifierProcessor(),
        WiLoRHandProcessor(),
        HandKinematicsProcessor(),
        SuperMimicPolicyProcessor(),
        VLAPolicyProcessor()
    ):
        register_processor(processor)

__all__ = [
    'CyclicPipelineError',
    'ParamSpec',
    'ProcessingContext',
    'ProcessorError',
    'ProcessorOutput',
    'ProcessorRegistry',
    'UnknownProcessorError',
    'VideoProcessor',
    'get_processor',
    'list_processors',
    'register_builtin_processors',
    'register_processor',
    'registry',
    'resolve_execution_order'
]
