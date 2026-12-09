"""STS-01 Core Execution & Pipeline Package."""

from typing import Any

from sts01.core.runtime import (
    RuntimeManager,
    cleanup_session,
    create_inference_session,
    detect_available_providers,
)


def __getattr__(name: str) -> Any:
    if name == "SeparationPipeline":
        from sts01.core.pipeline import SeparationPipeline
        return SeparationPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "RuntimeManager",
    "create_inference_session",
    "cleanup_session",
    "detect_available_providers",
    "SeparationPipeline",
]
