"""Micro-batch gas-yield gradient accumulation with L2 cap, waste-age decay, and epoch fencing."""

from .contracts import (
    EpochUpdateResult,
    GradAccConfig,
    MicroGradAccumulator,
    StaleEpochError,
    YieldModelWeights,
)
from .service import MethaneGradAccService

__all__ = [
    "EpochUpdateResult",
    "GradAccConfig",
    "MethaneGradAccService",
    "MicroGradAccumulator",
    "StaleEpochError",
    "YieldModelWeights",
]
