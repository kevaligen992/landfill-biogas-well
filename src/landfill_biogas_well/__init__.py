"""Landfill vertical gas-well leachate micro-batch gradient accumulation package."""

from .cell_adjudication import (
    CellBaselineAdjudicator,
    AdjudicationPolicy,
    AdjudicationReport,
)
from .http_api import BiogasRouter, create_server
from .pipeline import BiogasWellPipeline

__version__ = "0.2.0"

__all__ = [
    "BiogasRouter",
    "BiogasWellPipeline",
    "CellBaselineAdjudicator",
    "AdjudicationPolicy",
    "AdjudicationReport",
    "__version__",
    "create_server",
]
