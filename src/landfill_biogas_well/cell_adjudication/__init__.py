"""Cell-level robust baseline adjudication for extreme leakage/high-oxygen wells.

Public facade for the deterministic median/MAD cell baseline adjudicator that keeps the
cell-wide calibration canonical across shard splits, out-of-order reports, and
rollback-resume replays while hard-isolating adjudicated extreme leakage wells.
"""

from .contracts import (
    ADJUDICATION_CHANNELS,
    STATUS_ACCEPTED,
    STATUS_EXTREME_LEAK,
    STATUS_WATCH,
    AdjudicationPolicy,
    AdjudicationReport,
    CellBaselineAdjudication,
    ChannelBaseline,
    WellAdjudication,
)
from .scenario import build_extreme_leak_scenario, build_ten_thousand_stress
from .service import CellBaselineAdjudicator, compose_attenuation

# Descriptive aliases for callers that prefer the robust-baseline vocabulary.
RobustCellBaselineAdjudicator = CellBaselineAdjudicator
RobustBaselinePolicy = AdjudicationPolicy
CellAdjudicationService = CellBaselineAdjudicator

__all__ = [
    "ADJUDICATION_CHANNELS",
    "CellBaselineAdjudicator",
    "CellAdjudicationService",
    "AdjudicationPolicy",
    "AdjudicationReport",
    "CellBaselineAdjudication",
    "ChannelBaseline",
    "WellAdjudication",
    "STATUS_ACCEPTED",
    "STATUS_WATCH",
    "STATUS_EXTREME_LEAK",
    "RobustCellBaselineAdjudicator",
    "RobustBaselinePolicy",
    "build_extreme_leak_scenario",
    "build_ten_thousand_stress",
    "compose_attenuation",
]
