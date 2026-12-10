"""Top-level alias module for cell baseline adjudication.

The canonical implementation lives in :mod:`landfill_biogas_well.cell_adjudication`;
this module re-exports its public surface so callers can use either import path.
"""

from .cell_adjudication import (
    ADJUDICATION_CHANNELS,
    CellAdjudicationService,
    CellBaselineAdjudicator,
    CellBaselineAdjudication,
    AdjudicationPolicy,
    AdjudicationReport,
    ChannelBaseline,
    RobustBaselinePolicy,
    RobustCellBaselineAdjudicator,
    STATUS_ACCEPTED,
    STATUS_EXTREME_LEAK,
    STATUS_WATCH,
    WellAdjudication,
    build_extreme_leak_scenario,
    build_ten_thousand_stress,
    compose_attenuation,
)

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
