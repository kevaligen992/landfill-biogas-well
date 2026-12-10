"""Data contracts for oxygen-ingress hazard scoring and quarantine holds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class GuardFenceError(RuntimeError):
    """Raised when an intrusion gate evaluation carries a stale epoch or fence generation."""


@dataclass(frozen=True)
class IntrusionPolicy:
    """Thresholds governing oxygen-spike attenuation and well quarantine."""

    o2_warn_pct: float = 2.0
    o2_quarantine_pct: float = 5.0
    min_ch4_co2_ratio: float = 0.75
    max_abs_vacuum_z: float = 3.5
    attenuation_slope: float = 0.65
    hazard_temperature: float = 1.0


@dataclass(frozen=True)
class WellHazardScore:
    """Per-well intrusion assessment and deterministic attenuation factor."""

    well_token: str
    cell_id: str
    well_id: str
    o2_pct: float
    ch4_co2_ratio: float
    hazard_logit: float
    attenuation_weight: float
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "well_token": self.well_token,
            "cell_id": self.cell_id,
            "well_id": self.well_id,
            "o2_pct": self.o2_pct,
            "ch4_co2_ratio": self.ch4_co2_ratio,
            "hazard_logit": self.hazard_logit,
            "attenuation_weight": self.attenuation_weight,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class QuarantineHold:
    """Audit record for a well isolated due to severe air intrusion."""

    well_token: str
    cell_id: str
    well_id: str
    epoch_version: int
    fence_generation: int
    o2_pct: float
    hazard_logit: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "well_token": self.well_token,
            "cell_id": self.cell_id,
            "well_id": self.well_id,
            "epoch_version": self.epoch_version,
            "fence_generation": self.fence_generation,
            "o2_pct": self.o2_pct,
            "hazard_logit": self.hazard_logit,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GuardDecision:
    """Batch intrusion gate summary including attenuation map and quarantine holds."""

    epoch_version: int
    fence_generation: int
    scores: tuple[WellHazardScore, ...]
    attenuation_by_token: dict[str, float]
    hazard_shares_by_token: dict[str, float]
    quarantine_holds: tuple[QuarantineHold, ...]
    accepted_count: int
    attenuated_count: int
    quarantined_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_version": self.epoch_version,
            "fence_generation": self.fence_generation,
            "accepted_count": self.accepted_count,
            "attenuated_count": self.attenuated_count,
            "quarantined_count": self.quarantined_count,
            "quarantine_holds": [h.to_dict() for h in self.quarantine_holds],
        }
