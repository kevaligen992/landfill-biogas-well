"""Contracts for deterministic cell-level baseline adjudication against extreme wells.

The adjudication layer resolves the tension between two naive calibrations:

* independently screening extreme wells per shard protects the baseline but makes the
  baseline depend on which shard happened to contain the extremes;
* pooling every reading with arithmetic mean/variance is simple but a small number of
  severe leakage / high-oxygen wells pulls the center and inflates the scale, so healthy
  wells get distorted z-scores and are wrongly attenuated.

The system verdict is a **whole-cell, order/shard-independent robust baseline**
(median + MAD scale) computed from the canonical active reading set, together with an
explicit per-well adjudication label.  The robust estimator has a 50% breakdown point,
so extreme leakage wells cannot move the baseline even though they remain part of the
canonical cell universe; the same verdict drives deterministic isolation of the
adjudicated extreme tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AdjudicationPolicy:
    """Thresholds and estimator knobs for cell baseline adjudication."""

    # Median absolute deviation consistency factor (MAD -> Gaussian std).
    mad_scale_factor: float = 1.4826
    # Robust scale below this value is treated as degenerate (z -> 0 for that channel).
    scale_floor: float = 1e-9
    # A channel robust |z| above this marks a well as an extreme baseline outlier.
    extreme_z_gate: float = 10.0
    # Moderate robust deviation gate used for the ``watch`` verdict.
    watch_z_gate: float = 3.5
    # Air-intrusion gates aligned with ``intrusion_guard.IntrusionPolicy``.
    o2_warn_pct: float = 2.0
    o2_quarantine_pct: float = 5.0
    min_ch4_co2_ratio: float = 0.75
    collapse_ratio_deficit: float = 0.35
    # When MAD is zero (ties / tiny cells), fall back to the population std around the
    # median so non-identical channels still receive a finite scale.
    mad_std_fallback: bool = True
    # Maximum number of decisions embedded in compact serialized reports.
    max_inline_decisions: int = 200000

    def validate(self) -> None:
        if self.mad_scale_factor <= 0.0:
            raise ValueError("mad_scale_factor must be positive")
        if self.scale_floor < 0.0:
            raise ValueError("scale_floor must be non-negative")
        if not (0.0 < self.watch_z_gate <= self.extreme_z_gate):
            raise ValueError("watch_z_gate must be within (0, extreme_z_gate]")
        if self.o2_warn_pct > self.o2_quarantine_pct:
            raise ValueError("o2_warn_pct must be <= o2_quarantine_pct")


# Canonical normalization channel names, matching LeachateGasNormService outputs.
ADJUDICATION_CHANNELS: tuple[str, ...] = (
    "vacuum_kpa",
    "ch4_co2_ratio",
    "leachate_head_m",
    "gas_flow_nm3h",
)

# Verdict statuses.
STATUS_ACCEPTED = "baseline_accepted"
STATUS_WATCH = "baseline_watch"
STATUS_EXTREME_LEAK = "extreme_leak"


@dataclass(frozen=True)
class ChannelBaseline:
    """Robust center/scale baseline for one channel inside one cell."""

    channel: str
    count: int
    center: float
    median_abs_deviation: float
    scale: float
    classical_mean: float
    classical_std: float
    scale_source: str  # "mad" | "std_fallback" | "degenerate"

    def robust_z(self, value: float, z_clip: float = 12.0, scale_floor: float = 1e-9) -> float:
        """Clipped robust z-score against this channel baseline."""
        if self.count == 0 or self.scale <= scale_floor:
            return 0.0
        z = (float(value) - self.center) / self.scale
        if not (z == z):  # NaN guard
            return 0.0
        return max(-z_clip, min(z_clip, z))

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "count": self.count,
            "center": self.center,
            "median_abs_deviation": self.median_abs_deviation,
            "scale": self.scale,
            "classical_mean": self.classical_mean,
            "classical_std": self.classical_std,
            "scale_source": self.scale_source,
        }


@dataclass(frozen=True)
class WellAdjudication:
    """System verdict for one canonical well reading."""

    well_token: str
    cell_id: str
    well_id: str
    status: str
    reason: str
    max_robust_z: float
    o2_pct: float
    isolation_weight: float

    @property
    def is_extreme(self) -> bool:
        return self.status == STATUS_EXTREME_LEAK

    def to_dict(self) -> dict[str, Any]:
        return {
            "well_token": self.well_token,
            "cell_id": self.cell_id,
            "well_id": self.well_id,
            "status": self.status,
            "reason": self.reason,
            "max_robust_z": round(self.max_robust_z, 9),
            "o2_pct": self.o2_pct,
            "isolation_weight": self.isolation_weight,
        }


@dataclass(frozen=True)
class CellBaselineAdjudication:
    """Adjudicated robust baseline and verdicts for a single landfill cell."""

    cell_id: str
    sample_count: int
    channels: tuple[ChannelBaseline, ...]
    decisions: tuple[WellAdjudication, ...]
    extreme_tokens: tuple[str, ...]
    digest: str
    method: str = "median_mad_cell_adjudication"

    def channel(self, name: str) -> ChannelBaseline:
        for ch in self.channels:
            if ch.channel == name:
                return ch
        raise KeyError(f"unknown adjudication channel: {name}")

    @property
    def accepted_count(self) -> int:
        return sum(1 for d in self.decisions if d.status == STATUS_ACCEPTED)

    @property
    def watch_count(self) -> int:
        return sum(1 for d in self.decisions if d.status == STATUS_WATCH)

    @property
    def extreme_count(self) -> int:
        return len(self.extreme_tokens)

    def isolation_weight_by_token(self) -> dict[str, float]:
        return {d.well_token: d.isolation_weight for d in self.decisions}

    def to_dict(self, include_decisions: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cell_id": self.cell_id,
            "method": self.method,
            "sample_count": self.sample_count,
            "accepted_count": self.accepted_count,
            "watch_count": self.watch_count,
            "extreme_count": self.extreme_count,
            "extreme_tokens": list(self.extreme_tokens),
            "channels": [ch.to_dict() for ch in self.channels],
            "digest": self.digest,
        }
        if include_decisions:
            payload["decisions"] = [d.to_dict() for d in self.decisions]
        return payload


@dataclass(frozen=True)
class AdjudicationReport:
    """Canonical whole-epoch adjudication across all cells in a submission."""

    cell_adjudications: tuple[CellBaselineAdjudication, ...]
    policy: AdjudicationPolicy
    digest: str
    total_readings: int = 0
    accepted_count: int = 0
    watch_count: int = 0
    extreme_count: int = 0

    @property
    def cells(self) -> tuple[CellBaselineAdjudication, ...]:
        return self.cell_adjudications

    def by_cell(self) -> dict[str, CellBaselineAdjudication]:
        return {c.cell_id: c for c in self.cell_adjudications}

    def isolation_weight_by_token(self) -> dict[str, float]:
        weights: dict[str, float] = {}
        for cell in self.cell_adjudications:
            weights.update(cell.isolation_weight_by_token())
        return weights

    def extreme_tokens(self) -> tuple[str, ...]:
        tokens: list[str] = []
        for cell in self.cell_adjudications:
            tokens.extend(cell.extreme_tokens)
        return tuple(tokens)

    def to_dict(self, include_decisions: bool = True) -> dict[str, Any]:
        return {
            "method": "cell_median_mad_adjudication",
            "digest": self.digest,
            "total_readings": self.total_readings,
            "accepted_count": self.accepted_count,
            "watch_count": self.watch_count,
            "extreme_count": self.extreme_count,
            "policy": {
                "mad_scale_factor": self.policy.mad_scale_factor,
                "extreme_z_gate": self.policy.extreme_z_gate,
                "watch_z_gate": self.policy.watch_z_gate,
                "o2_warn_pct": self.policy.o2_warn_pct,
                "o2_quarantine_pct": self.policy.o2_quarantine_pct,
                "min_ch4_co2_ratio": self.policy.min_ch4_co2_ratio,
            },
            "cells": [c.to_dict(include_decisions=include_decisions) for c in self.cell_adjudications],
        }
