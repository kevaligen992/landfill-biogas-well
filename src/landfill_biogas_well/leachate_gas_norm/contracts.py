"""Data contracts for shifted moment statistics and normalized gas-well vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NormPolicy:
    """Numerical bounds and weighting parameters for well channel normalization."""

    variance_floor: float = 1e-12
    ratio_denominator_floor: float = 1e-6
    z_clip_limit: float = 12.0
    barometric_scale: float = 0.35
    default_reference_mean: float = 0.0
    default_reference_std: float = 1.0


@dataclass(frozen=True)
class ChannelMoments:
    """Shift-anchored centered first and second moments for one telemetry channel."""

    channel: str
    count: int
    anchor: float
    shifted_mean: float
    m2: float
    is_degenerate: bool = False

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.anchor + self.shifted_mean

    @property
    def variance(self) -> float:
        if self.count <= 1:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def std(self) -> float:
        var = self.variance
        return var ** 0.5 if var > 0.0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "count": self.count,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "is_degenerate": self.is_degenerate,
        }


@dataclass(frozen=True)
class CellNormSummary:
    """Collection of channel moments across a landfill cell or epoch slice."""

    cell_scope: str
    sample_count: int
    vacuum: ChannelMoments
    ch4_co2_ratio: ChannelMoments
    leachate_head: ChannelMoments
    gas_flow: ChannelMoments
    is_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_scope": self.cell_scope,
            "sample_count": self.sample_count,
            "is_empty": self.is_empty,
            "vacuum": self.vacuum.to_dict(),
            "ch4_co2_ratio": self.ch4_co2_ratio.to_dict(),
            "leachate_head": self.leachate_head.to_dict(),
            "gas_flow": self.gas_flow.to_dict(),
        }


@dataclass(frozen=True)
class NormalizedWellVector:
    """Normalized feature representation for one active vertical gas well."""

    cell_id: str
    well_id: str
    sample_day: int
    sample_seq: int
    z_vacuum: float
    z_ch4_co2_ratio: float
    z_leachate_head: float
    z_gas_flow: float
    raw_ch4_co2_ratio: float
    barometric_weight: float
    waste_age_years: float
    o2_pct: float
    target_yield: float

    def canonical_key(self) -> tuple[str, str, int, int]:
        return (self.cell_id, self.well_id, self.sample_day, self.sample_seq)

    def well_token(self) -> str:
        return f"{self.cell_id}:{self.well_id}:d{self.sample_day}:s{self.sample_seq}"

    def feature_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.z_vacuum,
            self.z_ch4_co2_ratio,
            self.z_leachate_head,
            self.z_gas_flow,
        )
