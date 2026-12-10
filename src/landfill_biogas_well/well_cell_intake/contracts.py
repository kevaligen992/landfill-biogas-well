"""Data contracts for vertical gas-well telemetry slicing and mask auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class WellReading:
    """Single telemetry reading from a vertical landfill gas extraction well."""

    cell_id: str
    well_id: str
    sample_day: int
    sample_seq: int
    vacuum_kpa: float
    ch4_pct: float
    co2_pct: float
    o2_pct: float
    leachate_head_m: float
    gas_flow_nm3h: float
    barometric_drop_kpa: float = 0.0
    waste_age_years: float = 4.0
    is_capped: bool = False
    is_padding: bool = False
    sentinel_code: int = 0

    def canonical_key(self) -> tuple[str, str, int, int]:
        return (self.cell_id, self.well_id, self.sample_day, self.sample_seq)

    def well_token(self) -> str:
        return f"{self.cell_id}:{self.well_id}:d{self.sample_day}:s{self.sample_seq}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id, "well_id": self.well_id, "sample_day": self.sample_day,
            "sample_seq": self.sample_seq, "vacuum_kpa": self.vacuum_kpa, "ch4_pct": self.ch4_pct,
            "co2_pct": self.co2_pct, "o2_pct": self.o2_pct, "leachate_head_m": self.leachate_head_m,
            "gas_flow_nm3h": self.gas_flow_nm3h, "barometric_drop_kpa": self.barometric_drop_kpa,
            "waste_age_years": self.waste_age_years, "is_capped": self.is_capped,
            "is_padding": self.is_padding, "sentinel_code": self.sentinel_code,
        }


@dataclass(frozen=True)
class CellSliceConfig:
    """Window and masking configuration for well telemetry intake."""

    cutoff_day: int
    lookback_days: int = 30
    allowed_cells: tuple[str, ...] = ()
    sentinel_codes: tuple[int, ...] = (-999, -1)
    min_flow_nm3h: float = 0.0
    max_leachate_head_m: float = 60.0


@dataclass(frozen=True)
class MaskAudit:
    """Counts of excluded telemetry rows by cause."""

    total_received: int
    active_count: int
    future_excluded: int
    expired_excluded: int
    capped_excluded: int
    padding_excluded: int
    sentinel_excluded: int
    nonfinite_excluded: int
    cell_filtered: int
    duplicate_excluded: int

    def excluded_total(self) -> int:
        return self.total_received - self.active_count

    def to_dict(self) -> dict[str, int]:
        return {
            "total_received": self.total_received, "active_count": self.active_count,
            "future_excluded": self.future_excluded, "expired_excluded": self.expired_excluded,
            "capped_excluded": self.capped_excluded, "padding_excluded": self.padding_excluded,
            "sentinel_excluded": self.sentinel_excluded, "nonfinite_excluded": self.nonfinite_excluded,
            "cell_filtered": self.cell_filtered, "duplicate_excluded": self.duplicate_excluded,
        }


@dataclass(frozen=True)
class IntakeSlice:
    """Canonically ordered active well readings plus mask audit summary."""

    cutoff_day: int
    readings: tuple[WellReading, ...]
    mask_flags: tuple[bool, ...]
    audit: MaskAudit
    cell_index: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def active_count(self) -> int:
        return len(self.readings)
