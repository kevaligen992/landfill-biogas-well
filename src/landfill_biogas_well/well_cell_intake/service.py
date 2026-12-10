"""Causal slicing, mask isolation, and canonical ordering for gas-well telemetry."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .contracts import CellSliceConfig, IntakeSlice, MaskAudit, WellReading


class WellCellIntakeService:
    """Enforces causal day cutoffs, mask isolation, and deterministic well ordering."""

    def __init__(self, default_lookback_days: int = 30) -> None:
        if default_lookback_days < 0:
            raise ValueError("default_lookback_days must be non-negative")
        self._default_lookback_days = default_lookback_days

    def parse_reading(self, payload: dict[str, Any]) -> WellReading:
        """Convert a JSON dictionary into a validated WellReading record."""
        cell_id = str(payload.get("cell_id", "")).strip()
        well_id = str(payload.get("well_id", "")).strip()
        if not cell_id or not well_id:
            raise ValueError("cell_id and well_id are required")
        return WellReading(
            cell_id=cell_id,
            well_id=well_id,
            sample_day=int(payload["sample_day"]),
            sample_seq=int(payload.get("sample_seq", 0)),
            vacuum_kpa=float(payload["vacuum_kpa"]),
            ch4_pct=float(payload["ch4_pct"]),
            co2_pct=float(payload["co2_pct"]),
            o2_pct=float(payload["o2_pct"]),
            leachate_head_m=float(payload["leachate_head_m"]),
            gas_flow_nm3h=float(payload["gas_flow_nm3h"]),
            barometric_drop_kpa=float(payload.get("barometric_drop_kpa", 0.0)),
            waste_age_years=float(payload.get("waste_age_years", 4.0)),
            is_capped=bool(payload.get("is_capped", False)),
            is_padding=bool(payload.get("is_padding", False)),
            sentinel_code=int(payload.get("sentinel_code", 0)),
        )

    def parse_many(self, payloads: Iterable[dict[str, Any]]) -> tuple[WellReading, ...]:
        """Parse a sequence of raw telemetry dictionaries."""
        return tuple(self.parse_reading(item) for item in payloads)

    def _is_finite_reading(self, reading: WellReading) -> bool:
        numeric_fields = (
            reading.vacuum_kpa,
            reading.ch4_pct,
            reading.co2_pct,
            reading.o2_pct,
            reading.leachate_head_m,
            reading.gas_flow_nm3h,
            reading.barometric_drop_kpa,
            reading.waste_age_years,
        )
        return all(math.isfinite(val) for val in numeric_fields)

    def _within_physical_bounds(self, reading: WellReading, cfg: CellSliceConfig) -> bool:
        if reading.gas_flow_nm3h < cfg.min_flow_nm3h:
            return False
        if reading.leachate_head_m < 0.0 or reading.leachate_head_m > cfg.max_leachate_head_m:
            return False
        if reading.waste_age_years < 0.0:
            return False
        return True

    def slice_window(
        self,
        raw_readings: Sequence[WellReading],
        config: CellSliceConfig,
    ) -> IntakeSlice:
        """Apply causal day cutoff, mask isolation, deduplication, and canonical sorting."""
        min_day = config.cutoff_day - max(0, config.lookback_days)
        allowed_set = set(config.allowed_cells) if config.allowed_cells else None
        sentinel_set = set(config.sentinel_codes)

        future_excluded = 0
        expired_excluded = 0
        capped_excluded = 0
        padding_excluded = 0
        sentinel_excluded = 0
        nonfinite_excluded = 0
        cell_filtered = 0
        duplicate_excluded = 0

        mask_flags: list[bool] = []
        candidates: list[WellReading] = []
        seen_keys: set[tuple[str, str, int, int]] = set()

        # First evaluate row-level causal and mask eligibility in original arrival order
        # while tracking deduplication canonically via canonical_key().
        indexed = list(enumerate(raw_readings))
        # Sort by canonical key for duplicate tie-breaking independence from arrival order.
        canonical_order = sorted(indexed, key=lambda pair: (pair[1].canonical_key(), pair[0]))
        accepted_indices: set[int] = set()

        for orig_idx, item in canonical_order:
            if item.is_padding:
                padding_excluded += 1
                continue
            if item.is_capped:
                capped_excluded += 1
                continue
            if item.sentinel_code in sentinel_set:
                sentinel_excluded += 1
                continue
            if allowed_set is not None and item.cell_id not in allowed_set:
                cell_filtered += 1
                continue
            if item.sample_day > config.cutoff_day:
                future_excluded += 1
                continue
            if item.sample_day < min_day:
                expired_excluded += 1
                continue
            if not self._is_finite_reading(item) or not self._within_physical_bounds(item, config):
                nonfinite_excluded += 1
                continue
            key = item.canonical_key()
            if key in seen_keys:
                duplicate_excluded += 1
                continue
            seen_keys.add(key)
            accepted_indices.add(orig_idx)
            candidates.append(item)

        for idx in range(len(raw_readings)):
            mask_flags.append(idx in accepted_indices)

        candidates.sort(key=lambda r: r.canonical_key())

        cell_index_mut: dict[str, list[int]] = {}
        for pos, reading in enumerate(candidates):
            cell_index_mut.setdefault(reading.cell_id, []).append(pos)
        cell_index = {cid: tuple(indices) for cid, indices in sorted(cell_index_mut.items())}

        audit = MaskAudit(
            total_received=len(raw_readings),
            active_count=len(candidates),
            future_excluded=future_excluded,
            expired_excluded=expired_excluded,
            capped_excluded=capped_excluded,
            padding_excluded=padding_excluded,
            sentinel_excluded=sentinel_excluded,
            nonfinite_excluded=nonfinite_excluded,
            cell_filtered=cell_filtered,
            duplicate_excluded=duplicate_excluded,
        )
        return IntakeSlice(
            cutoff_day=config.cutoff_day,
            readings=tuple(candidates),
            mask_flags=tuple(mask_flags),
            audit=audit,
            cell_index=cell_index,
        )

    def partition_by_cell(self, intake: IntakeSlice) -> dict[str, tuple[WellReading, ...]]:
        """Group canonically ordered active readings by landfill cell identifier."""
        grouped: dict[str, tuple[WellReading, ...]] = {}
        for cell_id, positions in intake.cell_index.items():
            grouped[cell_id] = tuple(intake.readings[i] for i in positions)
        return grouped

    def build_micro_batches(
        self,
        intake: IntakeSlice,
        micro_batch_size: int,
    ) -> list[tuple[WellReading, ...]]:
        """Split an IntakeSlice into contiguous micro-batches without altering order."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        items = intake.readings
        if not items:
            return []
        return [
            items[start : start + micro_batch_size]
            for start in range(0, len(items), micro_batch_size)
        ]

    def inject_padding_records(
        self,
        readings: Sequence[WellReading],
        pad_count: int,
        cutoff_day: int,
    ) -> tuple[WellReading, ...]:
        """Append masked padding and capped-well placeholders for invariance probing."""
        padded = list(readings)
        for idx in range(pad_count):
            is_cap = idx % 2 == 1
            padded.append(
                WellReading(
                    cell_id="cell-pad-00",
                    well_id=f"PAD-{idx:03d}",
                    sample_day=cutoff_day,
                    sample_seq=9000 + idx,
                    vacuum_kpa=-99.0 if is_cap else 0.0,
                    ch4_pct=99.0 if is_cap else 0.0,
                    co2_pct=1.0,
                    o2_pct=20.9 if is_cap else 0.0,
                    leachate_head_m=45.0 if is_cap else 0.0,
                    gas_flow_nm3h=999.0 if is_cap else 0.0,
                    barometric_drop_kpa=50.0,
                    waste_age_years=15.0,
                    is_capped=is_cap,
                    is_padding=not is_cap,
                )
            )
        return tuple(padded)

    def summarize_cells(self, intake: IntakeSlice) -> dict[str, dict[str, Any]]:
        """Produce per-cell telemetry counts and sampling day spans."""
        summary: dict[str, dict[str, Any]] = {}
        for cell_id, group in self.partition_by_cell(intake).items():
            days = [r.sample_day for r in group]
            summary[cell_id] = {
                "active_wells": len(group),
                "min_day": min(days),
                "max_day": max(days),
                "mean_flow_nm3h": round(sum(r.gas_flow_nm3h for r in group) / len(group), 6),
            }
        return summary
