"""Tests for well_cell_intake causal cutoff, mask isolation, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from landfill_biogas_well.well_cell_intake import (
    CellSliceConfig,
    WellCellIntakeService,
    WellReading,
)


def _make_reading(
    cell_id: str = "cell-north-01",
    well_id: str = "NW-01",
    sample_day: int = 120,
    sample_seq: int = 1,
    vacuum_kpa: float = -2.5,
    ch4_pct: float = 54.0,
    co2_pct: float = 38.0,
    o2_pct: float = 0.6,
    leachate_head_m: float = 2.0,
    gas_flow_nm3h: float = 60.0,
    is_capped: bool = False,
    is_padding: bool = False,
    sentinel_code: int = 0,
) -> WellReading:
    return WellReading(
        cell_id=cell_id,
        well_id=well_id,
        sample_day=sample_day,
        sample_seq=sample_seq,
        vacuum_kpa=vacuum_kpa,
        ch4_pct=ch4_pct,
        co2_pct=co2_pct,
        o2_pct=o2_pct,
        leachate_head_m=leachate_head_m,
        gas_flow_nm3h=gas_flow_nm3h,
        is_capped=is_capped,
        is_padding=is_padding,
        sentinel_code=sentinel_code,
    )


class TestWellCellIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WellCellIntakeService()

    def test_causal_cutoff_rejects_future_readings(self) -> None:
        rows = [
            _make_reading(well_id="NW-01", sample_day=118, sample_seq=1),
            _make_reading(well_id="NW-02", sample_day=120, sample_seq=2),
            _make_reading(well_id="NW-03", sample_day=121, sample_seq=3),
            _make_reading(well_id="NW-04", sample_day=80, sample_seq=4),
        ]
        sliced = self.svc.slice_window(rows, CellSliceConfig(cutoff_day=120, lookback_days=10))
        self.assertEqual([r.well_id for r in sliced.readings], ["NW-01", "NW-02"])
        self.assertEqual(sliced.audit.future_excluded, 1)
        self.assertEqual(sliced.audit.expired_excluded, 1)
        self.assertEqual(sliced.audit.active_count, 2)

    def test_capped_and_padding_wells_zero_contribution(self) -> None:
        active = _make_reading(well_id="NW-01", sample_day=119, sample_seq=1)
        capped = _make_reading(well_id="NW-02", sample_day=119, sample_seq=2, is_capped=True)
        padded = _make_reading(well_id="NW-03", sample_day=119, sample_seq=3, is_padding=True)
        sentinel = _make_reading(well_id="NW-04", sample_day=119, sample_seq=4, sentinel_code=-999)

        sliced = self.svc.slice_window([active, capped, padded, sentinel], CellSliceConfig(cutoff_day=120))
        self.assertEqual(sliced.active_count, 1)
        self.assertEqual(sliced.readings[0].well_id, "NW-01")
        self.assertEqual(sliced.mask_flags, (True, False, False, False))
        self.assertEqual(sliced.audit.capped_excluded, 1)
        self.assertEqual(sliced.audit.padding_excluded, 1)
        self.assertEqual(sliced.audit.sentinel_excluded, 1)

    def test_canonical_ordering_is_arrival_order_invariant(self) -> None:
        r1 = _make_reading(cell_id="cell-b", well_id="W-02", sample_day=119, sample_seq=2)
        r2 = _make_reading(cell_id="cell-a", well_id="W-01", sample_day=118, sample_seq=1)
        r3 = _make_reading(cell_id="cell-a", well_id="W-02", sample_day=120, sample_seq=3)

        s_fwd = self.svc.slice_window([r1, r2, r3], CellSliceConfig(cutoff_day=120))
        s_rev = self.svc.slice_window([r3, r1, r2], CellSliceConfig(cutoff_day=120))
        self.assertEqual(s_fwd.readings, s_rev.readings)
        self.assertEqual([r.canonical_key() for r in s_fwd.readings], sorted(r.canonical_key() for r in (r1, r2, r3)))

    def test_nonfinite_and_out_of_bounds_rows_excluded(self) -> None:
        rows = [
            _make_reading(well_id="NW-OK", sample_seq=1),
            _make_reading(well_id="NW-NAN", sample_seq=2, vacuum_kpa=math.nan),
            _make_reading(well_id="NW-INF", sample_seq=3, gas_flow_nm3h=math.inf),
            _make_reading(well_id="NW-NEGHEAD", sample_seq=4, leachate_head_m=-1.2),
        ]
        sliced = self.svc.slice_window(rows, CellSliceConfig(cutoff_day=120))
        self.assertEqual(sliced.active_count, 1)
        self.assertEqual(sliced.audit.nonfinite_excluded, 3)

    def test_duplicate_canonical_keys_deduplicated(self) -> None:
        first = _make_reading(well_id="NW-01", sample_day=119, sample_seq=1, ch4_pct=52.0)
        dup = _make_reading(well_id="NW-01", sample_day=119, sample_seq=1, ch4_pct=52.0)
        sliced = self.svc.slice_window([first, dup], CellSliceConfig(cutoff_day=120))
        self.assertEqual(sliced.active_count, 1)
        self.assertEqual(sliced.audit.duplicate_excluded, 1)

    def test_partition_by_cell_and_micro_batches(self) -> None:
        rows = [
            _make_reading(cell_id="cell-north", well_id="N-1", sample_seq=1),
            _make_reading(cell_id="cell-south", well_id="S-1", sample_seq=2),
            _make_reading(cell_id="cell-north", well_id="N-2", sample_seq=3),
            _make_reading(cell_id="cell-south", well_id="S-2", sample_seq=4),
            _make_reading(cell_id="cell-north", well_id="N-3", sample_seq=5),
        ]
        sliced = self.svc.slice_window(rows, CellSliceConfig(cutoff_day=120))
        grouped = self.svc.partition_by_cell(sliced)
        self.assertEqual(len(grouped["cell-north"]), 3)
        self.assertEqual(len(grouped["cell-south"]), 2)
        batches = self.svc.build_micro_batches(sliced, 2)
        self.assertEqual([len(b) for b in batches], [2, 2, 1])

    def test_parse_reading_and_padding_injection(self) -> None:
        raw = {
            "cell_id": "cell-east",
            "well_id": "EW-09",
            "sample_day": 115,
            "sample_seq": 7,
            "vacuum_kpa": -3.2,
            "ch4_pct": 51.0,
            "co2_pct": 39.0,
            "o2_pct": 0.9,
            "leachate_head_m": 2.4,
            "gas_flow_nm3h": 55.0,
        }
        parsed = self.svc.parse_reading(raw)
        padded = self.svc.inject_padding_records([parsed], pad_count=6, cutoff_day=120)
        sliced = self.svc.slice_window(padded, CellSliceConfig(cutoff_day=120))
        self.assertEqual(sliced.active_count, 1)
        self.assertEqual(sliced.audit.excluded_total(), 6)
        summary = self.svc.summarize_cells(sliced)
        self.assertEqual(summary["cell-east"]["active_wells"], 1)


if __name__ == "__main__":
    unittest.main()
