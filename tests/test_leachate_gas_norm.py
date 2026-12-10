"""Tests for leachate_gas_norm shifted moments, zero-variance guard, and barometric weights."""

from __future__ import annotations

import math
import unittest

from landfill_biogas_well.leachate_gas_norm import (
    LeachateGasNormService,
    NormPolicy,
)
from landfill_biogas_well.well_cell_intake import (
    CellSliceConfig,
    WellCellIntakeService,
    WellReading,
)


def _reading(idx: int, vac: float, ch4: float, co2: float, head: float, baro: float = 1.0) -> WellReading:
    return WellReading(
        cell_id="cell-north-01",
        well_id=f"NW-{idx:02d}",
        sample_day=120,
        sample_seq=idx,
        vacuum_kpa=vac,
        ch4_pct=ch4,
        co2_pct=co2,
        o2_pct=0.6,
        leachate_head_m=head,
        gas_flow_nm3h=50.0 + idx,
        barometric_drop_kpa=baro,
        waste_age_years=4.0,
    )


class TestLeachateGasNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = WellCellIntakeService()
        self.svc = LeachateGasNormService(NormPolicy())

    def test_high_offset_shift_invariance_and_zero_variance(self) -> None:
        base_vals = [1.0, 2.0, 3.0, 4.0]
        shifted_vals = [1e9 + v for v in base_vals]
        m_base = self.svc.compute_channel_moments("vacuum_kpa", base_vals)
        m_shift = self.svc.compute_channel_moments("vacuum_kpa", shifted_vals)
        self.assertAlmostEqual(m_base.variance, 1.25, places=12)
        self.assertAlmostEqual(m_shift.variance, 1.25, places=12)
        self.assertAlmostEqual(m_shift.mean - 1e9, m_base.mean, places=9)

        const_m = self.svc.compute_channel_moments("vacuum_kpa", [5.0, 5.0, 5.0])
        self.assertTrue(const_m.is_degenerate)
        self.assertEqual(const_m.variance, 0.0)

    def test_empty_cell_guard_returns_finite_empty_summary(self) -> None:
        empty_slice = self.intake.slice_window([], CellSliceConfig(cutoff_day=120))
        vectors, summary = self.svc.normalize_slice(empty_slice)
        self.assertEqual(vectors, ())
        self.assertTrue(summary.is_empty)
        self.assertTrue(summary.vacuum.is_degenerate)
        self.assertEqual(summary.vacuum.mean, 0.0)

    def test_parallel_moment_merge_matches_full_summary(self) -> None:
        readings = [
            _reading(1, -2.1, 52.0, 38.0, 1.5),
            _reading(2, -2.8, 54.5, 37.2, 2.1),
            _reading(3, -3.4, 50.1, 40.3, 2.7),
            _reading(4, -2.5, 55.8, 36.9, 1.9),
            _reading(5, -3.0, 53.3, 39.1, 2.4),
        ]
        full = self.svc.summarize_readings(readings, cell_scope="full")
        left = self.svc.summarize_readings(readings[:2], cell_scope="left")
        right = self.svc.summarize_readings(readings[2:], cell_scope="right")
        merged = self.svc.merge_summaries(left, right, cell_scope="merged")

        self.assertEqual(merged.sample_count, full.sample_count)
        self.assertAlmostEqual(merged.vacuum.mean, full.vacuum.mean, places=12)
        self.assertAlmostEqual(merged.vacuum.variance, full.vacuum.variance, places=12)
        self.assertAlmostEqual(merged.ch4_co2_ratio.variance, full.ch4_co2_ratio.variance, places=12)
        self.assertAlmostEqual(merged.leachate_head.variance, full.leachate_head.variance, places=12)

    def test_extreme_barometric_drop_confidence_no_overflow_or_nan(self) -> None:
        weights = self.svc.compute_barometric_confidence([0.0, 5.0, 800.0, -900.0, 1e4])
        self.assertEqual(len(weights), 5)
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)

    def test_zero_co2_ratio_is_bounded_and_finite(self) -> None:
        ratio = self.svc.safe_ch4_co2_ratio(55.0, 0.0)
        self.assertTrue(math.isfinite(ratio))
        self.assertEqual(ratio, 100.0)

    def test_constant_channel_normalizes_to_zero_without_nan(self) -> None:
        readings = [
            _reading(1, -2.5, 52.0, 38.0, 2.0, baro=2.0),
            _reading(2, -2.5, 52.0, 38.0, 2.0, baro=2.0),
            _reading(3, -2.5, 52.0, 38.0, 2.0, baro=2.0),
        ]
        sliced = self.intake.slice_window(readings, CellSliceConfig(cutoff_day=120))
        vectors, summary = self.svc.normalize_slice(sliced)
        self.assertTrue(summary.vacuum.is_degenerate)
        for vec in vectors:
            self.assertEqual(vec.z_vacuum, 0.0)
            self.assertEqual(vec.z_leachate_head, 0.0)
            self.assertTrue(all(math.isfinite(x) for x in vec.feature_tuple()))

    def test_reference_summary_normalizes_subbatches_identically(self) -> None:
        readings = [
            _reading(1, -2.1, 52.0, 38.0, 1.5, baro=1.2),
            _reading(2, -2.9, 55.0, 37.0, 2.3, baro=3.5),
            _reading(3, -3.3, 49.0, 41.0, 2.8, baro=2.1),
            _reading(4, -2.4, 54.0, 39.0, 1.8, baro=0.9),
        ]
        full_slice = self.intake.slice_window(readings, CellSliceConfig(cutoff_day=120))
        full_vecs, ref = self.svc.normalize_slice(full_slice)
        part_a = self.intake.slice_window(readings[:2], CellSliceConfig(cutoff_day=120))
        part_b = self.intake.slice_window(readings[2:], CellSliceConfig(cutoff_day=120))
        vecs_a, _ = self.svc.normalize_slice(part_a, reference=ref)
        vecs_b, _ = self.svc.normalize_slice(part_b, reference=ref)
        self.assertEqual(vecs_a + vecs_b, full_vecs)


if __name__ == "__main__":
    unittest.main()
