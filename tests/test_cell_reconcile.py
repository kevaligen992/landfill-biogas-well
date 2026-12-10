"""Tests for cell_reconcile six-regime parity, linear memory probe, and fault replay."""

from __future__ import annotations

import unittest

from landfill_biogas_well.cell_reconcile import CellReconcileService
from landfill_biogas_well.well_cell_intake import CellSliceConfig, WellReading


class TestCellReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CellReconcileService()
        self.cfg = CellSliceConfig(cutoff_day=120, lookback_days=30)
        self.sample = list(self.svc.generate_synthetic_readings(16, cutoff_day=120))
        # Mix in an oxygen-spike well, a capped well, and a future reading.
        self.sample.extend(
            [
                WellReading(
                    cell_id="cell-north-01",
                    well_id="NW-INTRUSION",
                    sample_day=119,
                    sample_seq=901,
                    vacuum_kpa=-6.4,
                    ch4_pct=30.0,
                    co2_pct=26.0,
                    o2_pct=8.5,
                    leachate_head_m=1.9,
                    gas_flow_nm3h=44.0,
                    barometric_drop_kpa=3.2,
                    waste_age_years=5.0,
                ),
                WellReading(
                    cell_id="cell-south-02",
                    well_id="SW-CAPPED",
                    sample_day=119,
                    sample_seq=902,
                    vacuum_kpa=-0.2,
                    ch4_pct=15.0,
                    co2_pct=12.0,
                    o2_pct=14.0,
                    leachate_head_m=0.8,
                    gas_flow_nm3h=0.0,
                    is_capped=True,
                ),
                WellReading(
                    cell_id="cell-east-03",
                    well_id="EW-FUTURE",
                    sample_day=125,
                    sample_seq=903,
                    vacuum_kpa=-2.5,
                    ch4_pct=55.0,
                    co2_pct=38.0,
                    o2_pct=0.5,
                    leachate_head_m=2.0,
                    gas_flow_nm3h=62.0,
                ),
            ]
        )

    def test_six_regime_exact_parity(self) -> None:
        report = self.svc.verify_six_regimes(self.sample, self.cfg, micro_batch_size=3)
        self.assertTrue(report.all_matched)
        self.assertEqual(report.max_grad_scaled_diff, 0)
        self.assertLessEqual(report.max_weight_abs_diff, 1e-12)
        self.assertEqual(len(report.outcomes), 6)
        digests = {o.fold_digest for o in report.outcomes}
        self.assertEqual(len(digests), 1)

    def test_single_vs_multi_cell_regime_quarantine_consistency(self) -> None:
        single = self.svc.run_regime("single_item", self.sample, self.cfg)
        multi = self.svc.run_regime("multi_cell", self.sample, self.cfg)
        self.assertEqual(single.fold_digest, multi.fold_digest)
        self.assertEqual(single.quarantined_wells, 1)
        self.assertEqual(multi.quarantined_wells, 1)
        self.assertEqual(single.updated_weights, multi.updated_weights)

    def test_padded_regime_preserves_exact_weights(self) -> None:
        full = self.svc.run_regime("full_batch", self.sample, self.cfg)
        padded = self.svc.run_regime("padded", self.sample, self.cfg)
        self.assertEqual(full.fold_digest, padded.fold_digest)
        self.assertEqual(full.sum_grad_scaled, padded.sum_grad_scaled)
        self.assertEqual(full.updated_weights, padded.updated_weights)
        self.assertEqual(full.updated_bias, padded.updated_bias)

    def test_linear_memory_baseline_probe(self) -> None:
        probe = self.svc.probe_linear_memory(small_items=80, large_items=320, cutoff_day=120)
        self.assertTrue(probe.within_linear_bound)
        self.assertGreater(probe.large_peak_kb, 0.0)
        self.assertEqual(probe.expected_scale_factor, 4.0)

    def test_fault_replay_verifies_all_safety_invariants(self) -> None:
        replay = self.svc.run_fault_replay(self.sample, self.cfg)
        self.assertTrue(replay.all_checks_passed)
        self.assertTrue(replay.parity.all_matched)
        self.assertTrue(replay.stale_accumulator_blocked)
        self.assertTrue(replay.stale_guard_blocked)
        self.assertTrue(replay.stale_ledger_blocked)
        self.assertTrue(replay.idempotent_replay_verified)
        self.assertTrue(replay.late_retraction_exact_match)

    def test_empty_readings_parity_is_safe_and_matched(self) -> None:
        report = self.svc.verify_six_regimes([], self.cfg)
        self.assertTrue(report.all_matched)
        self.assertEqual(report.max_grad_scaled_diff, 0)
        self.assertEqual(report.outcomes[0].active_wells, 0)

    def test_probe_linear_memory_validates_bounds(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.probe_linear_memory(small_items=200, large_items=100)


if __name__ == "__main__":
    unittest.main()
