"""Tests for intrusion_guard oxygen-spike quarantine, attenuation, and extreme hazard weights."""

from __future__ import annotations

import math
import unittest

from landfill_biogas_well.intrusion_guard import (
    GuardFenceError,
    IntrusionGuardService,
    IntrusionPolicy,
)
from landfill_biogas_well.leachate_gas_norm import NormalizedWellVector


def _well(well_id: str, o2: float, ratio: float = 1.4, z_vac: float = 0.3, seq: int = 1) -> NormalizedWellVector:
    return NormalizedWellVector(
        cell_id="cell-north-01",
        well_id=well_id,
        sample_day=120,
        sample_seq=seq,
        z_vacuum=z_vac,
        z_ch4_co2_ratio=0.1,
        z_leachate_head=0.2,
        z_gas_flow=0.0,
        raw_ch4_co2_ratio=ratio,
        barometric_weight=0.9,
        waste_age_years=4.5,
        o2_pct=o2,
        target_yield=30.0,
    )


class TestIntrusionGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = IntrusionGuardService(IntrusionPolicy(), epoch_version=0, fence_generation=0)

    def test_air_intrusion_quarantine_and_attenuation(self) -> None:
        nominal = _well("NW-NOM", o2=0.7, ratio=1.45, seq=1)
        borderline = _well("NW-ATT", o2=3.1, ratio=1.20, seq=2)
        spike = _well("NW-SPIKE", o2=8.8, ratio=0.90, seq=3)

        decision = self.svc.evaluate_batch([nominal, borderline, spike], epoch_version=0, fence_generation=0)
        self.assertEqual(decision.accepted_count, 1)
        self.assertEqual(decision.attenuated_count, 1)
        self.assertEqual(decision.quarantined_count, 1)
        self.assertEqual(decision.attenuation_by_token[nominal.well_token()], 1.0)
        self.assertGreater(decision.attenuation_by_token[borderline.well_token()], 0.0)
        self.assertLess(decision.attenuation_by_token[borderline.well_token()], 1.0)
        self.assertEqual(decision.attenuation_by_token[spike.well_token()], 0.0)
        self.assertEqual(len(decision.quarantine_holds), 1)
        self.assertEqual(decision.quarantine_holds[0].well_id, "NW-SPIKE")

    def test_extreme_hazard_weights_no_overflow_underflow(self) -> None:
        high = self.svc.normalize_hazard_weights([950.0, 949.0, -900.0, 0.0])
        low = self.svc.normalize_hazard_weights([-1000.0, -1001.0, -1200.0])
        for dist in (high, low):
            self.assertTrue(all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in dist))
            self.assertAlmostEqual(sum(dist), 1.0, places=12)
        self.assertGreater(high[0], high[1])
        self.assertGreater(low[0], low[1])

    def test_ch4_co2_collapse_with_elevated_o2_triggers_quarantine(self) -> None:
        collapsed = _well("NW-COL", o2=2.6, ratio=0.30, seq=1)
        score = self.svc.score_single_well(collapsed)
        self.assertEqual(score.status, "quarantined")
        self.assertEqual(score.attenuation_weight, 0.0)
        self.assertIn("ch4_co2_collapse", score.reason)

    def test_stale_epoch_and_fence_rejected(self) -> None:
        self.svc.sync_fence(epoch_version=2, fence_generation=3)
        well = _well("NW-01", o2=0.5)
        with self.assertRaises(GuardFenceError):
            self.svc.evaluate_batch([well], epoch_version=1, fence_generation=3)
        with self.assertRaises(GuardFenceError):
            self.svc.evaluate_batch([well], epoch_version=2, fence_generation=2)
        with self.assertRaises(GuardFenceError):
            self.svc.sync_fence(epoch_version=2, fence_generation=1)

    def test_attenuation_weight_is_batch_composition_invariant(self) -> None:
        w1 = _well("NW-1", o2=2.8, ratio=1.1, seq=1)
        w2 = _well("NW-2", o2=0.6, ratio=1.5, seq=2)
        w3 = _well("NW-3", o2=7.5, ratio=0.8, seq=3)

        single = self.svc.evaluate_batch([w1])
        batch = self.svc.evaluate_batch([w3, w1, w2])
        self.assertEqual(
            single.attenuation_by_token[w1.well_token()],
            batch.attenuation_by_token[w1.well_token()],
        )

    def test_extreme_vacuum_z_attenuates_well(self) -> None:
        high_vac = _well("NW-VAC", o2=0.8, ratio=1.4, z_vac=-6.5, seq=1)
        score = self.svc.score_single_well(high_vac)
        self.assertEqual(score.status, "attenuated")
        self.assertLess(score.attenuation_weight, 1.0)
        self.assertGreater(score.attenuation_weight, 0.0)

    def test_empty_and_nonfinite_hazard_logits_handled_safely(self) -> None:
        self.assertEqual(self.svc.normalize_hazard_weights(()), ())
        cleaned = self.svc.normalize_hazard_weights([math.nan, math.inf, -math.inf, 1.0])
        self.assertEqual(len(cleaned), 4)
        self.assertTrue(all(math.isfinite(x) for x in cleaned))
        self.assertAlmostEqual(sum(cleaned), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
