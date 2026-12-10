"""Tests for methane_grad_acc micro-batch clipping parity, decay schedule, and epoch fencing."""

from __future__ import annotations

import math
import unittest

from landfill_biogas_well.flare_shard_fold import (
    FIXED_SCALE,
    CellFoldState,
    FlareShardFoldService,
    ScaledVector,
    WellContribution,
)
from landfill_biogas_well.leachate_gas_norm import NormalizedWellVector
from landfill_biogas_well.methane_grad_acc import (
    GradAccConfig,
    MethaneGradAccService,
    StaleEpochError,
    YieldModelWeights,
)


def _norm_vec(idx: int, z0: float, z1: float, yld: float, age: float = 4.5) -> NormalizedWellVector:
    return NormalizedWellVector(
        cell_id="cell-north-01",
        well_id=f"NW-{idx:02d}",
        sample_day=120,
        sample_seq=idx,
        z_vacuum=z0,
        z_ch4_co2_ratio=z1,
        z_leachate_head=0.4 * idx,
        z_gas_flow=0.2 * idx,
        raw_ch4_co2_ratio=1.4,
        barometric_weight=0.9,
        waste_age_years=age,
        o2_pct=0.5,
        target_yield=yld,
    )


class TestMethaneGradAcc(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = FlareShardFoldService()
        self.config = GradAccConfig(base_learning_rate=0.05, l2_norm_cap=1.5)
        self.vectors = [
            _norm_vec(1, 2.2, 1.5, 65.0, age=3.5),
            _norm_vec(2, -1.8, 0.9, 12.0, age=5.0),
            _norm_vec(3, 1.4, -2.1, 70.0, age=6.0),
            _norm_vec(4, -0.9, -1.3, 18.0, age=4.0),
        ]

    def test_micro_vs_full_batch_gradient_clip_parity(self) -> None:
        init_w = YieldModelWeights()
        full_svc = MethaneGradAccService(config=self.config, initial_weights=init_w)
        full_fold = self.folder.fold_vectors(self.vectors, init_w.weight_tuple(), init_w.bias)
        full_acc = full_svc.begin_epoch(expected_epoch_version=0)
        full_svc.accumulate_fold(full_acc, full_fold)
        full_res = full_svc.finalize_epoch(full_acc)

        micro_svc = MethaneGradAccService(config=self.config, initial_weights=init_w)
        micro_acc = micro_svc.begin_epoch(expected_epoch_version=0)
        for vec in self.vectors:
            f_one = self.folder.fold_vectors([vec], init_w.weight_tuple(), init_w.bias)
            micro_svc.accumulate_fold(micro_acc, f_one)
        micro_res = micro_svc.finalize_epoch(micro_acc)

        self.assertTrue(full_res.was_clipped)
        self.assertTrue(micro_res.was_clipped)
        self.assertEqual(full_res.raw_grad, micro_res.raw_grad)
        self.assertEqual(full_res.clipped_grad, micro_res.clipped_grad)
        self.assertEqual(full_res.updated_weights, micro_res.updated_weights)

    def test_l2_norm_cap_bounds_gradient_magnitude(self) -> None:
        svc = MethaneGradAccService(config=GradAccConfig(l2_norm_cap=2.0))
        clipped, norm, did_clip = svc.clip_l2_norm((6.0, 8.0, 0.0, 0.0))
        self.assertTrue(did_clip)
        self.assertAlmostEqual(norm, 10.0, places=12)
        clipped_norm = math.sqrt(sum(c * c for c in clipped))
        self.assertAlmostEqual(clipped_norm, 2.0, places=12)

    def test_waste_age_decay_is_monotone_in_age_and_epoch(self) -> None:
        svc = MethaneGradAccService(config=self.config)
        young = svc.compute_waste_age_decay(mean_waste_age_years=2.0, epoch_index=0)
        old = svc.compute_waste_age_decay(mean_waste_age_years=14.0, epoch_index=0)
        later_ep = svc.compute_waste_age_decay(mean_waste_age_years=2.0, epoch_index=10)
        self.assertGreater(young, old)
        self.assertGreater(young, later_ep)

    def test_epoch_version_fencing_blocks_stale_begin_epoch(self) -> None:
        svc = MethaneGradAccService(initial_weights=YieldModelWeights(epoch_version=3, fence_generation=1))
        with self.assertRaises(StaleEpochError):
            svc.begin_epoch(expected_epoch_version=2)

    def test_rollback_invalidation_blocks_in_flight_accumulator(self) -> None:
        init_w = YieldModelWeights(epoch_version=1, fence_generation=0)
        svc = MethaneGradAccService(config=self.config, initial_weights=init_w)
        in_flight = svc.begin_epoch(expected_epoch_version=1)
        fold = self.folder.fold_vectors(self.vectors[:2], init_w.weight_tuple(), init_w.bias)
        svc.accumulate_fold(in_flight, fold)

        svc.invalidate_on_rollback(YieldModelWeights(epoch_version=0, fence_generation=1), 1)
        with self.assertRaises(StaleEpochError):
            svc.accumulate_fold(in_flight, fold)
        with self.assertRaises(StaleEpochError):
            svc.finalize_epoch(in_flight)

    def test_empty_fold_advances_epoch_without_mutating_weights(self) -> None:
        init_w = YieldModelWeights()
        svc = MethaneGradAccService(config=self.config, initial_weights=init_w)
        acc = svc.begin_epoch(expected_epoch_version=0)
        empty = CellFoldState(
            scope_id="empty",
            active_wells=0,
            total_weight_scaled=0,
            sum_features_scaled=ScaledVector.zero(),
            sum_grad_scaled=ScaledVector.zero(),
            sum_yield_scaled=0,
            sum_waste_age_scaled=0,
            fold_digest="empty",
            contributions=(),
        )
        svc.accumulate_fold(acc, empty)
        res = svc.finalize_epoch(acc)
        self.assertEqual(res.updated_weights.weight_tuple(), init_w.weight_tuple())
        self.assertEqual(res.updated_weights.epoch_version, 1)

    def test_sync_state_rejects_fence_downgrade_and_double_finalize(self) -> None:
        svc = MethaneGradAccService(initial_weights=YieldModelWeights(epoch_version=2, fence_generation=3))
        with self.assertRaises(StaleEpochError):
            svc.sync_state(YieldModelWeights(epoch_version=2, fence_generation=2), fence_generation=2)
        acc = svc.begin_epoch(expected_epoch_version=2)
        svc.finalize_epoch(acc)
        with self.assertRaises(StaleEpochError):
            svc.finalize_epoch(acc)


if __name__ == "__main__":
    unittest.main()
