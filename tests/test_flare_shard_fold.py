"""Tests for flare_shard_fold fixed-scale 10^10 integer folding and exact retraction."""

from __future__ import annotations

import random
import unittest

from landfill_biogas_well.flare_shard_fold import (
    FIXED_SCALE,
    FlareShardFoldService,
    ScaledVector,
)
from landfill_biogas_well.leachate_gas_norm import NormalizedWellVector


def _vec(cell: str, well: str, seq: int, z0: float, z1: float, yld: float) -> NormalizedWellVector:
    return NormalizedWellVector(
        cell_id=cell,
        well_id=well,
        sample_day=120,
        sample_seq=seq,
        z_vacuum=z0,
        z_ch4_co2_ratio=z1,
        z_leachate_head=0.25 * seq,
        z_gas_flow=-0.15 * seq,
        raw_ch4_co2_ratio=1.35,
        barometric_weight=0.85,
        waste_age_years=4.0 + 0.3 * seq,
        o2_pct=0.8,
        target_yield=yld,
    )


class TestFlareShardFold(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FlareShardFoldService(scale=FIXED_SCALE)
        self.weights = (0.85, 1.20, -0.45, 1.65)
        self.vectors = [
            _vec("cell-north", "NW-01", 1, -0.7, 0.5, 32.4),
            _vec("cell-north", "NW-02", 2, 0.3, -0.2, 29.8),
            _vec("cell-south", "SW-01", 3, 1.1, 0.9, 35.1),
            _vec("cell-south", "SW-02", 4, -0.4, -0.8, 27.6),
            _vec("cell-east", "EW-01", 5, 0.6, 0.1, 31.2),
        ]

    def test_quantize_roundtrip_fixed_scale_1e10(self) -> None:
        q = self.svc.quantize_scalar(1.2345678901)
        self.assertEqual(q, 12_345_678_901)
        self.assertAlmostEqual(self.svc.dequantize_scalar(q), 1.2345678901, places=10)

    def test_order_invariance_across_shuffles(self) -> None:
        base = self.svc.fold_vectors(self.vectors, self.weights, base_bias=28.0)
        rng = random.Random(123)
        for _ in range(8):
            shuffled = list(self.vectors)
            rng.shuffle(shuffled)
            other = self.svc.fold_vectors(shuffled, self.weights, base_bias=28.0)
            self.assertEqual(other.fold_digest, base.fold_digest)
            self.assertEqual(other.sum_grad_scaled, base.sum_grad_scaled)
            self.assertEqual(other.total_weight_scaled, base.total_weight_scaled)

    def test_shard_partition_merge_exact_parity(self) -> None:
        full = self.svc.fold_vectors(self.vectors, self.weights, base_bias=28.0)
        part_a = self.svc.fold_vectors(self.vectors[:2], self.weights, base_bias=28.0, scope_id="a")
        part_b = self.svc.fold_vectors(self.vectors[2:4], self.weights, base_bias=28.0, scope_id="b")
        part_c = self.svc.fold_vectors(self.vectors[4:], self.weights, base_bias=28.0, scope_id="c")
        merged = self.svc.merge_states([part_c, part_a, part_b], scope_id="merged")
        self.assertEqual(merged.fold_digest, full.fold_digest)
        self.assertEqual(merged.sum_grad_scaled, full.sum_grad_scaled)
        self.assertEqual(merged.sum_features_scaled, full.sum_features_scaled)
        self.assertEqual(merged.sum_yield_scaled, full.sum_yield_scaled)

    def test_zero_attenuation_wells_contribute_zero(self) -> None:
        att = {self.vectors[2].well_token(): 0.0}
        folded_masked = self.svc.fold_vectors(
            self.vectors,
            self.weights,
            base_bias=28.0,
            attenuation_by_token=att,
        )
        without = [v for i, v in enumerate(self.vectors) if i != 2]
        folded_without = self.svc.fold_vectors(without, self.weights, base_bias=28.0)
        self.assertEqual(folded_masked.fold_digest, folded_without.fold_digest)
        self.assertEqual(folded_masked.active_wells, 4)

    def test_exact_late_well_retraction_zero_drift(self) -> None:
        full = self.svc.fold_vectors(self.vectors, self.weights, base_bias=28.0)
        retract_tok = self.vectors[1].well_token()
        after, delta = self.svc.retract_well_tokens(full, [retract_tok])

        direct = self.svc.fold_vectors(
            [v for v in self.vectors if v.well_token() != retract_tok],
            self.weights,
            base_bias=28.0,
        )
        self.assertEqual(delta.removed_wells, 1)
        self.assertEqual(after.fold_digest, direct.fold_digest)
        self.assertEqual(after.sum_grad_scaled, direct.sum_grad_scaled)
        self.assertEqual(after.sum_features_scaled, direct.sum_features_scaled)
        self.assertEqual(after.total_weight_scaled, direct.total_weight_scaled)

    def test_duplicate_shard_replay_deduplicated_by_canonical_key(self) -> None:
        part_1 = self.svc.fold_vectors(self.vectors[:3], self.weights, base_bias=28.0)
        part_overlap = self.svc.fold_vectors(self.vectors[2:], self.weights, base_bias=28.0)
        merged = self.svc.merge_states([part_1, part_overlap])
        full = self.svc.fold_vectors(self.vectors, self.weights, base_bias=28.0)
        self.assertEqual(merged.fold_digest, full.fold_digest)
        self.assertEqual(merged.active_wells, 5)

    def test_scaled_vector_arithmetic_and_nonfinite_rejection(self) -> None:
        a = ScaledVector(10, -20, 30, 40)
        b = ScaledVector(5, 20, -10, 60)
        self.assertEqual(a.add(b), ScaledVector(15, 0, 20, 100))
        self.assertEqual(a.add(b).sub(b), a)
        with self.assertRaises(ValueError):
            self.svc.quantize_scalar(float("nan"))


if __name__ == "__main__":
    unittest.main()
