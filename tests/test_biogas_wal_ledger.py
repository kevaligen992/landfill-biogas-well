"""Tests for biogas_wal_ledger SQLite WAL optimistic locking, idempotency, retraction, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from landfill_biogas_well.biogas_wal_ledger import (
    BiogasWalLedgerService,
    LedgerConflictError,
)
from landfill_biogas_well.flare_shard_fold import FlareShardFoldService
from landfill_biogas_well.intrusion_guard import QuarantineHold
from landfill_biogas_well.leachate_gas_norm import NormalizedWellVector
from landfill_biogas_well.methane_grad_acc import YieldModelWeights


def _make_fold(folder: FlareShardFoldService, prefix: str, count: int) -> tuple[object, list[NormalizedWellVector]]:
    vecs = [
        NormalizedWellVector(
            cell_id=f"cell-{prefix}",
            well_id=f"{prefix.upper()}-{idx:02d}",
            sample_day=120,
            sample_seq=idx,
            z_vacuum=-0.4 * idx,
            z_ch4_co2_ratio=0.3 * idx,
            z_leachate_head=0.2 * idx,
            z_gas_flow=0.1 * idx,
            raw_ch4_co2_ratio=1.35,
            barometric_weight=0.9,
            waste_age_years=4.5,
            o2_pct=0.7,
            target_yield=31.0 + idx,
        )
        for idx in range(1, count + 1)
    ]
    base = YieldModelWeights()
    return folder.fold_vectors(vecs, base.weight_tuple(), base.bias, scope_id=prefix), vecs


class TestBiogasWalLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = FlareShardFoldService()

    def test_disk_database_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "biogas_ledger.sqlite"
            ledger = BiogasWalLedgerService(db_file)
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                epoch_v, fence_g, _ = ledger.current_head()
                self.assertEqual((epoch_v, fence_g), (0, 0))
            finally:
                ledger.close()

    def test_optimistic_lock_idempotency_and_rollback_isolation(self) -> None:
        ledger = BiogasWalLedgerService(":memory:")
        try:
            fold1, _ = _make_fold(self.folder, "north", 3)
            w1 = YieldModelWeights(w0_vacuum=0.9, bias=29.0, epoch_version=1, fence_generation=0)
            r1 = ledger.commit_epoch(
                batch_key="batch-n1",
                expected_epoch_version=0,
                expected_fence_generation=0,
                fold_state=fold1,
                updated_weights=w1,
            )
            self.assertFalse(r1.idempotent_replay)
            self.assertEqual(r1.epoch_version, 1)

            # Idempotent replay returns identical receipt without duplicating epoch rows.
            r1_dup = ledger.commit_epoch(
                batch_key="batch-n1",
                expected_epoch_version=0,
                expected_fence_generation=0,
                fold_state=fold1,
                updated_weights=w1,
            )
            self.assertTrue(r1_dup.idempotent_replay)
            self.assertEqual(r1_dup.epoch_version, 1)
            self.assertEqual(len(ledger.list_epochs()), 2)

            # Stale expected_epoch_version fails optimistic concurrency lock.
            fold2, _ = _make_fold(self.folder, "south", 2)
            with self.assertRaises(LedgerConflictError):
                ledger.commit_epoch(
                    batch_key="batch-stale",
                    expected_epoch_version=0,
                    expected_fence_generation=0,
                    fold_state=fold2,
                    updated_weights=w1,
                )

            # Rollback to epoch 0 bumps fence_generation and rejects stale fence writes.
            rb = ledger.rollback_to_epoch(0, reason="sensor_calibration_reset")
            self.assertEqual(rb.target_epoch_version, 0)
            self.assertEqual(rb.new_fence_generation, 1)
            self.assertEqual(rb.deactivated_wells, 3)

            with self.assertRaises(LedgerConflictError):
                ledger.commit_epoch(
                    batch_key="batch-stale-fence",
                    expected_epoch_version=0,
                    expected_fence_generation=0,
                    fold_state=fold2,
                    updated_weights=w1,
                )
        finally:
            ledger.close()

    def test_late_well_retraction_matches_direct_fold_digest(self) -> None:
        ledger = BiogasWalLedgerService(":memory:")
        try:
            fold, _ = _make_fold(self.folder, "north", 4)
            w1 = YieldModelWeights(epoch_version=1, fence_generation=0)
            ledger.commit_epoch("batch-r1", 0, 0, fold, w1)

            drop_token = fold.contributions[1].well_token
            res = ledger.retract_wells([drop_token], reason="late_o2_drift")
            expected_fold, _ = self.folder.retract_well_tokens(fold, [drop_token])

            self.assertEqual(res.retracted_count, 1)
            self.assertEqual(res.remaining_active_wells, 3)
            self.assertEqual(res.after_digest, expected_fold.fold_digest)
            self.assertEqual(res.remaining_grad_scaled, expected_fold.sum_grad_scaled.as_tuple())
            self.assertEqual(res.new_fence_generation, 1)
        finally:
            ledger.close()

    def test_intrusion_holds_persisted_and_deactivated_on_rollback(self) -> None:
        ledger = BiogasWalLedgerService(":memory:")
        try:
            fold, _ = _make_fold(self.folder, "north", 2)
            hold = QuarantineHold(
                well_token="cell-north:NORTH-99:d120:s99",
                cell_id="cell-north",
                well_id="NORTH-99",
                epoch_version=0,
                fence_generation=0,
                o2_pct=9.4,
                hazard_logit=10.2,
                reason="o2_spike",
            )
            ledger.commit_epoch("batch-h1", 0, 0, fold, YieldModelWeights(epoch_version=1), [hold])
            self.assertEqual(len(ledger.list_intrusion_holds(active_only=True)), 1)

            ledger.rollback_to_epoch(0, reason="clear_bad_epoch")
            self.assertEqual(len(ledger.list_intrusion_holds(active_only=True)), 0)
            self.assertEqual(len(ledger.list_intrusion_holds(active_only=False)), 1)
        finally:
            ledger.close()

    def test_get_active_contributions_reconstructs_exact_fold(self) -> None:
        ledger = BiogasWalLedgerService(":memory:")
        try:
            fold_n, _ = _make_fold(self.folder, "north", 2)
            fold_s, _ = _make_fold(self.folder, "south", 2)
            ledger.commit_epoch("b1", 0, 0, fold_n, YieldModelWeights(epoch_version=1))
            ledger.commit_epoch("b2", 1, 0, fold_s, YieldModelWeights(epoch_version=2))

            active = ledger.get_active_contributions()
            rebuilt = self.folder.fold_contributions(active)
            merged = self.folder.merge_states([fold_n, fold_s])
            self.assertEqual(rebuilt.fold_digest, merged.fold_digest)
            self.assertEqual(len(active), 4)
        finally:
            ledger.close()

    def test_rollback_rejects_missing_or_forward_target(self) -> None:
        ledger = BiogasWalLedgerService(":memory:")
        try:
            with self.assertRaises(LedgerConflictError):
                ledger.rollback_to_epoch(99)
        finally:
            ledger.close()

    def test_recommit_after_rollback_uses_monotone_epoch_version(self) -> None:
        ledger = BiogasWalLedgerService(":memory:")
        try:
            fold1, _ = _make_fold(self.folder, "north", 2)
            fold2, _ = _make_fold(self.folder, "south", 2)
            ledger.commit_epoch("b-orig", 0, 0, fold1, YieldModelWeights(epoch_version=1))
            rb = ledger.rollback_to_epoch(0, reason="recompute")
            r_new = ledger.commit_epoch(
                "b-fresh",
                expected_epoch_version=0,
                expected_fence_generation=rb.new_fence_generation,
                fold_state=fold2,
                updated_weights=YieldModelWeights(epoch_version=2, fence_generation=rb.new_fence_generation),
            )
            self.assertEqual(r_new.epoch_version, 2)
            self.assertEqual(r_new.fence_generation, 1)
            active_epochs = ledger.list_epochs(include_rolled_back=False)
            self.assertEqual([e.epoch_version for e in active_epochs], [0, 2])
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
