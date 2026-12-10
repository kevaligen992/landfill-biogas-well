"""Six-regime numerical parity verifier, linear memory probe, and fault-replay runner."""

from __future__ import annotations

import gc
import random
import tracemalloc
from typing import Sequence

from ..biogas_wal_ledger.contracts import LedgerConflictError
from ..biogas_wal_ledger.service import BiogasWalLedgerService
from ..flare_shard_fold.service import FlareShardFoldService
from ..intrusion_guard.contracts import GuardFenceError
from ..intrusion_guard.service import IntrusionGuardService
from ..leachate_gas_norm.contracts import CellNormSummary
from ..leachate_gas_norm.service import LeachateGasNormService
from ..methane_grad_acc.contracts import GradAccConfig, StaleEpochError, YieldModelWeights
from ..methane_grad_acc.service import MethaneGradAccService
from ..well_cell_intake.contracts import CellSliceConfig, WellReading
from ..well_cell_intake.service import WellCellIntakeService
from .contracts import FaultReplayReport, MemoryProbeReport, ParityReport, RegimeOutcome


class CellReconcileService:
    """Verifies exact numerical parity across batching regimes and linear memory scaling."""

    def __init__(
        self,
        intake: WellCellIntakeService | None = None,
        norm: LeachateGasNormService | None = None,
        folder: FlareShardFoldService | None = None,
        grad_config: GradAccConfig | None = None,
    ) -> None:
        self._intake = intake or WellCellIntakeService()
        self._norm = norm or LeachateGasNormService()
        self._folder = folder or FlareShardFoldService()
        self._grad_config = grad_config or GradAccConfig()

    def _compute_merged_reference(self, partitions: Sequence[Sequence[WellReading]]) -> CellNormSummary:
        merged: CellNormSummary | None = None
        for idx, part in enumerate(partitions):
            part_sum = self._norm.summarize_readings(part, cell_scope=f"part-{idx}")
            merged = part_sum if merged is None else self._norm.merge_summaries(merged, part_sum, cell_scope="epoch")
        return merged if merged is not None else self._norm.summarize_readings((), cell_scope="empty")

    def run_regime(
        self,
        regime: str,
        raw_readings: Sequence[WellReading],
        slice_config: CellSliceConfig,
        initial_weights: YieldModelWeights | None = None,
        micro_batch_size: int = 2,
        seed: int = 42,
    ) -> RegimeOutcome:
        """Execute one specific execution regime and collect folded & updated state."""
        weights = initial_weights or YieldModelWeights()
        working = list(raw_readings)
        if regime == "shuffled":
            random.Random(seed).shuffle(working)
        elif regime == "padded":
            working = list(self._intake.inject_padding_records(working, max(4, len(working) // 2), slice_config.cutoff_day))

        intake_slice = self._intake.slice_window(working, slice_config)
        if regime == "single_item":
            batches = self._intake.build_micro_batches(intake_slice, 1)
        elif regime == "micro_batch":
            batches = self._intake.build_micro_batches(intake_slice, max(1, micro_batch_size))
        elif regime == "multi_cell":
            grouped = self._intake.partition_by_cell(intake_slice)
            batches = [grouped[cid] for cid in sorted(grouped)]
        else:
            batches = [intake_slice.readings] if intake_slice.readings else []

        ref_summary = self._compute_merged_reference(batches)
        guard = IntrusionGuardService(epoch_version=weights.epoch_version, fence_generation=weights.fence_generation)
        grad_acc = MethaneGradAccService(config=self._grad_config, initial_weights=weights)
        acc = grad_acc.begin_epoch(expected_epoch_version=weights.epoch_version)

        sub_states, total_q = [], 0
        for b_idx, batch_readings in enumerate(batches):
            sub_slice = self._intake.slice_window(batch_readings, slice_config)
            vectors, _ = self._norm.normalize_slice(sub_slice, reference=ref_summary)
            dec = guard.evaluate_batch(vectors, epoch_version=weights.epoch_version, fence_generation=weights.fence_generation)
            total_q += dec.quarantined_count
            sub_fold = self._folder.fold_vectors(vectors, weights.weight_tuple(), weights.bias, dec.attenuation_by_token, f"{regime}-{b_idx}")
            sub_states.append(sub_fold)
            grad_acc.accumulate_fold(acc, sub_fold)

        merged_fold = self._folder.merge_states(sub_states, scope_id=regime)
        update = grad_acc.finalize_epoch(acc)
        return RegimeOutcome(
            regime, merged_fold.active_wells, total_q, len(batches), merged_fold.fold_digest,
            merged_fold.sum_grad_scaled.as_tuple(), update.updated_weights.weight_tuple(), update.updated_weights.bias,
        )

    def verify_six_regimes(
        self,
        raw_readings: Sequence[WellReading],
        slice_config: CellSliceConfig,
        initial_weights: YieldModelWeights | None = None,
        micro_batch_size: int = 2,
    ) -> ParityReport:
        """Compare single, micro, full, shuffled, multi-cell, and padded execution regimes."""
        regimes = ("full_batch", "single_item", "micro_batch", "shuffled", "multi_cell", "padded")
        outcomes = tuple(self.run_regime(reg, raw_readings, slice_config, initial_weights, micro_batch_size) for reg in regimes)
        base = outcomes[0]
        max_w_diff, max_g_diff, matched = 0.0, 0, True
        for out in outcomes[1:]:
            if out.fold_digest != base.fold_digest:
                matched = False
            for idx in range(4):
                max_w_diff = max(max_w_diff, abs(out.updated_weights[idx] - base.updated_weights[idx]))
                max_g_diff = max(max_g_diff, abs(out.sum_grad_scaled[idx] - base.sum_grad_scaled[idx]))
            max_w_diff = max(max_w_diff, abs(out.updated_bias - base.updated_bias))
        if max_w_diff > 1e-12 or max_g_diff != 0:
            matched = False
        return ParityReport(matched, base.fold_digest, max_w_diff, max_g_diff, outcomes)

    def generate_synthetic_readings(self, count: int, cutoff_day: int = 120) -> tuple[WellReading, ...]:
        """Generate deterministic synthetic vertical gas-well readings across multiple cells."""
        cells = ("cell-north-01", "cell-south-02", "cell-east-03", "cell-west-04")
        return tuple(
            WellReading(
                cell_id=cells[i % 4], well_id=f"W-{cells[i % 4][-2:]}-{(i // 4) + 1:04d}",
                sample_day=cutoff_day - (i % 10), sample_seq=i + 1,
                vacuum_kpa=-2.0 - (i % 17) * 0.15, ch4_pct=48.0 + (i % 11) * 0.7,
                co2_pct=36.0 + (i % 7) * 0.6, o2_pct=0.5 + (i % 9) * 0.22,
                leachate_head_m=1.4 + (i % 13) * 0.18, gas_flow_nm3h=45.0 + (i % 23) * 1.1,
                barometric_drop_kpa=0.8 + (i % 5) * 0.45, waste_age_years=3.0 + (i % 8) * 0.6,
            )
            for i in range(count)
        )

    def _measure_peak_kb(self, count: int, cutoff_day: int) -> float:
        gc.collect()
        was_tracing = tracemalloc.is_tracing()
        tracemalloc.reset_peak() if was_tracing else tracemalloc.start()
        try:
            readings = self.generate_synthetic_readings(count, cutoff_day=cutoff_day)
            intake = self._intake.slice_window(readings, CellSliceConfig(cutoff_day=cutoff_day, lookback_days=30))
            vectors, _ = self._norm.normalize_slice(intake)
            dec = IntrusionGuardService().evaluate_batch(vectors)
            w = YieldModelWeights()
            fold = self._folder.fold_vectors(vectors, w.weight_tuple(), w.bias, dec.attenuation_by_token)
            acc_svc = MethaneGradAccService(config=self._grad_config, initial_weights=w)
            acc = acc_svc.begin_epoch()
            acc_svc.accumulate_fold(acc, fold)
            acc_svc.finalize_epoch(acc)
            return tracemalloc.get_traced_memory()[1] / 1024.0
        finally:
            if not was_tracing:
                tracemalloc.stop()

    def probe_linear_memory(self, small_items: int = 120, large_items: int = 600, cutoff_day: int = 120) -> MemoryProbeReport:
        """Verify peak memory grows linearly with well telemetry volume."""
        if small_items <= 0 or large_items <= small_items:
            raise ValueError("require 0 < small_items < large_items")
        small_kb = max(1.0, self._measure_peak_kb(small_items, cutoff_day))
        large_kb = max(1.0, self._measure_peak_kb(large_items, cutoff_day))
        scale = large_items / float(small_items)
        ratio = large_kb / small_kb
        bpi = (large_kb * 1024.0) / float(large_items)
        within = ratio <= (scale * 2.5 + 1.5) and bpi <= 16384.0
        return MemoryProbeReport(small_items, large_items, small_kb, large_kb, bpi, ratio, scale, within)

    def run_fault_replay(self, raw_readings: Sequence[WellReading], slice_config: CellSliceConfig) -> FaultReplayReport:
        """Replay six-regime parity, stale-fence isolation, idempotent commit, and late retraction."""
        parity = self.verify_six_regimes(raw_readings, slice_config)
        ledger = BiogasWalLedgerService(":memory:")
        try:
            intake = self._intake.slice_window(raw_readings, slice_config)
            vectors, _ = self._norm.normalize_slice(intake)
            epoch_v, fence_g, weights = ledger.current_head()
            guard = IntrusionGuardService(epoch_version=epoch_v, fence_generation=fence_g)
            grad_acc = MethaneGradAccService(config=self._grad_config, initial_weights=weights)

            dec = guard.evaluate_batch(vectors, epoch_version=epoch_v, fence_generation=fence_g)
            fold = self._folder.fold_vectors(vectors, weights.weight_tuple(), weights.bias, dec.attenuation_by_token)
            acc = grad_acc.begin_epoch(expected_epoch_version=epoch_v)
            grad_acc.accumulate_fold(acc, fold)
            update = grad_acc.finalize_epoch(acc)

            r1 = ledger.commit_epoch("fault-replay-01", epoch_v, fence_g, fold, update.updated_weights, dec.quarantine_holds, "init")
            r2 = ledger.commit_epoch("fault-replay-01", epoch_v, fence_g, fold, update.updated_weights, dec.quarantine_holds, "dup")
            idem_ok = (not r1.idempotent_replay) and r2.idempotent_replay and r1.epoch_version == r2.epoch_version and r1.fold_digest == r2.fold_digest

            grad_acc.sync_state(r1.weights, r1.fence_generation)
            guard.sync_fence(r1.epoch_version, r1.fence_generation)
            stale_acc = grad_acc.begin_epoch(expected_epoch_version=r1.epoch_version)

            rb = ledger.rollback_to_epoch(0, reason="fault_replay_rollback")
            grad_acc.invalidate_on_rollback(rb.restored_weights, rb.new_fence_generation)
            guard.sync_fence(rb.target_epoch_version, rb.new_fence_generation)

            stale_acc_blocked = stale_guard_blocked = stale_ledger_blocked = False
            try:
                grad_acc.accumulate_fold(stale_acc, fold)
            except StaleEpochError:
                stale_acc_blocked = True
            try:
                guard.evaluate_batch(vectors, epoch_version=r1.epoch_version, fence_generation=0)
            except GuardFenceError:
                stale_guard_blocked = True
            try:
                ledger.commit_epoch("fault-stale-write", r1.epoch_version, 0, fold, update.updated_weights)
            except LedgerConflictError:
                stale_ledger_blocked = True

            fe, ff, fw = ledger.current_head()
            ledger.commit_epoch("fault-replay-recommit", fe, ff, fold, fw)
            target_tokens = (fold.contributions[0].well_token,) if fold.contributions else ()
            retract_exact = True
            if target_tokens:
                ret_fold, _ = self._folder.retract_well_tokens(fold, target_tokens)
                dir_fold = self._folder.fold_contributions([c for c in fold.contributions if c.well_token not in target_tokens], "direct")
                ret_res = ledger.retract_wells(target_tokens, reason="late_sensor_fault")
                retract_exact = ret_fold.fold_digest == dir_fold.fold_digest == ret_res.after_digest and ret_fold.sum_grad_scaled == dir_fold.sum_grad_scaled

            all_ok = all((parity.all_matched, stale_acc_blocked, stale_guard_blocked, stale_ledger_blocked, idem_ok, retract_exact))
            return FaultReplayReport(parity, stale_acc_blocked, stale_guard_blocked, stale_ledger_blocked, idem_ok, retract_exact, target_tokens, all_ok)
        finally:
            ledger.close()
