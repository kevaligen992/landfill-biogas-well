"""Tests for cell-level robust baseline adjudication and extreme-leakage consistency.

Covers the issue requirements:
* severe leakage/high-oxygen wells must not pull the same-cell calibration baseline;
* the system adjudicates between per-shard filtering (baseline drift) and naive
  whole-cell mean/variance pooling (healthy-well distortion) via median/MAD robust
  cell baselines plus explicit per-well verdicts;
* arbitrary shard cuts, shuffled arrival, and rollback-resume replays converge to the
  same fold / adjudication digests and stay consistent with the WAL ledger;
* a 10,000-well stress population stays within loose time and memory bounds.
"""

from __future__ import annotations

import json
import random
import unittest

from landfill_biogas_well.cell_adjudication import (
    CellBaselineAdjudicator,
    AdjudicationPolicy,
    build_extreme_leak_scenario,
    compose_attenuation,
)
from landfill_biogas_well.cell_reconcile import CellReconcileService
from landfill_biogas_well.http_api import BiogasRouter
from landfill_biogas_well.intrusion_guard import IntrusionGuardService
from landfill_biogas_well.leachate_gas_norm import LeachateGasNormService
from landfill_biogas_well.pipeline import BiogasWellPipeline
from landfill_biogas_well.well_cell_intake import CellSliceConfig, WellCellIntakeService, WellReading


def _cfg(cutoff: int = 120) -> CellSliceConfig:
    return CellSliceConfig(cutoff_day=cutoff, lookback_days=30)


class TestRobustCellBaselineAdjudicator(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = WellCellIntakeService()
        self.norm = LeachateGasNormService()
        self.adjudicator = CellBaselineAdjudicator(AdjudicationPolicy(), norm=self.norm)

    def test_median_mad_baseline_resists_severe_leak_wells(self) -> None:
        readings = build_extreme_leak_scenario(
            n_healthy=100, n_leak=12, cell_ids=("cell-leak-01",),
            include_borderline=0, seed=42,
        )
        sliced = self.intake.slice_window(readings, _cfg())
        report = self.adjudicator.adjudicate_slice(sliced)
        self.assertEqual(report.total_readings, 112)
        self.assertEqual(report.extreme_count, 12)
        cell = report.by_cell()["cell-leak-01"]

        vacuum = cell.channel("vacuum_kpa")
        # Healthy cluster sits near -2.5 kPa; the classical pooled mean is dragged to ~-5.
        self.assertAlmostEqual(vacuum.center, -2.5, delta=0.25)
        self.assertLess(vacuum.scale, 0.6)
        self.assertLess(vacuum.classical_mean, -4.0)
        self.assertGreater(vacuum.classical_std, 5.0)
        # Robust center is dramatically closer to the healthy cluster than the classical mean.
        self.assertLess(abs(vacuum.center - (-2.5)), abs(vacuum.classical_mean - (-2.5)))

        extreme_ids = {d.well_id for d in cell.decisions if d.is_extreme}
        self.assertEqual(extreme_ids, {f"LEAK-{j:03d}" for j in range(12)})
        self.assertTrue(all(d.status == "baseline_accepted" for d in cell.decisions if d.well_id.startswith("H-")))
        self.assertTrue(all(d.isolation_weight == 0.0 for d in cell.decisions if d.is_extreme))
        self.assertTrue(all(d.isolation_weight == 1.0 for d in cell.decisions if not d.is_extreme))

    def test_report_digest_is_order_invariant_and_canonical(self) -> None:
        readings = build_extreme_leak_scenario(n_healthy=40, n_leak=4, seed=5)
        base = self.adjudicator.adjudicate(readings)
        rng = random.Random(99)
        shuffled = list(readings)
        rng.shuffle(shuffled)
        shuffled_report = self.adjudicator.adjudicate(tuple(shuffled))

        self.assertEqual(shuffled_report.digest, base.digest)
        self.assertEqual(
            [c.digest for c in shuffled_report.cell_adjudications],
            [c.digest for c in base.cell_adjudications],
        )
        for left, right in zip(base.cell_adjudications, shuffled_report.cell_adjudications):
            self.assertEqual(
                [(ch.channel, ch.center, ch.scale) for ch in left.channels],
                [(ch.channel, ch.center, ch.scale) for ch in right.channels],
            )
            self.assertEqual(
                [d.well_token for d in left.decisions],
                [d.well_token for d in right.decisions],
            )

    def test_cells_are_adjudicated_independently(self) -> None:
        readings = [
            WellReading(
                cell_id="cell-north-01", well_id=f"N{i:02d}", sample_day=120, sample_seq=i,
                vacuum_kpa=-2.5 + 0.01 * i, ch4_pct=52.0, co2_pct=38.0, o2_pct=0.6,
                leachate_head_m=2.0, gas_flow_nm3h=58.0,
            )
            for i in range(20)
        ]
        readings += [
            WellReading(
                cell_id="cell-south-02", well_id=f"S{i:02d}", sample_day=120, sample_seq=100 + i,
                vacuum_kpa=-9.0 + 0.01 * i, ch4_pct=50.0, co2_pct=39.0, o2_pct=0.7,
                leachate_head_m=3.0, gas_flow_nm3h=55.0,
            )
            for i in range(20)
        ]
        report = self.adjudicator.adjudicate(readings)
        self.assertEqual(set(report.by_cell()), {"cell-north-01", "cell-south-02"})
        north = report.by_cell()["cell-north-01"].channel("vacuum_kpa")
        south = report.by_cell()["cell-south-02"].channel("vacuum_kpa")
        self.assertAlmostEqual(north.center, -2.405, delta=0.02)
        self.assertAlmostEqual(south.center, -8.905, delta=0.02)

    def test_empty_and_tiny_cells_are_safe_and_finite(self) -> None:
        empty = self.adjudicator.adjudicate(())
        self.assertEqual(empty.total_readings, 0)
        self.assertEqual(empty.cell_adjudications, ())
        self.assertEqual(self.adjudicator.reference_summaries(empty), {})

        one = WellReading(
            cell_id="cell-only", well_id="ONLY-1", sample_day=120, sample_seq=1,
            vacuum_kpa=-2.5, ch4_pct=52.0, co2_pct=38.0, o2_pct=0.6,
            leachate_head_m=2.0, gas_flow_nm3h=58.0,
        )
        report = self.adjudicator.adjudicate((one,))
        self.assertEqual(report.extreme_count, 0)
        refs = self.adjudicator.reference_summaries(report)
        self.assertIn("cell-only", refs)
        sliced = self.intake.slice_window((one,), _cfg())
        vectors, _ = self.norm.normalize_slice(
            sliced, reference=self.norm.summarize_readings((one,)), reference_by_cell=refs
        )
        self.assertEqual(len(vectors), 1)
        self.assertEqual(vectors[0].feature_tuple(), (0.0, 0.0, 0.0, 0.0))

    def test_robust_z_matches_clean_oracle_better_than_classical_pooling(self) -> None:
        readings = build_extreme_leak_scenario(
            n_healthy=100, n_leak=12, cell_ids=("cell-leak-01",),
            include_borderline=0, seed=42,
        )
        sliced = self.intake.slice_window(readings, _cfg())
        healthy = tuple(r for r in sliced.readings if r.well_id.startswith("H-"))
        clean_summary = self.norm.summarize_readings(healthy, cell_scope="clean-only")

        report = self.adjudicator.adjudicate_slice(sliced)
        refs = self.adjudicator.reference_summaries(report)
        robust_vecs, _ = self.norm.normalize_slice(
            sliced, reference=self.norm.summarize_readings(sliced.readings), reference_by_cell=refs
        )
        clean_slice = self.intake.slice_window(healthy, _cfg())
        clean_vecs, _ = self.norm.normalize_slice(clean_slice, reference=clean_summary)
        classical_vecs, _ = self.norm.normalize_slice(sliced)

        robust_by = {v.well_token(): v for v in robust_vecs}
        classical_by = {v.well_token(): v for v in classical_vecs}
        clean_by = {v.well_token(): v for v in clean_vecs}
        channels = ("z_vacuum", "z_ch4_co2_ratio", "z_leachate_head", "z_gas_flow")
        for channel in channels:
            robust_mean = sum(
                abs(getattr(robust_by[h.well_token()], channel) - getattr(clean_by[h.well_token()], channel))
                for h in healthy
            ) / len(healthy)
            classical_mean = sum(
                abs(getattr(classical_by[h.well_token()], channel) - getattr(clean_by[h.well_token()], channel))
                for h in healthy
            ) / len(healthy)
            self.assertLess(robust_mean, 0.45, channel)
            self.assertLess(robust_mean, classical_mean, f"{channel}: robust must track clean baseline")

        # With the adjudicated robust baseline every healthy well is guard-accepted with
        # full attenuation weight (no false down-weighting from the outbreak).
        decision = IntrusionGuardService().evaluate_batch(robust_vecs, epoch_version=0, fence_generation=0)
        healthy_scores = [s for s in decision.scores if s.well_id.startswith("H-")]
        self.assertEqual(len(healthy_scores), 100)
        self.assertTrue(all(s.status == "accepted" for s in healthy_scores))
        self.assertTrue(all(s.attenuation_weight == 1.0 for s in healthy_scores))

    def test_adjudication_hard_isolates_robust_outlier_without_oxygen_spike(self) -> None:
        readings = [
            WellReading(
                cell_id="cell-x", well_id=f"H{i:02d}", sample_day=120, sample_seq=i,
                vacuum_kpa=-2.5 + (i % 5) * 0.05, ch4_pct=52.0, co2_pct=38.0, o2_pct=0.6,
                leachate_head_m=2.0, gas_flow_nm3h=58.0,
            )
            for i in range(30)
        ]
        readings.append(
            WellReading(
                cell_id="cell-x", well_id="SENSOR-EXTREME", sample_day=120, sample_seq=999,
                vacuum_kpa=-80.0, ch4_pct=52.0, co2_pct=38.0, o2_pct=0.6,
                leachate_head_m=2.0, gas_flow_nm3h=58.0,
            )
        )
        report = self.adjudicator.adjudicate(readings)
        extreme = report.by_cell()["cell-x"].decisions[-1]
        self.assertEqual(extreme.status, "extreme_leak")
        self.assertEqual(extreme.isolation_weight, 0.0)

        guard_map = {extreme.well_token: 1.0}  # guard may only attenuate mildly here
        composed = compose_attenuation(guard_map, report)
        self.assertEqual(composed[extreme.well_token], 0.0)

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CellBaselineAdjudicator(AdjudicationPolicy(watch_z_gate=20.0, extreme_z_gate=10.0))


class TestShardConsistencyVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CellReconcileService()
        self.cfg = _cfg()
        self.readings = build_extreme_leak_scenario(n_healthy=60, n_leak=6, seed=11)

    def test_six_regime_parity_holds_on_extreme_samples(self) -> None:
        report = self.svc.verify_six_regimes(self.readings, self.cfg, micro_batch_size=4)
        self.assertTrue(report.all_matched)
        self.assertEqual(report.max_grad_scaled_diff, 0)
        self.assertEqual(len({o.fold_digest for o in report.outcomes}), 1)
        full = report.outcomes[0]
        self.assertEqual(full.quarantined_wells, 6)

    def test_all_shard_plans_and_rollback_resume_are_consistent_with_ledger(self) -> None:
        report = self.svc.verify_adjudication_consistency(self.readings, self.cfg)
        self.assertTrue(report.all_forms_consistent, msg=report.to_dict())
        self.assertTrue(report.all_passed, msg=report.to_dict())
        self.assertTrue(report.ledger_rollback_resume_consistent)
        self.assertTrue(report.ledger_reconstruction_consistent)
        self.assertTrue(report.adjudication_checkpoint_persisted)
        self.assertEqual(report.max_grad_scaled_diff, 0)
        self.assertLessEqual(report.max_weight_abs_diff, 1e-12)
        self.assertEqual(len(report.forms), len(CellReconcileService.DEFAULT_ADJUDICATION_PLANS))
        digest = report.canonical_fold_digest
        self.assertTrue(all(f.fold_digest == digest for f in report.forms))
        self.assertTrue(all(f.baseline_digest == report.baseline_digest for f in report.forms))
        # Baseline protection audit exposes the robust-vs-classical contrast.
        leak = report.baseline_protection["cell-leak-01"]["channels"]["vacuum_kpa"]
        self.assertLess(leak["robust_center"], -2.0)
        self.assertGreater(leak["classical_mean"], -8.0)
        self.assertLess(leak["robust_scale"], 0.8)

    def test_custom_plans_are_supported(self) -> None:
        plans = (("full",), ("micro", 1), ("random", 1, 2), ("per_cell",))
        report = self.svc.verify_adjudication_consistency(
            self.readings, self.cfg, plans=plans, with_ledger_replay=False
        )
        self.assertTrue(report.all_forms_consistent)
        self.assertEqual(len(report.forms), 4)
        self.assertFalse(report.ledger_rollback_resume_consistent)  # replay disabled
        self.assertFalse(report.all_passed)


class TestPipelineAdjudicationFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = BiogasWellPipeline(db_path=":memory:")
        self.router = BiogasRouter(self.pipeline)
        self.readings = build_extreme_leak_scenario(n_healthy=40, n_leak=4, seed=23)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_commit_defaults_to_robust_adjudication_and_checkpoints_ledger(self) -> None:
        res = self.pipeline.commit_batch(self.readings, "adj-commit-1", micro_batch_size=4)
        self.assertEqual(res["baseline_mode"], "robust")
        adj = res["adjudication"]
        self.assertIsNotNone(adj)
        self.assertEqual(adj["extreme_count"], 4)
        self.assertEqual(adj["accepted_count"], 40)
        self.assertEqual(res["intrusion_summary"]["quarantined"], 4)
        self.assertEqual(res["receipt"]["adjudication_digest"], adj["digest"])

        epochs = self.pipeline.list_epochs()
        checkpoints = epochs["cell_adjudication_checkpoints"]
        self.assertEqual(len(checkpoints), 1)
        self.assertEqual(checkpoints[0]["report_digest"], adj["digest"])
        self.assertEqual(checkpoints[0]["extreme_count"], 4)

    def test_rollback_then_shuffled_split_resume_matches_original_ledger_digest(self) -> None:
        first = self.pipeline.commit_batch(self.readings, "canonical-epoch", micro_batch_size=5)
        fold_digest = first["receipt"]["fold_digest"]
        adj_digest = first["receipt"]["adjudication_digest"]
        self.assertEqual(first["receipt"]["epoch_version"], 1)

        rb = self.pipeline.rollback_epoch(0, reason="operator_recalibrate")
        self.assertEqual(rb["target_epoch_version"], 0)
        self.assertEqual(rb["new_fence_generation"], 1)

        shuffled = list(self.readings)
        random.Random(2026).shuffle(shuffled)
        resumed = self.pipeline.commit_batch(
            shuffled, "resume-shuffled-different-split", micro_batch_size=11
        )
        self.assertEqual(resumed["receipt"]["fence_generation"], 1)
        self.assertEqual(resumed["receipt"]["fold_digest"], fold_digest)
        self.assertEqual(resumed["receipt"]["adjudication_digest"], adj_digest)

        epochs = self.pipeline.list_epochs()
        statuses = [(e["epoch_version"], e["status"], e["fence_generation"]) for e in epochs["epochs"]]
        self.assertIn((1, "rolled_back", 0), statuses)
        self.assertIn((2, "committed", 1), statuses)
        cp_digests = {cp["report_digest"] for cp in epochs["cell_adjudication_checkpoints"]}
        self.assertEqual(cp_digests, {adj_digest})

    def test_classical_baseline_mode_remains_available(self) -> None:
        res = self.pipeline.commit_batch(
            self.readings, "classical-epoch", micro_batch_size=4, baseline_mode="classical"
        )
        self.assertEqual(res["baseline_mode"], "classical")
        self.assertIsNone(res["adjudication"])
        self.assertEqual(res["receipt"]["adjudication_digest"], "")
        self.assertEqual(res["intrusion_summary"]["quarantined"], 4)

    def test_fresh_ledgers_converge_to_same_digest_under_any_split_and_order(self) -> None:
        def commit_with(micro_size: int, shuffled: bool = False) -> tuple[str, str, str]:
            pipeline = BiogasWellPipeline(db_path=":memory:")
            try:
                payload_readings = list(self.readings)
                if shuffled:
                    random.Random(123 + micro_size).shuffle(payload_readings)
                res = pipeline.commit_batch(
                    payload_readings, f"split-{micro_size}-{int(shuffled)}",
                    micro_batch_size=micro_size,
                )
                persisted = [e for e in pipeline.ledger.list_epochs() if e.epoch_version == 1][0]
                self.assertEqual(persisted.fold_digest, res["receipt"]["fold_digest"])
                return (
                    res["receipt"]["fold_digest"],
                    res["receipt"]["adjudication_digest"],
                    persisted.fold_digest,
                )
            finally:
                pipeline.close()

        outcomes = [commit_with(mb) for mb in (1, 2, 3, 7, 16)]
        shuffled_outcome = commit_with(5, shuffled=True)
        fold_digests = {o[0] for o in outcomes} | {shuffled_outcome[0]}
        adj_digests = {o[1] for o in outcomes} | {shuffled_outcome[1]}
        self.assertEqual(len(fold_digests), 1)
        self.assertEqual(len(adj_digests), 1)
        # The digest persisted in the downstream ledger is the canonical fold digest.
        self.assertTrue(all(o[2] == outcomes[0][0] for o in outcomes))
        self.assertEqual(shuffled_outcome[2], outcomes[0][0])

    def test_http_adjudicate_and_replay_routes(self) -> None:
        body = json.dumps({"readings": [r.to_dict() for r in self.readings], "include_decisions": True}).encode()
        code, out = self.router.dispatch("POST", "/api/v1/cells/adjudicate", body)
        self.assertEqual(code, 200)
        self.assertEqual(out["adjudication"]["extreme_count"], 4)
        self.assertTrue(out["adjudication"]["cells"][0]["decisions"])

        replay_body = json.dumps({"n_healthy": 20, "n_leak": 2, "seed": 7}).encode()
        code_r, replay = self.router.dispatch("POST", "/api/v1/cells/adjudication-replay", replay_body)
        self.assertEqual(code_r, 200)
        self.assertTrue(replay["all_passed"])
        self.assertEqual(len(replay["forms"]), 15)

        # Commit through HTTP also accepts the robust options and stays 200.
        commit_body = json.dumps({
            "batch_key": "http-adj-commit", "micro_batch_size": 3,
            "readings": [r.to_dict() for r in self.readings],
        }).encode()
        code_c, committed = self.router.dispatch("POST", "/api/v1/wells/commit", commit_body)
        self.assertEqual(code_c, 200)
        self.assertEqual(committed["receipt"]["epoch_version"], 1)
        self.assertEqual(committed["adjudication"]["extreme_count"], 4)


class TestTenThousandWellStressBounds(unittest.TestCase):
    def test_10k_adjudication_stress_time_and_memory(self) -> None:
        pipeline = BiogasWellPipeline(db_path=":memory:")
        try:
            probe = pipeline.run_adjudication_stress(items=10000)
            self.assertEqual(probe["items"], 10000)
            self.assertGreaterEqual(probe["extreme_count"], 30)
            self.assertLess(probe["elapsed_ms"], 30000.0, probe)
            self.assertLess(probe["peak_memory_kb"], 120_000.0, probe)
            self.assertLess(probe["bytes_per_item_peak"], 32768.0, probe)
            # The canonical stress fingerprint is repeatable.
            again = pipeline.run_adjudication_stress(items=10000)
            self.assertEqual(again["fold_digest"], probe["fold_digest"])
            self.assertEqual(again["baseline_digest"], probe["baseline_digest"])

            bench = pipeline.run_bench(items=10000, batches=10)
            self.assertEqual(bench["items"], 10000)
            self.assertGreater(bench["throughput_items_per_sec"], 200.0)
            self.assertLess(bench["elapsed_ms"], 30000.0, bench)
            self.assertLess(bench["peak_memory_kb"], 120_000.0, bench)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
