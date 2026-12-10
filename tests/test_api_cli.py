"""Tests for HTTP API routing, localhost smoke serving, and CLI subcommands."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from landfill_biogas_well.cli import run_cli
from landfill_biogas_well.http_api import BiogasRouter, create_server
from landfill_biogas_well.pipeline import BiogasWellPipeline


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = BiogasWellPipeline(db_path=":memory:")
        self.router = BiogasRouter(self.pipeline)
        self.sample_dicts = [r.to_dict() for r in self.pipeline.load_sample_readings()]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["epoch_version"], 0)

        code_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {entry["path"] for entry in body_r["routes"]}
        self.assertIn("/api/v1/wells/commit", paths)
        self.assertIn("/api/v1/wells/epochs", paths)
        self.assertIn("/api/v1/wells/rollback", paths)
        self.assertIn("/api/v1/wells/retract", paths)

    def test_commit_epochs_retract_and_rollback_http_flow(self) -> None:
        commit_body = json.dumps(
            {
                "batch_key": "api-batch-01",
                "cutoff_day": 120,
                "micro_batch_size": 2,
                "readings": self.sample_dicts,
            }
        ).encode("utf-8")
        c_code, c_res = self.router.dispatch("POST", "/api/v1/wells/commit", commit_body)
        self.assertEqual(c_code, 200)
        self.assertEqual(c_res["receipt"]["epoch_version"], 1)
        self.assertEqual(c_res["intrusion_summary"]["quarantined"], 1)

        e_code, e_res = self.router.dispatch("GET", "/api/v1/wells/epochs")
        self.assertEqual(e_code, 200)
        self.assertEqual(e_res["active_epoch_version"], 1)
        self.assertEqual(len(e_res["active_intrusion_holds"]), 1)

        retract_body = json.dumps(
            {"well_tokens": ["NW-01"], "reason": "api_sensor_retract"}
        ).encode("utf-8")
        rt_code, rt_res = self.router.dispatch("POST", "/api/v1/wells/retract", retract_body)
        self.assertEqual(rt_code, 200)
        self.assertEqual(rt_res["retracted_count"], 1)
        self.assertEqual(rt_res["new_fence_generation"], 1)

        rb_body = json.dumps({"target_epoch_version": 0, "reason": "api_reset"}).encode("utf-8")
        rb_code, rb_res = self.router.dispatch("POST", "/api/v1/wells/rollback", rb_body)
        self.assertEqual(rb_code, 200)
        self.assertEqual(rb_res["target_epoch_version"], 0)
        self.assertEqual(rb_res["new_fence_generation"], 2)

    def test_http_conflict_and_validation_errors(self) -> None:
        bad_code, _ = self.router.dispatch("POST", "/api/v1/wells/commit", b"{}")
        self.assertEqual(bad_code, 400)

        stale_body = json.dumps(
            {
                "batch_key": "stale-commit",
                "expected_epoch_version": 9,
                "readings": self.sample_dicts,
            }
        ).encode("utf-8")
        conf_code, conf_res = self.router.dispatch("POST", "/api/v1/wells/commit", stale_body)
        self.assertEqual(conf_code, 409)
        self.assertEqual(conf_res["error"], "conflict")

        nf_code, _ = self.router.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(nf_code, 404)

    def test_ephemeral_port_http_smoke(self) -> None:
        server, srv_pipeline = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            srv_pipeline.close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_commands(self) -> None:
        code_d, out_d = run_cli(["demo"])
        self.assertEqual(code_d, 0)
        assert out_d is not None
        self.assertTrue(out_d["parity"]["all_matched"])
        self.assertTrue(out_d["memory_probe"]["within_linear_bound"])

        code_b, out_b = run_cli(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(code_b, 0)
        assert out_b is not None
        self.assertEqual(out_b["items"], 60)
        self.assertGreater(out_b["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(out_b["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_command(self) -> None:
        code_f, out_f = run_cli(["fault-replay"])
        self.assertEqual(code_f, 0)
        assert out_f is not None
        self.assertTrue(out_f["all_checks_passed"])
        self.assertTrue(out_f["late_retraction_exact_match"])
        self.assertTrue(out_f["stale_accumulator_blocked"])


if __name__ == "__main__":
    unittest.main()
