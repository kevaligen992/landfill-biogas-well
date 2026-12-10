"""Command-line entry point for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import create_server
from .pipeline import BiogasWellPipeline


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="landfill-biogas-well",
        description="Landfill vertical gas-well leachate micro-batch alignment toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run sample telemetry commit, parity check, and memory probe")
    p_demo.add_argument("--db", default=":memory:", help="SQLite ledger path (default: :memory:)")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=400, help="Total synthetic well readings")
    p_bench.add_argument("--batches", type=int, default=5, help="Number of commit batches")
    p_bench.add_argument("--db", default=":memory:", help="SQLite ledger path (default: :memory:)")

    p_fault = sub.add_parser(
        "fault-replay",
        help="Run six-regime parity and stale-fence / late-retraction fault replay",
    )
    p_fault.add_argument("--db", default=":memory:", help="SQLite ledger path (default: :memory:)")

    p_serve = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    p_serve.add_argument("--db", default=":memory:", help="SQLite WAL ledger file path")

    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    """Execute a CLI subcommand and return (exit_code, json_payload)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipeline = BiogasWellPipeline(db_path=args.db)
        try:
            payload = pipeline.run_demo()
            return 0, payload
        finally:
            pipeline.close()

    if args.command == "bench":
        pipeline = BiogasWellPipeline(db_path=args.db)
        try:
            payload = pipeline.run_bench(items=args.items, batches=args.batches)
            return 0, payload
        finally:
            pipeline.close()

    if args.command == "fault-replay":
        pipeline = BiogasWellPipeline(db_path=args.db)
        try:
            payload = pipeline.run_fault_replay()
            exit_code = 0 if payload.get("all_checks_passed") else 1
            return exit_code, payload
        finally:
            pipeline.close()

    if args.command == "serve":
        pipeline = BiogasWellPipeline(db_path=args.db)
        server, _ = create_server(host=args.host, port=args.port, pipeline=pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0, None

    return 2, {"error": f"unknown command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
