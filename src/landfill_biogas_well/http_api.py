"""Standard-library ThreadingHTTPServer API for landfill gas-well batch alignment."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .biogas_wal_ledger import LedgerConflictError
from .intrusion_guard import GuardFenceError
from .methane_grad_acc import StaleEpochError
from .pipeline import BiogasWellPipeline
from .well_cell_intake import CellSliceConfig

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL ledger status"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP routes"},
    {"method": "POST", "path": "/api/v1/wells/commit", "summary": "Commit vertical gas-well micro-batch"},
    {"method": "GET", "path": "/api/v1/wells/epochs", "summary": "Inspect persisted epochs and active holds"},
    {"method": "POST", "path": "/api/v1/wells/rollback", "summary": "Roll back to an earlier epoch checkpoint"},
    {"method": "POST", "path": "/api/v1/wells/retract", "summary": "Retract late or faulty committed wells"},
    {"method": "POST", "path": "/api/v1/cells/adjudicate", "summary": "Robust per-cell baseline adjudication for extreme leakage wells"},
    {"method": "POST", "path": "/api/v1/cells/adjudication-replay", "summary": "Cross-shard/order/rollback adjudication consistency suite"},
)


class BiogasRouter:
    """Transport-agnostic JSON request router backing the ThreadingHTTPServer handler."""

    def __init__(self, pipeline: BiogasWellPipeline) -> None:
        self._pipeline = pipeline

    def _parse_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        decoded = json.loads(body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method and path to the domain pipeline and return (status, payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                epoch_v, fence_g, _ = self._pipeline.ledger.current_head()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "landfill_biogas_well",
                    "epoch_version": epoch_v,
                    "fence_generation": fence_g,
                    "journal_mode": self._pipeline.ledger.journal_mode,
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {
                    "service": "landfill_biogas_well",
                    "routes": list(ROUTE_CATALOG),
                }

            if verb == "GET" and path == "/api/v1/wells/epochs":
                include_rb_raw = query.get("include_rolled_back", ["true"])[0].lower()
                include_rb = include_rb_raw not in {"0", "false", "no"}
                return int(HTTPStatus.OK), self._pipeline.list_epochs(include_rolled_back=include_rb)

            if verb == "POST" and path == "/api/v1/wells/commit":
                payload = self._parse_json(body)
                readings = payload.get("readings")
                if not isinstance(readings, list) or not readings:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "bad_request",
                        "detail": "readings must be a non-empty JSON list",
                    }
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "bad_request",
                        "detail": "batch_key is required",
                    }
                result = self._pipeline.commit_batch(
                    raw_readings=readings,
                    batch_key=batch_key,
                    cutoff_day=int(payload.get("cutoff_day", 120)),
                    lookback_days=int(payload.get("lookback_days", 30)),
                    micro_batch_size=int(payload.get("micro_batch_size", 4)),
                    expected_epoch_version=payload.get("expected_epoch_version"),
                    expected_fence_generation=payload.get("expected_fence_generation"),
                    note=str(payload.get("note", "")),
                    baseline_mode=str(payload.get("baseline_mode", "robust")),
                    include_adjudication_decisions=bool(
                        payload.get("include_adjudication_decisions", False)
                    ),
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/cells/adjudicate":
                payload = self._parse_json(body)
                readings = payload.get("readings")
                if not isinstance(readings, list) or not readings:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "bad_request",
                        "detail": "readings must be a non-empty JSON list",
                    }
                parsed = [self._pipeline.intake.parse_reading(item) for item in readings]
                slice_cfg = CellSliceConfig(
                    cutoff_day=int(payload.get("cutoff_day", 120)),
                    lookback_days=int(payload.get("lookback_days", 30)),
                )
                intake_slice = self._pipeline.intake.slice_window(parsed, slice_cfg)
                report = self._pipeline.adjudicator.adjudicate_slice(intake_slice)
                include_decisions = bool(payload.get("include_decisions", False))
                return int(HTTPStatus.OK), {
                    "adjudication": report.to_dict(include_decisions=include_decisions),
                    "mask_audit": intake_slice.audit.to_dict(),
                }

            if verb == "POST" and path == "/api/v1/cells/adjudication-replay":
                payload = self._parse_json(body)
                result = self._pipeline.run_adjudication_consistency(
                    n_healthy=int(payload.get("n_healthy", 80)),
                    n_leak=int(payload.get("n_leak", 8)),
                    seed=int(payload.get("seed", 20261210)),
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/wells/rollback":
                payload = self._parse_json(body)
                if "target_epoch_version" not in payload:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "bad_request",
                        "detail": "target_epoch_version is required",
                    }
                result = self._pipeline.rollback_epoch(
                    target_epoch_version=int(payload["target_epoch_version"]),
                    reason=str(payload.get("reason", "api_rollback")),
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/wells/retract":
                payload = self._parse_json(body)
                tokens = payload.get("well_tokens")
                if not isinstance(tokens, list) or not tokens:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "bad_request",
                        "detail": "well_tokens must be a non-empty JSON list",
                    }
                result = self._pipeline.retract_wells(
                    well_tokens=[str(t) for t in tokens],
                    reason=str(payload.get("reason", "api_retraction")),
                )
                return int(HTTPStatus.OK), result

            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "detail": f"route {verb} {path} not found",
            }
        except (LedgerConflictError, StaleEpochError, GuardFenceError) as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": "conflict",
                "detail": str(exc),
            }
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": "bad_request",
                "detail": str(exc),
            }


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    pipeline: BiogasWellPipeline | None = None,
) -> tuple[ThreadingHTTPServer, BiogasWellPipeline]:
    """Instantiate a ThreadingHTTPServer bound to a BiogasRouter and pipeline."""
    active_pipeline = pipeline or BiogasWellPipeline(db_path=":memory:")
    router = BiogasRouter(active_pipeline)

    class BiogasRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, payload = router.dispatch("GET", self.path)
            self._send_json(code, payload)

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_len) if content_len > 0 else b""
            code, payload = router.dispatch("POST", self.path, body)
            self._send_json(code, payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), BiogasRequestHandler)
    return server, active_pipeline
