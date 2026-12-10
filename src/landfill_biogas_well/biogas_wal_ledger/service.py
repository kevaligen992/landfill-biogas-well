"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE locking and fence isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from ..flare_shard_fold.contracts import CellFoldState, ScaledVector, WellContribution
from ..intrusion_guard.contracts import QuarantineHold
from ..methane_grad_acc.contracts import YieldModelWeights
from .contracts import (
    CommitReceipt,
    EpochRecord,
    LedgerConflictError,
    RetractResult,
    RollbackResult,
)

SCHEMA_STMTS = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), active_epoch_version INTEGER NOT NULL, fence_generation INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS biogas_epochs (epoch_version INTEGER PRIMARY KEY, fence_generation INTEGER NOT NULL, batch_key TEXT NOT NULL UNIQUE, fold_digest TEXT NOT NULL, active_wells INTEGER NOT NULL, quarantined_wells INTEGER NOT NULL, total_weight_scaled INTEGER NOT NULL, sum_grad_json TEXT NOT NULL, weights_json TEXT NOT NULL, status TEXT NOT NULL, note TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS well_commits (commit_id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, batch_key TEXT NOT NULL, well_token TEXT NOT NULL, cell_id TEXT NOT NULL, well_id TEXT NOT NULL, sample_day INTEGER NOT NULL, sample_seq INTEGER NOT NULL, weight_scaled INTEGER NOT NULL, features_json TEXT NOT NULL, grad_json TEXT NOT NULL, yield_scaled INTEGER NOT NULL, waste_age_scaled INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1, retract_reason TEXT NOT NULL DEFAULT '')",
    "CREATE INDEX IF NOT EXISTS idx_well_commits_token ON well_commits(well_token, active)",
    "CREATE TABLE IF NOT EXISTS intrusion_holds (hold_id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, fence_generation INTEGER NOT NULL, well_token TEXT NOT NULL, cell_id TEXT NOT NULL, well_id TEXT NOT NULL, o2_pct REAL NOT NULL, hazard_logit REAL NOT NULL, reason TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1)",
    "CREATE TABLE IF NOT EXISTS cell_adjudication_checkpoints (checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, batch_key TEXT NOT NULL, report_digest TEXT NOT NULL, cell_count INTEGER NOT NULL, extreme_count INTEGER NOT NULL, report_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_adjudication_epoch ON cell_adjudication_checkpoints(epoch_version)",
)

INSERT_EPOCH_SQL = (
    "INSERT INTO biogas_epochs (epoch_version, fence_generation, batch_key, fold_digest, "
    "active_wells, quarantined_wells, total_weight_scaled, sum_grad_json, weights_json, "
    "status, note, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
INSERT_WELL_SQL = (
    "INSERT INTO well_commits (epoch_version, batch_key, well_token, cell_id, well_id, "
    "sample_day, sample_seq, weight_scaled, features_json, grad_json, yield_scaled, "
    "waste_age_scaled, active, retract_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, '')"
)
INSERT_HOLD_SQL = (
    "INSERT INTO intrusion_holds (epoch_version, fence_generation, well_token, cell_id, "
    "well_id, o2_pct, hazard_logit, reason, active) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)"
)
INSERT_ADJUDICATION_SQL = (
    "INSERT INTO cell_adjudication_checkpoints (epoch_version, batch_key, report_digest, "
    "cell_count, extreme_count, report_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?)"
)


class BiogasWalLedgerService:
    """Persists gas-well epoch commits, intrusion holds, retractions, and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(mode_row[0]).lower() if mode_row else "memory"
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in SCHEMA_STMTS:
                    self._conn.execute(stmt)
                row = self._conn.execute("SELECT active_epoch_version FROM ledger_meta WHERE singleton_id = 1").fetchone()
                if row is None:
                    now_ms = int(time.time() * 1000)
                    genesis = YieldModelWeights(epoch_version=0, fence_generation=0)
                    self._conn.execute("INSERT INTO ledger_meta (singleton_id, active_epoch_version, fence_generation) VALUES (1, 0, 0)")
                    self._conn.execute(
                        INSERT_EPOCH_SQL,
                        (0, 0, "__genesis__", "genesis", 0, 0, 0, json.dumps([0, 0, 0, 0]), json.dumps(genesis.to_dict()), "committed", "initial baseline", now_ms),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            return mode

    def current_head(self) -> tuple[int, int, YieldModelWeights]:
        """Return (active_epoch_version, fence_generation, active_weights)."""
        with self._lock:
            meta = self._conn.execute("SELECT active_epoch_version, fence_generation FROM ledger_meta WHERE singleton_id = 1").fetchone()
            epoch_v, fence_g = int(meta["active_epoch_version"]), int(meta["fence_generation"])
            ep = self._conn.execute("SELECT weights_json FROM biogas_epochs WHERE epoch_version = ?", (epoch_v,)).fetchone()
            w = YieldModelWeights.from_dict(json.loads(ep["weights_json"]))
            synced = YieldModelWeights(w.w0_vacuum, w.w1_ratio, w.w2_leachate, w.w3_flow, w.bias, epoch_v, fence_g)
            return epoch_v, fence_g, synced

    def _row_to_epoch(self, row: sqlite3.Row) -> EpochRecord:
        g = json.loads(row["sum_grad_json"])
        return EpochRecord(
            epoch_version=int(row["epoch_version"]), fence_generation=int(row["fence_generation"]),
            batch_key=str(row["batch_key"]), fold_digest=str(row["fold_digest"]),
            active_wells=int(row["active_wells"]), quarantined_wells=int(row["quarantined_wells"]),
            total_weight_scaled=int(row["total_weight_scaled"]),
            sum_grad_scaled=(int(g[0]), int(g[1]), int(g[2]), int(g[3])),
            weights=YieldModelWeights.from_dict(json.loads(row["weights_json"])),
            status=str(row["status"]), note=str(row["note"]), created_at_ms=int(row["created_at_ms"]),
        )

    def commit_epoch(
        self,
        batch_key: str,
        expected_epoch_version: int,
        expected_fence_generation: int,
        fold_state: CellFoldState,
        updated_weights: YieldModelWeights,
        quarantine_holds: Sequence[QuarantineHold] = (),
        note: str = "",
        adjudication_checkpoint: dict[str, Any] | None = None,
    ) -> CommitReceipt:
        """Persist an epoch checkpoint with BEGIN IMMEDIATE optimistic locking and idempotency."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM biogas_epochs WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    rec = self._row_to_epoch(existing)
                    return CommitReceipt(rec.epoch_version, rec.fence_generation, rec.batch_key, rec.fold_digest, rec.active_wells, rec.quarantined_wells, True, rec.weights)

                meta = self._conn.execute("SELECT active_epoch_version, fence_generation FROM ledger_meta WHERE singleton_id = 1").fetchone()
                cur_epoch, cur_fence = int(meta["active_epoch_version"]), int(meta["fence_generation"])
                if expected_epoch_version != cur_epoch:
                    raise LedgerConflictError(f"optimistic lock conflict: expected epoch {expected_epoch_version}, current {cur_epoch}")
                if expected_fence_generation != cur_fence:
                    raise LedgerConflictError(f"fence conflict: expected generation {expected_fence_generation}, current {cur_fence}")

                max_row = self._conn.execute("SELECT COALESCE(MAX(epoch_version), 0) AS mx FROM biogas_epochs").fetchone()
                next_epoch = max(cur_epoch + 1, int(max_row["mx"]) + 1)
                pw = YieldModelWeights(updated_weights.w0_vacuum, updated_weights.w1_ratio, updated_weights.w2_leachate, updated_weights.w3_flow, updated_weights.bias, next_epoch, cur_fence)
                now_ms = int(time.time() * 1000)

                self._conn.execute(
                    INSERT_EPOCH_SQL,
                    (next_epoch, cur_fence, batch_key, fold_state.fold_digest, fold_state.active_wells, len(quarantine_holds), fold_state.total_weight_scaled, json.dumps(fold_state.sum_grad_scaled.to_list()), json.dumps(pw.to_dict()), "committed", note or "batch commit", now_ms),
                )
                for c in fold_state.contributions:
                    self._conn.execute(
                        INSERT_WELL_SQL,
                        (next_epoch, batch_key, c.well_token, c.cell_id, c.well_id, c.sample_day, c.sample_seq, c.weight_scaled, json.dumps(c.features_scaled.to_list()), json.dumps(c.grad_scaled.to_list()), c.yield_scaled, c.waste_age_scaled),
                    )
                for h in quarantine_holds:
                    self._conn.execute(INSERT_HOLD_SQL, (next_epoch, cur_fence, h.well_token, h.cell_id, h.well_id, h.o2_pct, h.hazard_logit, h.reason))

                adjudication_digest = ""
                if adjudication_checkpoint is not None:
                    adjudication_digest = str(
                        adjudication_checkpoint.get("digest")
                        or adjudication_checkpoint.get("report_digest")
                        or ""
                    )
                    cell_count = int(adjudication_checkpoint.get("cell_count", 0) or 0)
                    extreme_count = int(adjudication_checkpoint.get("extreme_count", 0) or 0)
                    report_json = adjudication_checkpoint.get("report_json")
                    if not isinstance(report_json, str):
                        report_payload = adjudication_checkpoint.get("report")
                        report_json = json.dumps(
                            report_payload if report_payload is not None else {"digest": adjudication_digest},
                            ensure_ascii=False, sort_keys=True,
                        )
                    self._conn.execute(
                        INSERT_ADJUDICATION_SQL,
                        (next_epoch, batch_key, adjudication_digest, cell_count, extreme_count, report_json, now_ms),
                    )

                self._conn.execute("UPDATE ledger_meta SET active_epoch_version = ? WHERE singleton_id = 1", (next_epoch,))
                self._conn.execute("COMMIT")
                return CommitReceipt(next_epoch, cur_fence, batch_key, fold_state.fold_digest, fold_state.active_wells, len(quarantine_holds), False, pw, adjudication_digest)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def retract_wells(self, well_tokens: Sequence[str], reason: str = "late_well_retraction") -> RetractResult:
        """Retract committed wells atomically, recompute integer totals, and bump fence generation."""
        targets = [str(tok).strip() for tok in well_tokens if str(tok).strip()]
        if not targets:
            raise ValueError("at least one well_token or well_id is required for retraction")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                meta = self._conn.execute("SELECT active_epoch_version, fence_generation FROM ledger_meta WHERE singleton_id = 1").fetchone()
                cur_epoch, new_fence = int(meta["active_epoch_version"]), int(meta["fence_generation"]) + 1
                ph = ",".join("?" for _ in targets)
                matched = self._conn.execute(
                    f"SELECT commit_id, well_token FROM well_commits WHERE active = 1 AND (well_token IN ({ph}) OR well_id IN ({ph})) ORDER BY cell_id, well_id, sample_day, sample_seq",
                    targets + targets,
                ).fetchall()
                retracted_tokens = tuple(str(r["well_token"]) for r in matched)
                if matched:
                    cids = [int(r["commit_id"]) for r in matched]
                    id_ph = ",".join("?" for _ in cids)
                    self._conn.execute(f"UPDATE well_commits SET active = 0, retract_reason = ? WHERE commit_id IN ({id_ph})", [reason] + cids)

                rem_rows = self._conn.execute(
                    "SELECT well_token, weight_scaled, features_json, grad_json, yield_scaled, waste_age_scaled FROM well_commits WHERE active = 1 ORDER BY cell_id, well_id, sample_day, sample_seq"
                ).fetchall()
                rem_w, rem_y, rem_a = 0, 0, 0
                rem_f, rem_g = ScaledVector.zero(), ScaledVector.zero()
                rem_tokens: list[str] = []
                for r in rem_rows:
                    rem_w += int(r["weight_scaled"])
                    rem_f = rem_f.add(ScaledVector.from_sequence(json.loads(r["features_json"])))
                    rem_g = rem_g.add(ScaledVector.from_sequence(json.loads(r["grad_json"])))
                    rem_y += int(r["yield_scaled"])
                    rem_a += int(r["waste_age_scaled"])
                    rem_tokens.append(str(r["well_token"]))

                digest_raw = json.dumps(
                    {"active_wells": len(rem_rows), "total_weight_scaled": rem_w, "sum_features_scaled": rem_f.to_list(), "sum_grad_scaled": rem_g.to_list(), "sum_yield_scaled": rem_y, "sum_waste_age_scaled": rem_a, "tokens": rem_tokens},
                    sort_keys=True, separators=(",", ":"),
                ).encode("utf-8")
                after_digest = hashlib.sha256(digest_raw).hexdigest()[:24]

                cur_ep = self._conn.execute("SELECT weights_json FROM biogas_epochs WHERE epoch_version = ?", (cur_epoch,)).fetchone()
                cw = YieldModelWeights.from_dict(json.loads(cur_ep["weights_json"]))
                max_row = self._conn.execute("SELECT COALESCE(MAX(epoch_version), 0) AS mx FROM biogas_epochs").fetchone()
                new_epoch = max(cur_epoch + 1, int(max_row["mx"]) + 1)
                rw = YieldModelWeights(cw.w0_vacuum, cw.w1_ratio, cw.w2_leachate, cw.w3_flow, cw.bias, new_epoch, new_fence)
                self._conn.execute(
                    INSERT_EPOCH_SQL,
                    (new_epoch, new_fence, f"__retract_e{new_epoch}_f{new_fence}__", after_digest, len(rem_rows), 0, rem_w, json.dumps(rem_g.to_list()), json.dumps(rw.to_dict()), "retracted", f"{reason}: {len(retracted_tokens)} wells", int(time.time() * 1000)),
                )
                self._conn.execute("UPDATE ledger_meta SET active_epoch_version = ?, fence_generation = ? WHERE singleton_id = 1", (new_epoch, new_fence))
                self._conn.execute("COMMIT")
                return RetractResult(retracted_tokens, len(retracted_tokens), new_epoch, new_fence, len(rem_rows), rem_w, rem_g.as_tuple(), after_digest)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def rollback_to_epoch(self, target_epoch_version: int, reason: str = "operator_rollback") -> RollbackResult:
        """Roll back ledger head to target_epoch_version and bump fence_generation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                meta = self._conn.execute("SELECT active_epoch_version, fence_generation FROM ledger_meta WHERE singleton_id = 1").fetchone()
                prev_epoch, new_fence = int(meta["active_epoch_version"]), int(meta["fence_generation"]) + 1
                target_row = self._conn.execute("SELECT * FROM biogas_epochs WHERE epoch_version = ?", (target_epoch_version,)).fetchone()
                if target_row is None:
                    raise LedgerConflictError(f"target epoch {target_epoch_version} does not exist")
                if target_epoch_version > prev_epoch:
                    raise LedgerConflictError(f"cannot rollback forward from {prev_epoch} to {target_epoch_version}")

                sup_cur = self._conn.execute("UPDATE biogas_epochs SET status = 'rolled_back', note = ? WHERE epoch_version > ? AND status != 'rolled_back'", (reason, target_epoch_version))
                deact_cur = self._conn.execute("UPDATE well_commits SET active = 0, retract_reason = ? WHERE epoch_version > ? AND active = 1", (f"rollback:{reason}", target_epoch_version))
                self._conn.execute("UPDATE intrusion_holds SET active = 0 WHERE epoch_version > ? AND active = 1", (target_epoch_version,))
                self._conn.execute("UPDATE ledger_meta SET active_epoch_version = ?, fence_generation = ? WHERE singleton_id = 1", (target_epoch_version, new_fence))
                self._conn.execute("COMMIT")

                rw = YieldModelWeights.from_dict(json.loads(target_row["weights_json"]))
                restored = YieldModelWeights(rw.w0_vacuum, rw.w1_ratio, rw.w2_leachate, rw.w3_flow, rw.bias, target_epoch_version, new_fence)
                return RollbackResult(target_epoch_version, prev_epoch, new_fence, int(sup_cur.rowcount), int(deact_cur.rowcount), restored)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def list_epochs(self, include_rolled_back: bool = True) -> list[EpochRecord]:
        """List persisted epochs ordered by epoch_version ascending."""
        with self._lock:
            sql = "SELECT * FROM biogas_epochs ORDER BY epoch_version ASC" if include_rolled_back else "SELECT * FROM biogas_epochs WHERE status != 'rolled_back' ORDER BY epoch_version ASC"
            return [self._row_to_epoch(row) for row in self._conn.execute(sql).fetchall()]

    def list_intrusion_holds(self, active_only: bool = True) -> list[dict[str, object]]:
        """Query recorded air-intrusion quarantine holds."""
        with self._lock:
            sql = "SELECT * FROM intrusion_holds WHERE active = 1 ORDER BY hold_id ASC" if active_only else "SELECT * FROM intrusion_holds ORDER BY hold_id ASC"
            return [dict(row) for row in self._conn.execute(sql).fetchall()]

    def list_adjudication_checkpoints(self, epoch_version: int | None = None) -> list[dict[str, object]]:
        """Query persisted cell baseline adjudication checkpoints."""
        with self._lock:
            if epoch_version is None:
                sql = "SELECT * FROM cell_adjudication_checkpoints ORDER BY checkpoint_id ASC"
                rows = self._conn.execute(sql).fetchall()
            else:
                sql = "SELECT * FROM cell_adjudication_checkpoints WHERE epoch_version = ? ORDER BY checkpoint_id ASC"
                rows = self._conn.execute(sql, (epoch_version,)).fetchall()
            result: list[dict[str, object]] = []
            for row in rows:
                item = dict(row)
                try:
                    item["report"] = json.loads(str(item.pop("report_json", "{}")))
                except (ValueError, TypeError):
                    item["report"] = {}
                result.append(item)
            return result

    def get_active_contributions(self) -> tuple[WellContribution, ...]:
        """Reconstruct active WellContribution tuples currently committed in the ledger."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT well_token, cell_id, well_id, sample_day, sample_seq, weight_scaled, features_json, grad_json, yield_scaled, waste_age_scaled FROM well_commits WHERE active = 1 ORDER BY cell_id, well_id, sample_day, sample_seq"
            ).fetchall()
            return tuple(
                WellContribution(
                    str(r["well_token"]), str(r["cell_id"]), str(r["well_id"]),
                    int(r["sample_day"]), int(r["sample_seq"]), int(r["weight_scaled"]),
                    ScaledVector.from_sequence(json.loads(r["features_json"])),
                    ScaledVector.from_sequence(json.loads(r["grad_json"])),
                    int(r["yield_scaled"]), int(r["waste_age_scaled"]),
                )
                for r in rows
            )
