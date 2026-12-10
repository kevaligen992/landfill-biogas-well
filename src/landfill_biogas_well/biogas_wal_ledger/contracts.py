"""Data contracts for SQLite WAL epoch checkpoints, idempotent commits, and rollbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..methane_grad_acc.contracts import YieldModelWeights


class LedgerConflictError(RuntimeError):
    """Raised when optimistic epoch version or fence generation validation fails."""


@dataclass(frozen=True)
class EpochRecord:
    """Persisted checkpoint row in biogas_epochs."""

    epoch_version: int
    fence_generation: int
    batch_key: str
    fold_digest: str
    active_wells: int
    quarantined_wells: int
    total_weight_scaled: int
    sum_grad_scaled: tuple[int, int, int, int]
    weights: YieldModelWeights
    status: str
    note: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_version": self.epoch_version, "fence_generation": self.fence_generation,
            "batch_key": self.batch_key, "fold_digest": self.fold_digest,
            "active_wells": self.active_wells, "quarantined_wells": self.quarantined_wells,
            "total_weight_scaled": self.total_weight_scaled,
            "sum_grad_scaled": list(self.sum_grad_scaled),
            "weights": self.weights.to_dict(), "status": self.status,
            "note": self.note, "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class CommitReceipt:
    """Result of committing a folded well batch to the WAL ledger."""

    epoch_version: int
    fence_generation: int
    batch_key: str
    fold_digest: str
    committed_wells: int
    quarantined_holds: int
    idempotent_replay: bool
    weights: YieldModelWeights
    adjudication_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_version": self.epoch_version, "fence_generation": self.fence_generation,
            "batch_key": self.batch_key, "fold_digest": self.fold_digest,
            "committed_wells": self.committed_wells, "quarantined_holds": self.quarantined_holds,
            "idempotent_replay": self.idempotent_replay, "weights": self.weights.to_dict(),
            "adjudication_digest": self.adjudication_digest,
        }


@dataclass(frozen=True)
class RetractResult:
    """Result of retracting committed late/faulty wells and advancing fence generation."""

    retracted_tokens: tuple[str, ...]
    retracted_count: int
    new_epoch_version: int
    new_fence_generation: int
    remaining_active_wells: int
    remaining_weight_scaled: int
    remaining_grad_scaled: tuple[int, int, int, int]
    after_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "retracted_tokens": list(self.retracted_tokens), "retracted_count": self.retracted_count,
            "new_epoch_version": self.new_epoch_version, "new_fence_generation": self.new_fence_generation,
            "remaining_active_wells": self.remaining_active_wells,
            "remaining_weight_scaled": self.remaining_weight_scaled,
            "remaining_grad_scaled": list(self.remaining_grad_scaled), "after_digest": self.after_digest,
        }


@dataclass(frozen=True)
class RollbackResult:
    """Result of rolling back to an earlier epoch checkpoint with fence bump."""

    target_epoch_version: int
    previous_epoch_version: int
    new_fence_generation: int
    superseded_epochs: int
    deactivated_wells: int
    restored_weights: YieldModelWeights

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_epoch_version": self.target_epoch_version,
            "previous_epoch_version": self.previous_epoch_version,
            "new_fence_generation": self.new_fence_generation,
            "superseded_epochs": self.superseded_epochs,
            "deactivated_wells": self.deactivated_wells,
            "restored_weights": self.restored_weights.to_dict(),
        }
