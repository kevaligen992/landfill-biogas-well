"""Data contracts for six-regime parity, linear-memory probes, and fault replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RegimeOutcome:
    """Numerical summary produced by running one batching/sharding regime."""

    regime: str
    active_wells: int
    quarantined_wells: int
    micro_batches: int
    fold_digest: str
    sum_grad_scaled: tuple[int, int, int, int]
    updated_weights: tuple[float, float, float, float]
    updated_bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime, "active_wells": self.active_wells,
            "quarantined_wells": self.quarantined_wells, "micro_batches": self.micro_batches,
            "fold_digest": self.fold_digest, "sum_grad_scaled": list(self.sum_grad_scaled),
            "updated_weights": list(self.updated_weights), "updated_bias": self.updated_bias,
        }


@dataclass(frozen=True)
class ParityReport:
    """Comparison across single, micro, full, shuffled, multi-cell, and padded regimes."""

    all_matched: bool
    baseline_digest: str
    max_weight_abs_diff: float
    max_grad_scaled_diff: int
    outcomes: tuple[RegimeOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_matched": self.all_matched, "baseline_digest": self.baseline_digest,
            "max_weight_abs_diff": self.max_weight_abs_diff,
            "max_grad_scaled_diff": self.max_grad_scaled_diff,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class MemoryProbeReport:
    """Linear O(N) memory verification metrics gathered via tracemalloc."""

    small_items: int
    large_items: int
    small_peak_kb: float
    large_peak_kb: float
    bytes_per_item_large: float
    growth_ratio: float
    expected_scale_factor: float
    within_linear_bound: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_items": self.small_items, "large_items": self.large_items,
            "small_peak_kb": round(self.small_peak_kb, 2), "large_peak_kb": round(self.large_peak_kb, 2),
            "bytes_per_item_large": round(self.bytes_per_item_large, 2),
            "growth_ratio": round(self.growth_ratio, 3),
            "expected_scale_factor": round(self.expected_scale_factor, 3),
            "within_linear_bound": self.within_linear_bound,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end fault replay verifying parity, retraction, idempotency, and fencing."""

    parity: ParityReport
    stale_accumulator_blocked: bool
    stale_guard_blocked: bool
    stale_ledger_blocked: bool
    idempotent_replay_verified: bool
    late_retraction_exact_match: bool
    retracted_tokens: tuple[str, ...]
    all_checks_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_checks_passed": self.all_checks_passed, "parity": self.parity.to_dict(),
            "stale_accumulator_blocked": self.stale_accumulator_blocked,
            "stale_guard_blocked": self.stale_guard_blocked,
            "stale_ledger_blocked": self.stale_ledger_blocked,
            "idempotent_replay_verified": self.idempotent_replay_verified,
            "late_retraction_exact_match": self.late_retraction_exact_match,
            "retracted_tokens": list(self.retracted_tokens),
        }


@dataclass(frozen=True)
class ShardFormOutcome:
    """One shard-split / arrival-order execution form of the adjudicated epoch."""

    form: str
    shard_count: int
    active_wells: int
    quarantined_wells: int
    fold_digest: str
    baseline_digest: str
    sum_grad_scaled: tuple[int, int, int, int]
    updated_weights: tuple[float, float, float, float]
    updated_bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "form": self.form,
            "shard_count": self.shard_count,
            "active_wells": self.active_wells,
            "quarantined_wells": self.quarantined_wells,
            "fold_digest": self.fold_digest,
            "baseline_digest": self.baseline_digest,
            "sum_grad_scaled": list(self.sum_grad_scaled),
            "updated_weights": list(self.updated_weights),
            "updated_bias": self.updated_bias,
        }


@dataclass(frozen=True)
class AdjudicationConsistencyReport:
    """Cross-shard / out-of-order / rollback-resume consistency for robust adjudication."""

    all_forms_consistent: bool
    baseline_digest: str
    canonical_fold_digest: str
    max_weight_abs_diff: float
    max_grad_scaled_diff: int
    forms: tuple[ShardFormOutcome, ...]
    baseline_protection: dict[str, dict[str, Any]]
    ledger_rollback_resume_consistent: bool
    ledger_reconstruction_consistent: bool
    adjudication_checkpoint_persisted: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "all_forms_consistent": self.all_forms_consistent,
            "baseline_digest": self.baseline_digest,
            "canonical_fold_digest": self.canonical_fold_digest,
            "max_weight_abs_diff": self.max_weight_abs_diff,
            "max_grad_scaled_diff": self.max_grad_scaled_diff,
            "ledger_rollback_resume_consistent": self.ledger_rollback_resume_consistent,
            "ledger_reconstruction_consistent": self.ledger_reconstruction_consistent,
            "adjudication_checkpoint_persisted": self.adjudication_checkpoint_persisted,
            "baseline_protection": self.baseline_protection,
            "forms": [f.to_dict() for f in self.forms],
        }
