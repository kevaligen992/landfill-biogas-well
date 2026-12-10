"""Data contracts for fixed-scale integer well folding and exact retraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FIXED_SCALE: int = 10_000_000_000


@dataclass(frozen=True)
class ScaledVector:
    """Four-channel fixed-scale 10^10 integer vector for gas-well alignment."""

    c0: int
    c1: int
    c2: int
    c3: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.c0, self.c1, self.c2, self.c3)

    def add(self, other: ScaledVector) -> ScaledVector:
        return ScaledVector(self.c0 + other.c0, self.c1 + other.c1, self.c2 + other.c2, self.c3 + other.c3)

    def sub(self, other: ScaledVector) -> ScaledVector:
        return ScaledVector(self.c0 - other.c0, self.c1 - other.c1, self.c2 - other.c2, self.c3 - other.c3)

    def decode(self, scale: int = FIXED_SCALE) -> tuple[float, float, float, float]:
        inv = float(scale)
        return (self.c0 / inv, self.c1 / inv, self.c2 / inv, self.c3 / inv)

    def to_list(self) -> list[int]:
        return [self.c0, self.c1, self.c2, self.c3]

    @classmethod
    def zero(cls) -> ScaledVector:
        return cls(0, 0, 0, 0)

    @classmethod
    def from_sequence(cls, values: tuple[int, ...] | list[int]) -> ScaledVector:
        if len(values) != 4:
            raise ValueError("ScaledVector requires exactly 4 integer channels")
        return cls(int(values[0]), int(values[1]), int(values[2]), int(values[3]))


@dataclass(frozen=True)
class WellContribution:
    """Exact fixed-scale integer contribution receipt for one active well reading."""

    well_token: str
    cell_id: str
    well_id: str
    sample_day: int
    sample_seq: int
    weight_scaled: int
    features_scaled: ScaledVector
    grad_scaled: ScaledVector
    yield_scaled: int
    waste_age_scaled: int

    def canonical_key(self) -> tuple[str, str, int, int]:
        return (self.cell_id, self.well_id, self.sample_day, self.sample_seq)

    def to_dict(self) -> dict[str, Any]:
        return {
            "well_token": self.well_token, "cell_id": self.cell_id, "well_id": self.well_id,
            "sample_day": self.sample_day, "sample_seq": self.sample_seq,
            "weight_scaled": self.weight_scaled, "features_scaled": self.features_scaled.to_list(),
            "grad_scaled": self.grad_scaled.to_list(), "yield_scaled": self.yield_scaled,
            "waste_age_scaled": self.waste_age_scaled,
        }


@dataclass(frozen=True)
class CellFoldState:
    """Order-invariant fixed-scale folded state across one or more landfill cells."""

    scope_id: str
    active_wells: int
    total_weight_scaled: int
    sum_features_scaled: ScaledVector
    sum_grad_scaled: ScaledVector
    sum_yield_scaled: int
    sum_waste_age_scaled: int
    fold_digest: str
    contributions: tuple[WellContribution, ...]

    def mean_features(self) -> tuple[float, float, float, float]:
        if self.total_weight_scaled <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        d = float(self.total_weight_scaled)
        return (self.sum_features_scaled.c0 / d, self.sum_features_scaled.c1 / d, self.sum_features_scaled.c2 / d, self.sum_features_scaled.c3 / d)

    def mean_grad(self) -> tuple[float, float, float, float]:
        if self.total_weight_scaled <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        d = float(self.total_weight_scaled)
        return (self.sum_grad_scaled.c0 / d, self.sum_grad_scaled.c1 / d, self.sum_grad_scaled.c2 / d, self.sum_grad_scaled.c3 / d)

    def mean_yield(self) -> float:
        return 0.0 if self.total_weight_scaled <= 0 else self.sum_yield_scaled / float(self.total_weight_scaled)

    def mean_waste_age(self) -> float:
        return 0.0 if self.total_weight_scaled <= 0 else self.sum_waste_age_scaled / float(self.total_weight_scaled)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id, "active_wells": self.active_wells,
            "total_weight_scaled": self.total_weight_scaled,
            "sum_features_scaled": self.sum_features_scaled.to_list(),
            "sum_grad_scaled": self.sum_grad_scaled.to_list(),
            "sum_yield_scaled": self.sum_yield_scaled, "sum_waste_age_scaled": self.sum_waste_age_scaled,
            "mean_yield": self.mean_yield(), "mean_grad": list(self.mean_grad()),
            "fold_digest": self.fold_digest,
        }


@dataclass(frozen=True)
class RetractionDelta:
    """Exact integer delta removed during late-well retraction."""

    retracted_tokens: tuple[str, ...]
    removed_wells: int
    removed_weight_scaled: int
    removed_features_scaled: ScaledVector
    removed_grad_scaled: ScaledVector
    removed_yield_scaled: int
    removed_waste_age_scaled: int
    before_digest: str
    after_digest: str
