"""Data contracts for micro-batch methane yield gradient accumulation and fencing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..flare_shard_fold.contracts import ScaledVector


class StaleEpochError(RuntimeError):
    """Raised when a micro-batch accumulator presents an outdated epoch or fence generation."""


@dataclass(frozen=True)
class GradAccConfig:
    """Hyperparameters governing learning rate, L2 norm cap, and waste-age decay."""

    base_learning_rate: float = 0.05
    l2_norm_cap: float = 2.5
    waste_age_half_life_years: float = 12.0
    epoch_decay_rate: float = 0.04
    weight_decay: float = 1e-4
    min_effective_lr: float = 1e-4


@dataclass(frozen=True)
class YieldModelWeights:
    """Four-channel linear gas-yield regression weights plus epoch metadata."""

    w0_vacuum: float = 0.85
    w1_ratio: float = 1.20
    w2_leachate: float = -0.45
    w3_flow: float = 1.65
    bias: float = 28.0
    epoch_version: int = 0
    fence_generation: int = 0

    def weight_tuple(self) -> tuple[float, float, float, float]:
        return (self.w0_vacuum, self.w1_ratio, self.w2_leachate, self.w3_flow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": [self.w0_vacuum, self.w1_ratio, self.w2_leachate, self.w3_flow],
            "bias": self.bias,
            "epoch_version": self.epoch_version,
            "fence_generation": self.fence_generation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> YieldModelWeights:
        weights = data.get("weights", [0.85, 1.20, -0.45, 1.65])
        return cls(
            w0_vacuum=float(weights[0]),
            w1_ratio=float(weights[1]),
            w2_leachate=float(weights[2]),
            w3_flow=float(weights[3]),
            bias=float(data.get("bias", 28.0)),
            epoch_version=int(data.get("epoch_version", 0)),
            fence_generation=int(data.get("fence_generation", 0)),
        )


@dataclass
class MicroGradAccumulator:
    """Mutable epoch-scoped exact integer buffer collecting micro-batch fold states."""

    epoch_version: int
    fence_generation: int
    micro_batches_seen: int = 0
    active_wells: int = 0
    total_weight_scaled: int = 0
    sum_grad_scaled: ScaledVector = ScaledVector.zero()
    sum_features_scaled: ScaledVector = ScaledVector.zero()
    sum_yield_scaled: int = 0
    sum_waste_age_scaled: int = 0
    finalized: bool = False


@dataclass(frozen=True)
class EpochUpdateResult:
    """Outcome of applying unified L2 clipping, waste-age decay, and parameter step."""

    previous_weights: YieldModelWeights
    updated_weights: YieldModelWeights
    raw_grad: tuple[float, float, float, float]
    clipped_grad: tuple[float, float, float, float]
    raw_grad_norm: float
    was_clipped: bool
    waste_age_decay_factor: float
    effective_lr: float
    active_wells: int
    micro_batches_accumulated: int
    mean_waste_age_years: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_version": self.updated_weights.epoch_version,
            "fence_generation": self.updated_weights.fence_generation,
            "updated_weights": self.updated_weights.to_dict(),
            "raw_grad": list(self.raw_grad),
            "clipped_grad": list(self.clipped_grad),
            "raw_grad_norm": self.raw_grad_norm,
            "was_clipped": self.was_clipped,
            "waste_age_decay_factor": self.waste_age_decay_factor,
            "effective_lr": self.effective_lr,
            "active_wells": self.active_wells,
            "micro_batches_accumulated": self.micro_batches_accumulated,
            "mean_waste_age_years": self.mean_waste_age_years,
        }
