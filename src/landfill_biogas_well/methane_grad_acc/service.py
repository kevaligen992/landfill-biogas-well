"""Micro-batch gradient accumulator with unified L2 clipping and epoch fencing."""

from __future__ import annotations

import math

from ..flare_shard_fold.contracts import CellFoldState
from .contracts import (
    EpochUpdateResult,
    GradAccConfig,
    MicroGradAccumulator,
    StaleEpochError,
    YieldModelWeights,
)


class MethaneGradAccService:
    """Accumulates exact micro-batch gradients and applies unified epoch updates."""

    def __init__(
        self,
        config: GradAccConfig | None = None,
        initial_weights: YieldModelWeights | None = None,
    ) -> None:
        self._config = config or GradAccConfig()
        self._weights = initial_weights or YieldModelWeights()
        self._active_fence_generation = self._weights.fence_generation

    @property
    def config(self) -> GradAccConfig:
        return self._config

    @property
    def weights(self) -> YieldModelWeights:
        return self._weights

    @property
    def active_fence_generation(self) -> int:
        return self._active_fence_generation

    def sync_state(self, weights: YieldModelWeights, fence_generation: int) -> None:
        """Synchronize model weights and epoch fence generation from the WAL ledger."""
        if fence_generation < self._active_fence_generation:
            raise StaleEpochError(f"cannot downgrade fence generation {fence_generation} < {self._active_fence_generation}")
        self._active_fence_generation = fence_generation
        self._weights = YieldModelWeights(
            weights.w0_vacuum, weights.w1_ratio, weights.w2_leachate, weights.w3_flow,
            weights.bias, weights.epoch_version, fence_generation,
        )

    def invalidate_on_rollback(self, restored_weights: YieldModelWeights, new_fence_generation: int) -> None:
        """Advance fence generation during rollback to isolate stale in-flight accumulators."""
        if new_fence_generation <= self._active_fence_generation:
            new_fence_generation = self._active_fence_generation + 1
        self._active_fence_generation = new_fence_generation
        self._weights = YieldModelWeights(
            restored_weights.w0_vacuum, restored_weights.w1_ratio, restored_weights.w2_leachate,
            restored_weights.w3_flow, restored_weights.bias, restored_weights.epoch_version, new_fence_generation,
        )

    def begin_epoch(self, expected_epoch_version: int | None = None) -> MicroGradAccumulator:
        """Start a fenced micro-batch accumulator bound to the current epoch and generation."""
        if expected_epoch_version is not None and expected_epoch_version != self._weights.epoch_version:
            raise StaleEpochError(f"stale epoch version: expected {self._weights.epoch_version}, got {expected_epoch_version}")
        return MicroGradAccumulator(self._weights.epoch_version, self._active_fence_generation)

    def _assert_fenced(self, accumulator: MicroGradAccumulator) -> None:
        if accumulator.finalized:
            raise StaleEpochError("accumulator has already been finalized")
        if accumulator.fence_generation != self._active_fence_generation:
            raise StaleEpochError(f"accumulator fence {accumulator.fence_generation} != active fence {self._active_fence_generation}")
        if accumulator.epoch_version != self._weights.epoch_version:
            raise StaleEpochError(f"accumulator epoch {accumulator.epoch_version} != current epoch {self._weights.epoch_version}")

    def accumulate_fold(self, accumulator: MicroGradAccumulator, fold_state: CellFoldState) -> MicroGradAccumulator:
        """Add one micro-batch CellFoldState using exact integer accumulation."""
        self._assert_fenced(accumulator)
        accumulator.micro_batches_seen += 1
        if fold_state.active_wells == 0 or fold_state.total_weight_scaled <= 0:
            return accumulator
        accumulator.active_wells += fold_state.active_wells
        accumulator.total_weight_scaled += fold_state.total_weight_scaled
        accumulator.sum_grad_scaled = accumulator.sum_grad_scaled.add(fold_state.sum_grad_scaled)
        accumulator.sum_features_scaled = accumulator.sum_features_scaled.add(fold_state.sum_features_scaled)
        accumulator.sum_yield_scaled += fold_state.sum_yield_scaled
        accumulator.sum_waste_age_scaled += fold_state.sum_waste_age_scaled
        return accumulator

    def compute_waste_age_decay(self, mean_waste_age_years: float, epoch_index: int) -> float:
        """Compute monotone decay factor from landfill waste age and epoch progression."""
        clamped_age = max(0.0, float(mean_waste_age_years))
        half_life = max(1e-6, self._config.waste_age_half_life_years)
        age_factor = math.exp(-math.log(2.0) * clamped_age / half_life)
        epoch_factor = 1.0 / (1.0 + self._config.epoch_decay_rate * max(0, epoch_index))
        return max(0.05, min(1.0, age_factor * epoch_factor))

    def clip_l2_norm(self, gradient: tuple[float, float, float, float]) -> tuple[tuple[float, float, float, float], float, bool]:
        """Apply unified L2 norm cap to the finalized epoch gradient vector."""
        sq_sum = sum(g * g for g in gradient)
        norm = math.sqrt(sq_sum) if sq_sum > 0.0 else 0.0
        cap = self._config.l2_norm_cap
        if norm <= cap or norm == 0.0:
            return gradient, norm, False
        ratio = cap / norm
        return (gradient[0] * ratio, gradient[1] * ratio, gradient[2] * ratio, gradient[3] * ratio), norm, True

    def finalize_epoch(self, accumulator: MicroGradAccumulator) -> EpochUpdateResult:
        """Finalize accumulated micro-batches with unified L2 clipping and decay schedule."""
        self._assert_fenced(accumulator)
        prev = self._weights
        if accumulator.total_weight_scaled <= 0 or accumulator.active_wells == 0:
            accumulator.finalized = True
            next_w = YieldModelWeights(prev.w0_vacuum, prev.w1_ratio, prev.w2_leachate, prev.w3_flow, prev.bias, prev.epoch_version + 1, self._active_fence_generation)
            self._weights = next_w
            return EpochUpdateResult(prev, next_w, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, False, 1.0, 0.0, 0, accumulator.micro_batches_seen, 0.0)

        d = float(accumulator.total_weight_scaled)
        raw_grad = (accumulator.sum_grad_scaled.c0 / d, accumulator.sum_grad_scaled.c1 / d, accumulator.sum_grad_scaled.c2 / d, accumulator.sum_grad_scaled.c3 / d)
        mean_age = accumulator.sum_waste_age_scaled / d
        mean_feats = (accumulator.sum_features_scaled.c0 / d, accumulator.sum_features_scaled.c1 / d, accumulator.sum_features_scaled.c2 / d, accumulator.sum_features_scaled.c3 / d)
        mean_yield = accumulator.sum_yield_scaled / d

        clipped_grad, raw_norm, was_clipped = self.clip_l2_norm(raw_grad)
        decay_factor = self.compute_waste_age_decay(mean_age, prev.epoch_version)
        eff_lr = max(self._config.min_effective_lr, self._config.base_learning_rate * decay_factor)
        wd = self._config.weight_decay
        w_prev = prev.weight_tuple()
        mean_pred = prev.bias + sum(w_prev[i] * mean_feats[i] for i in range(4))
        bias_grad = max(-self._config.l2_norm_cap, min(self._config.l2_norm_cap, mean_pred - mean_yield))
        new_w = tuple(w_prev[i] - eff_lr * (clipped_grad[i] + wd * w_prev[i]) for i in range(4))
        next_weights = YieldModelWeights(new_w[0], new_w[1], new_w[2], new_w[3], prev.bias - eff_lr * bias_grad, prev.epoch_version + 1, self._active_fence_generation)
        accumulator.finalized = True
        self._weights = next_weights
        return EpochUpdateResult(prev, next_weights, raw_grad, clipped_grad, raw_norm, was_clipped, decay_factor, eff_lr, accumulator.active_wells, accumulator.micro_batches_seen, mean_age)
