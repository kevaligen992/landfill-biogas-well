"""Fixed-scale 10^10 integer pairwise fold engine with exact retraction."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Mapping, Sequence

from ..leachate_gas_norm.contracts import NormalizedWellVector
from .contracts import (
    FIXED_SCALE,
    CellFoldState,
    RetractionDelta,
    ScaledVector,
    WellContribution,
)


class FlareShardFoldService:
    """Guarantees bit-exact order, shard, batch-size, and retraction invariance."""

    def __init__(self, scale: int = FIXED_SCALE) -> None:
        if scale <= 0:
            raise ValueError("scale must be a positive integer")
        self._scale = scale
        self._scale_dec = Decimal(scale)

    @property
    def scale(self) -> int:
        return self._scale

    def quantize_scalar(self, value: float) -> int:
        """Convert a finite scalar to a deterministic fixed-scale integer."""
        if not math.isfinite(value):
            raise ValueError(f"cannot quantize non-finite scalar: {value}")
        dec = Decimal(f"{value:.12f}") * self._scale_dec
        return int(dec.to_integral_value(rounding=ROUND_HALF_EVEN))

    def dequantize_scalar(self, scaled: int) -> float:
        """Convert a fixed-scale integer back to float."""
        return scaled / float(self._scale)

    def encode_contribution(
        self,
        vector: NormalizedWellVector,
        base_weights: tuple[float, float, float, float],
        base_bias: float = 0.0,
        attenuation_weight: float = 1.0,
    ) -> WellContribution | None:
        """Build an exact integer contribution for one active well vector."""
        if attenuation_weight <= 0.0 or not math.isfinite(attenuation_weight):
            return None
        eff_w = max(0.0, min(1.0, vector.barometric_weight * attenuation_weight))
        if eff_w <= 0.0:
            return None

        f0, f1, f2, f3 = vector.feature_tuple()
        pred = base_bias + base_weights[0] * f0 + base_weights[1] * f1 + base_weights[2] * f2 + base_weights[3] * f3
        res = max(-1000.0, min(1000.0, pred - vector.target_yield))

        feat_scaled = ScaledVector(
            self.quantize_scalar(eff_w * f0), self.quantize_scalar(eff_w * f1),
            self.quantize_scalar(eff_w * f2), self.quantize_scalar(eff_w * f3),
        )
        grad_scaled = ScaledVector(
            self.quantize_scalar(eff_w * res * f0), self.quantize_scalar(eff_w * res * f1),
            self.quantize_scalar(eff_w * res * f2), self.quantize_scalar(eff_w * res * f3),
        )
        return WellContribution(
            well_token=vector.well_token(), cell_id=vector.cell_id, well_id=vector.well_id,
            sample_day=vector.sample_day, sample_seq=vector.sample_seq,
            weight_scaled=self.quantize_scalar(eff_w), features_scaled=feat_scaled,
            grad_scaled=grad_scaled, yield_scaled=self.quantize_scalar(eff_w * vector.target_yield),
            waste_age_scaled=self.quantize_scalar(eff_w * vector.waste_age_years),
        )

    def _compute_digest(
        self,
        active_wells: int,
        total_weight_scaled: int,
        sum_features: ScaledVector,
        sum_grad: ScaledVector,
        sum_yield: int,
        sum_age: int,
        tokens: Sequence[str],
    ) -> str:
        payload = {
            "active_wells": active_wells, "total_weight_scaled": total_weight_scaled,
            "sum_features_scaled": sum_features.to_list(), "sum_grad_scaled": sum_grad.to_list(),
            "sum_yield_scaled": sum_yield, "sum_waste_age_scaled": sum_age, "tokens": list(tokens),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def _pairwise_reduce(
        self,
        items: list[tuple[int, ScaledVector, ScaledVector, int, int]],
    ) -> tuple[int, ScaledVector, ScaledVector, int, int]:
        """Fold exact integer accumulators via balanced pairwise binary tree."""
        if not items:
            return (0, ScaledVector.zero(), ScaledVector.zero(), 0, 0)
        layer = items
        while len(layer) > 1:
            nxt: list[tuple[int, ScaledVector, ScaledVector, int, int]] = []
            idx, n = 0, len(layer)
            while idx < n:
                if idx + 1 < n:
                    a, b = layer[idx], layer[idx + 1]
                    nxt.append((a[0] + b[0], a[1].add(b[1]), a[2].add(b[2]), a[3] + b[3], a[4] + b[4]))
                else:
                    nxt.append(layer[idx])
                idx += 2
            layer = nxt
        return layer[0]

    def fold_contributions(self, contributions: Sequence[WellContribution], scope_id: str = "epoch") -> CellFoldState:
        """Canonically sort and pairwise-fold well contributions into an exact CellFoldState."""
        unique_map = {item.canonical_key(): item for item in contributions}
        ordered = tuple(unique_map[key] for key in sorted(unique_map))
        tuples = [(c.weight_scaled, c.features_scaled, c.grad_scaled, c.yield_scaled, c.waste_age_scaled) for c in ordered]
        total_w, sum_f, sum_g, sum_y, sum_a = self._pairwise_reduce(tuples)
        tokens = tuple(c.well_token for c in ordered)
        digest = self._compute_digest(len(ordered), total_w, sum_f, sum_g, sum_y, sum_a, tokens)
        return CellFoldState(scope_id, len(ordered), total_w, sum_f, sum_g, sum_y, sum_a, digest, ordered)

    def fold_vectors(
        self,
        vectors: Sequence[NormalizedWellVector],
        base_weights: tuple[float, float, float, float],
        base_bias: float = 0.0,
        attenuation_by_token: Mapping[str, float] | None = None,
        scope_id: str = "epoch",
    ) -> CellFoldState:
        """Encode normalized well vectors and fold them canonically."""
        contribs: list[WellContribution] = []
        for vec in vectors:
            att = 1.0 if attenuation_by_token is None else attenuation_by_token.get(vec.well_token(), 1.0)
            encoded = self.encode_contribution(vec, base_weights, base_bias, att)
            if encoded is not None:
                contribs.append(encoded)
        return self.fold_contributions(contribs, scope_id=scope_id)

    def merge_states(self, states: Sequence[CellFoldState], scope_id: str = "merged") -> CellFoldState:
        """Merge multiple cell or micro-batch fold states with exact canonical parity."""
        combined = [c for state in states for c in state.contributions]
        return self.fold_contributions(combined, scope_id=scope_id)

    def retract_well_tokens(
        self,
        state: CellFoldState,
        tokens_to_retract: Sequence[str],
    ) -> tuple[CellFoldState, RetractionDelta]:
        """Subtract exact integer contributions for late-retracted wells with zero drift."""
        retract_set = set(tokens_to_retract)
        kept = [c for c in state.contributions if c.well_token not in retract_set and c.well_id not in retract_set]
        removed = [c for c in state.contributions if c.well_token in retract_set or c.well_id in retract_set]
        if not removed:
            empty = RetractionDelta((), 0, 0, ScaledVector.zero(), ScaledVector.zero(), 0, 0, state.fold_digest, state.fold_digest)
            return state, empty

        rem_tuples = [(c.weight_scaled, c.features_scaled, c.grad_scaled, c.yield_scaled, c.waste_age_scaled) for c in removed]
        rem_w, rem_f, rem_g, rem_y, rem_a = self._pairwise_reduce(rem_tuples)
        new_w = state.total_weight_scaled - rem_w
        new_f = state.sum_features_scaled.sub(rem_f)
        new_g = state.sum_grad_scaled.sub(rem_g)
        new_y = state.sum_yield_scaled - rem_y
        new_a = state.sum_waste_age_scaled - rem_a
        kept_tuple = tuple(kept)
        new_digest = self._compute_digest(len(kept_tuple), new_w, new_f, new_g, new_y, new_a, tuple(c.well_token for c in kept_tuple))
        updated = CellFoldState(state.scope_id, len(kept_tuple), new_w, new_f, new_g, new_y, new_a, new_digest, kept_tuple)
        delta = RetractionDelta(tuple(c.well_token for c in removed), len(removed), rem_w, rem_f, rem_g, rem_y, rem_a, state.fold_digest, new_digest)
        return updated, delta
