"""Oxygen-spike attenuation, quarantine gate, and overflow-safe hazard weighting."""

from __future__ import annotations

import math
from typing import Sequence

from ..leachate_gas_norm.contracts import NormalizedWellVector
from .contracts import (
    GuardDecision,
    GuardFenceError,
    IntrusionPolicy,
    QuarantineHold,
    WellHazardScore,
)


class IntrusionGuardService:
    """Evaluates air-intrusion hazards with epoch fencing and stabilized exponential weights."""

    def __init__(
        self,
        policy: IntrusionPolicy | None = None,
        epoch_version: int = 0,
        fence_generation: int = 0,
    ) -> None:
        self._policy = policy or IntrusionPolicy()
        self._active_epoch_version = epoch_version
        self._active_fence_generation = fence_generation

    @property
    def policy(self) -> IntrusionPolicy:
        return self._policy

    @property
    def active_epoch_version(self) -> int:
        return self._active_epoch_version

    @property
    def active_fence_generation(self) -> int:
        return self._active_fence_generation

    def sync_fence(self, epoch_version: int, fence_generation: int) -> None:
        """Align active epoch and rollback fence generation with the WAL ledger."""
        if fence_generation < self._active_fence_generation:
            raise GuardFenceError(
                f"cannot regress guard fence {fence_generation} < {self._active_fence_generation}"
            )
        self._active_epoch_version = epoch_version
        self._active_fence_generation = fence_generation

    def check_fence(self, epoch_version: int, fence_generation: int) -> None:
        """Verify caller epoch and fence match active guard state."""
        if fence_generation != self._active_fence_generation:
            raise GuardFenceError(
                f"stale guard fence {fence_generation} != active {self._active_fence_generation}"
            )
        if epoch_version != self._active_epoch_version:
            raise GuardFenceError(
                f"stale guard epoch {epoch_version} != active {self._active_epoch_version}"
            )

    def _safe_decay_weight(self, excess: float) -> float:
        """Compute exp(-slope * excess) safely without underflow to NaN or overflow."""
        arg = -self._policy.attenuation_slope * max(0.0, float(excess))
        if arg < -700.0:
            return 1e-4
        val = math.exp(arg)
        return max(1e-4, min(1.0, val))

    def score_single_well(self, vector: NormalizedWellVector) -> WellHazardScore:
        """Compute deterministic per-well intrusion hazard logit and attenuation weight."""
        p = self._policy
        o2 = float(vector.o2_pct)
        ratio = float(vector.raw_ch4_co2_ratio)
        abs_vac_z = abs(float(vector.z_vacuum))

        o2_excess = max(0.0, o2 - p.o2_warn_pct)
        ratio_deficit = max(0.0, p.min_ch4_co2_ratio - ratio)
        vac_excess = max(0.0, abs_vac_z - p.max_abs_vacuum_z)

        hazard_logit = 1.4 * o2_excess + 2.0 * ratio_deficit + 0.8 * vac_excess

        if o2 > p.o2_quarantine_pct:
            return WellHazardScore(
                well_token=vector.well_token(),
                cell_id=vector.cell_id,
                well_id=vector.well_id,
                o2_pct=o2,
                ch4_co2_ratio=ratio,
                hazard_logit=hazard_logit,
                attenuation_weight=0.0,
                status="quarantined",
                reason=f"o2_spike:{o2:.2f}pct>{p.o2_quarantine_pct:.2f}pct",
            )

        if ratio_deficit > 0.35 and o2 > p.o2_warn_pct:
            return WellHazardScore(
                well_token=vector.well_token(),
                cell_id=vector.cell_id,
                well_id=vector.well_id,
                o2_pct=o2,
                ch4_co2_ratio=ratio,
                hazard_logit=hazard_logit,
                attenuation_weight=0.0,
                status="quarantined",
                reason=f"ch4_co2_collapse:{ratio:.2f}_with_o2:{o2:.2f}pct",
            )

        if o2_excess > 0.0 or vac_excess > 0.0 or ratio_deficit > 0.0:
            att_weight = self._safe_decay_weight(hazard_logit)
            return WellHazardScore(
                well_token=vector.well_token(),
                cell_id=vector.cell_id,
                well_id=vector.well_id,
                o2_pct=o2,
                ch4_co2_ratio=ratio,
                hazard_logit=hazard_logit,
                attenuation_weight=att_weight,
                status="attenuated",
                reason="borderline_air_intrusion",
            )

        return WellHazardScore(
            well_token=vector.well_token(),
            cell_id=vector.cell_id,
            well_id=vector.well_id,
            o2_pct=o2,
            ch4_co2_ratio=ratio,
            hazard_logit=0.0,
            attenuation_weight=1.0,
            status="accepted",
            reason="nominal",
        )

    def normalize_hazard_weights(
        self,
        hazard_logits: Sequence[float],
        temperature: float | None = None,
    ) -> tuple[float, ...]:
        """Normalize extreme hazard logits safely in shifted log domain without overflow/underflow."""
        if not hazard_logits:
            return ()
        temp = self._policy.hazard_temperature if temperature is None else float(temperature)
        if temp <= 0.0 or not math.isfinite(temp):
            raise ValueError("temperature must be a positive finite scalar")

        cleaned: list[float] = []
        for raw in hazard_logits:
            val = float(raw)
            if not math.isfinite(val):
                val = 0.0
            cleaned.append(val / temp)

        max_val = max(cleaned)
        shifted_exp: list[float] = []
        for val in cleaned:
            diff = val - max_val
            if diff < -700.0:
                shifted_exp.append(0.0)
            else:
                shifted_exp.append(math.exp(diff))

        total = sum(shifted_exp)
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(cleaned)
            return tuple(uniform for _ in cleaned)
        return tuple(val / total for val in shifted_exp)

    def evaluate_batch(
        self,
        vectors: Sequence[NormalizedWellVector],
        epoch_version: int | None = None,
        fence_generation: int | None = None,
    ) -> GuardDecision:
        """Assess all normalized well vectors, emit quarantine holds, and enforce epoch fence."""
        eff_epoch = self._active_epoch_version if epoch_version is None else epoch_version
        eff_fence = self._active_fence_generation if fence_generation is None else fence_generation
        self.check_fence(eff_epoch, eff_fence)

        ordered = sorted(vectors, key=lambda v: v.canonical_key())
        scores = tuple(self.score_single_well(vec) for vec in ordered)
        shares = self.normalize_hazard_weights([s.hazard_logit for s in scores])

        attenuation_map: dict[str, float] = {}
        share_map: dict[str, float] = {}
        holds: list[QuarantineHold] = []
        accepted = 0
        attenuated = 0
        quarantined = 0

        for score, share in zip(scores, shares):
            attenuation_map[score.well_token] = score.attenuation_weight
            share_map[score.well_token] = share
            if score.status == "accepted":
                accepted += 1
            elif score.status == "attenuated":
                attenuated += 1
            else:
                quarantined += 1
                holds.append(
                    QuarantineHold(
                        well_token=score.well_token,
                        cell_id=score.cell_id,
                        well_id=score.well_id,
                        epoch_version=eff_epoch,
                        fence_generation=eff_fence,
                        o2_pct=score.o2_pct,
                        hazard_logit=score.hazard_logit,
                        reason=score.reason,
                    )
                )

        return GuardDecision(
            epoch_version=eff_epoch,
            fence_generation=eff_fence,
            scores=scores,
            attenuation_by_token=attenuation_map,
            hazard_shares_by_token=share_map,
            quarantine_holds=tuple(holds),
            accepted_count=accepted,
            attenuated_count=attenuated,
            quarantined_count=quarantined,
        )
