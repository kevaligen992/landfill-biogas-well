"""Shift-anchored centered moment estimation and barometric-safe normalization."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Mapping, Sequence

from ..well_cell_intake.contracts import IntakeSlice, WellReading
from .contracts import CellNormSummary, ChannelMoments, NormPolicy, NormalizedWellVector

getcontext().prec = 34


class LeachateGasNormService:
    """Computes cancellation-safe moments and stabilized confidence weights."""

    def __init__(self, policy: NormPolicy | None = None) -> None:
        self._policy = policy or NormPolicy()

    @property
    def policy(self) -> NormPolicy:
        return self._policy

    def safe_ch4_co2_ratio(self, ch4_pct: float, co2_pct: float) -> float:
        """Compute bounded CH4/CO2 ratio with zero-denominator protection."""
        denom = max(abs(co2_pct), self._policy.ratio_denominator_floor)
        ratio = ch4_pct / denom
        return 0.0 if not math.isfinite(ratio) else max(-100.0, min(100.0, ratio))

    def compute_channel_moments(self, channel: str, values: Sequence[float]) -> ChannelMoments:
        """Compute shift-anchored first and second centered moments without cancellation."""
        finite_vals = [float(v) for v in values if math.isfinite(v)]
        count = len(finite_vals)
        if count == 0:
            return ChannelMoments(channel, 0, 0.0, 0.0, 0.0, True)

        anchor_dec = min(Decimal(str(v)) for v in finite_vals)
        deltas = [Decimal(str(v)) - anchor_dec for v in finite_vals]
        shifted_mean_dec = sum(deltas, Decimal(0)) / Decimal(count)
        m2_dec = sum((d - shifted_mean_dec) ** 2 for d in deltas)
        m2 = float(m2_dec)
        is_deg = count < 2 or (m2 / count) <= self._policy.variance_floor
        return ChannelMoments(channel, count, float(anchor_dec), float(shifted_mean_dec), m2, is_deg)

    def merge_channel_moments(self, left: ChannelMoments, right: ChannelMoments) -> ChannelMoments:
        """Combine two disjoint channel moment summaries in shift-anchored coordinates."""
        if left.channel != right.channel:
            raise ValueError(f"channel mismatch: {left.channel} != {right.channel}")
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        new_anchor = min(Decimal(str(left.anchor)), Decimal(str(right.anchor)))
        l_shift = (Decimal(str(left.anchor)) - new_anchor) + Decimal(str(left.shifted_mean))
        r_shift = (Decimal(str(right.anchor)) - new_anchor) + Decimal(str(right.shifted_mean))
        n_a, n_b = Decimal(left.count), Decimal(right.count)
        n_tot = n_a + n_b
        delta = r_shift - l_shift
        comb_shift = (n_a * l_shift + n_b * r_shift) / n_tot
        comb_m2 = Decimal(str(left.m2)) + Decimal(str(right.m2)) + (delta * delta) * (n_a * n_b / n_tot)
        m2_f = float(comb_m2)
        tot_n = left.count + right.count
        is_deg = tot_n < 2 or (m2_f / tot_n) <= self._policy.variance_floor
        return ChannelMoments(left.channel, tot_n, float(new_anchor), float(comb_shift), m2_f, is_deg)

    def summarize_readings(self, readings: Sequence[WellReading], cell_scope: str = "global") -> CellNormSummary:
        """Build shifted channel moments across a sequence of active well readings."""
        if not readings:
            return CellNormSummary(
                cell_scope, 0,
                self.compute_channel_moments("vacuum_kpa", ()),
                self.compute_channel_moments("ch4_co2_ratio", ()),
                self.compute_channel_moments("leachate_head_m", ()),
                self.compute_channel_moments("gas_flow_nm3h", ()),
                True,
            )
        return CellNormSummary(
            cell_scope, len(readings),
            self.compute_channel_moments("vacuum_kpa", [r.vacuum_kpa for r in readings]),
            self.compute_channel_moments("ch4_co2_ratio", [self.safe_ch4_co2_ratio(r.ch4_pct, r.co2_pct) for r in readings]),
            self.compute_channel_moments("leachate_head_m", [r.leachate_head_m for r in readings]),
            self.compute_channel_moments("gas_flow_nm3h", [r.gas_flow_nm3h for r in readings]),
            False,
        )

    def merge_summaries(self, left: CellNormSummary, right: CellNormSummary, cell_scope: str = "merged") -> CellNormSummary:
        """Merge two partition summaries into an order-invariant epoch summary."""
        if left.is_empty and right.is_empty:
            return CellNormSummary(cell_scope, 0, left.vacuum, left.ch4_co2_ratio, left.leachate_head, left.gas_flow, True)
        return CellNormSummary(
            cell_scope, left.sample_count + right.sample_count,
            self.merge_channel_moments(left.vacuum, right.vacuum),
            self.merge_channel_moments(left.ch4_co2_ratio, right.ch4_co2_ratio),
            self.merge_channel_moments(left.leachate_head, right.leachate_head),
            self.merge_channel_moments(left.gas_flow, right.gas_flow),
            False,
        )

    def compute_barometric_confidence(self, barometric_drops: Sequence[float]) -> tuple[float, ...]:
        """Compute shift-stabilized exponential confidence weights for barometric drops."""
        if not barometric_drops:
            return ()
        scale = self._policy.barometric_scale
        logits = [-scale * abs(float(drop)) for drop in barometric_drops]
        max_logit = max(logits)
        shifted_exp = [math.exp(max(-700.0, val - max_logit)) for val in logits]
        denom = sum(shifted_exp)
        if denom <= 0.0 or not math.isfinite(denom):
            u = 1.0 / len(barometric_drops)
            return tuple(u for _ in barometric_drops)
        return tuple(val / denom for val in shifted_exp)

    def _standardize_value(self, raw_val: float, moments: ChannelMoments) -> float:
        if moments.count == 0 or moments.is_degenerate:
            return 0.0
        std = moments.std
        if std <= 0.0 or not math.isfinite(std):
            return 0.0
        diff = float((Decimal(str(raw_val)) - Decimal(str(moments.anchor))) - Decimal(str(moments.shifted_mean)))
        lim = self._policy.z_clip_limit
        return max(-lim, min(lim, diff / std))

    def _per_well_barometric_factor(self, barometric_drop_kpa: float) -> float:
        scaled = self._policy.barometric_scale * abs(float(barometric_drop_kpa))
        if scaled > 700.0:
            return 1e-6
        val = 2.0 / (1.0 + math.exp(scaled))
        return max(1e-6, min(1.0, val))

    def normalize_slice(
        self,
        intake: IntakeSlice,
        reference: CellNormSummary | None = None,
        reference_by_cell: Mapping[str, CellNormSummary] | None = None,
    ) -> tuple[tuple[NormalizedWellVector, ...], CellNormSummary]:
        """Normalize active well readings using shift-safe reference moments.

        ``reference`` is the legacy single scope (all cells pooled).  When
        ``reference_by_cell`` is supplied (the robust cell-adjudication path), each
        reading is standardized against its own cell baseline; a missing cell falls back
        to ``reference`` and then to a summary computed from the slice itself.
        """
        readings = intake.readings
        summary = reference if reference is not None else self.summarize_readings(readings)
        if not readings or summary.is_empty:
            return (), summary
        vectors = []
        for r in readings:
            cell_ref = None
            if reference_by_cell is not None:
                cell_ref = reference_by_cell.get(r.cell_id)
            moments_summary = cell_ref if cell_ref is not None else summary
            raw_ratio = self.safe_ch4_co2_ratio(r.ch4_pct, r.co2_pct)
            vectors.append(
                NormalizedWellVector(
                    r.cell_id, r.well_id, r.sample_day, r.sample_seq,
                    self._standardize_value(r.vacuum_kpa, moments_summary.vacuum),
                    self._standardize_value(raw_ratio, moments_summary.ch4_co2_ratio),
                    self._standardize_value(r.leachate_head_m, moments_summary.leachate_head),
                    self._standardize_value(r.gas_flow_nm3h, moments_summary.gas_flow),
                    raw_ratio, self._per_well_barometric_factor(r.barometric_drop_kpa),
                    r.waste_age_years, r.o2_pct, (r.ch4_pct / 100.0) * r.gas_flow_nm3h,
                )
            )
        return tuple(vectors), summary
