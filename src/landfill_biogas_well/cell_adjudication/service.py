"""Deterministic whole-cell robust baseline adjudication service.

The adjudicator is a pure function of the canonical active reading set: it never sees
arrival order or shard boundaries as relevant, because every statistic is computed from
sorted values and every verdict is keyed by the canonical well token.  Consequently the
same logical epoch produces the same report (and digest) under arbitrary shard cuts,
shuffled arrival, micro-batch sizes, or rollback-then-resume replays.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Mapping, Sequence

from ..leachate_gas_norm.contracts import CellNormSummary, ChannelMoments
from ..leachate_gas_norm.service import LeachateGasNormService
from ..well_cell_intake.contracts import IntakeSlice, WellReading
from .contracts import (
    ADJUDICATION_CHANNELS,
    AdjudicationPolicy,
    AdjudicationReport,
    CellBaselineAdjudication,
    ChannelBaseline,
    STATUS_ACCEPTED,
    STATUS_EXTREME_LEAK,
    STATUS_WATCH,
    WellAdjudication,
)


def _median_of_sorted(sorted_values: Sequence[float]) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_values[mid])
    return (float(sorted_values[mid - 1]) + float(sorted_values[mid])) * 0.5


def _finite_values(values: Sequence[float]) -> list[float]:
    return [float(v) for v in values if math.isfinite(float(v))]


class CellBaselineAdjudicator:
    """Builds order-invariant robust cell baselines and per-well system verdicts."""

    def __init__(
        self,
        policy: AdjudicationPolicy | None = None,
        norm: LeachateGasNormService | None = None,
    ) -> None:
        self._policy = policy or AdjudicationPolicy()
        self._policy.validate()
        self._norm = norm or LeachateGasNormService()

    @property
    def policy(self) -> AdjudicationPolicy:
        return self._policy

    # ------------------------------------------------------------------ stats

    def robust_channel_baseline(self, channel: str, values: Sequence[float]) -> ChannelBaseline:
        """Estimate center/scale with median + MAD, with a deterministic tie fallback."""
        finite = _finite_values(values)
        count = len(finite)
        if count == 0:
            return ChannelBaseline(channel, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "degenerate")

        ordered = sorted(finite)
        center = _median_of_sorted(ordered)
        deviations = sorted(abs(v - center) for v in finite)
        mad = _median_of_sorted(deviations)
        mad_scale = self._policy.mad_scale_factor * mad

        classical_mean = math.fsum(finite) / count
        classical_variance = math.fsum((v - classical_mean) ** 2 for v in finite) / count
        classical_std = math.sqrt(max(0.0, classical_variance))

        if mad_scale > self._policy.scale_floor:
            scale = mad_scale
            source = "mad"
        elif self._policy.mad_std_fallback and classical_std > self._policy.scale_floor:
            # Majority-tied channel (MAD == 0): keep the median center (resistant) but
            # use the classical spread so genuinely varying channels stay usable.
            scale = classical_std
            source = "std_fallback"
        else:
            scale = 0.0
            source = "degenerate"

        return ChannelBaseline(
            channel=channel, count=count, center=center,
            median_abs_deviation=mad, scale=scale,
            classical_mean=classical_mean, classical_std=classical_std,
            scale_source=source,
        )

    def channel_values(self, reading: WellReading, channel: str) -> float:
        """Extract the exact normalization-channel value used by LeachateGasNormService."""
        if channel == "vacuum_kpa":
            return float(reading.vacuum_kpa)
        if channel == "ch4_co2_ratio":
            return self._norm.safe_ch4_co2_ratio(reading.ch4_pct, reading.co2_pct)
        if channel == "leachate_head_m":
            return float(reading.leachate_head_m)
        if channel == "gas_flow_nm3h":
            return float(reading.gas_flow_nm3h)
        raise KeyError(f"unknown adjudication channel: {channel}")

    # ---------------------------------------------------------------- verdict

    def _verdict_for(
        self,
        reading: WellReading,
        channel_values: Mapping[str, float],
        baselines: Mapping[str, ChannelBaseline],
    ) -> WellAdjudication:
        p = self._policy
        token = reading.well_token()
        ratio = channel_values["ch4_co2_ratio"]
        o2 = float(reading.o2_pct)

        max_z = 0.0
        for channel in ADJUDICATION_CHANNELS:
            z = baselines[channel].robust_z(
                channel_values[channel], scale_floor=self._policy.scale_floor
            )
            if abs(z) > abs(max_z):
                max_z = z
        max_abs_z = abs(max_z)

        o2_excess = max(0.0, o2 - p.o2_warn_pct)
        ratio_deficit = max(0.0, p.min_ch4_co2_ratio - ratio)

        if o2 > p.o2_quarantine_pct:
            return WellAdjudication(
                token, reading.cell_id, reading.well_id, STATUS_EXTREME_LEAK,
                f"o2_spike:{o2:.2f}pct>{p.o2_quarantine_pct:.2f}pct",
                max_abs_z, o2, 0.0,
            )
        if ratio_deficit > p.collapse_ratio_deficit and o2 > p.o2_warn_pct:
            return WellAdjudication(
                token, reading.cell_id, reading.well_id, STATUS_EXTREME_LEAK,
                f"ch4_co2_collapse:{ratio:.2f}_with_o2:{o2:.2f}pct",
                max_abs_z, o2, 0.0,
            )
        if max_abs_z > p.extreme_z_gate:
            return WellAdjudication(
                token, reading.cell_id, reading.well_id, STATUS_EXTREME_LEAK,
                f"robust_outlier:max_abs_z={max_abs_z:.2f}>{p.extreme_z_gate:.2f}",
                max_abs_z, o2, 0.0,
            )
        if max_abs_z > p.watch_z_gate or o2_excess > 0.0 or ratio_deficit > 0.0:
            reasons = []
            if max_abs_z > p.watch_z_gate:
                reasons.append(f"robust_deviation_z={max_abs_z:.2f}")
            if o2_excess > 0.0:
                reasons.append(f"o2_elevated:{o2:.2f}pct")
            if ratio_deficit > 0.0:
                reasons.append(f"ratio_deficit:{ratio:.2f}")
            return WellAdjudication(
                token, reading.cell_id, reading.well_id, STATUS_WATCH,
                "baseline_watch:" + ",".join(reasons), max_abs_z, o2, 1.0,
            )
        return WellAdjudication(
            token, reading.cell_id, reading.well_id, STATUS_ACCEPTED,
            "baseline_nominal", max_abs_z, o2, 1.0,
        )

    # ------------------------------------------------------------- adjudication

    def _cell_digest(
        self,
        cell_id: str,
        baselines: Sequence[ChannelBaseline],
        decisions: Sequence[WellAdjudication],
    ) -> str:
        payload = {
            "cell_id": cell_id,
            "channels": [
                {
                    "channel": ch.channel, "count": ch.count, "center": ch.center,
                    "scale": ch.scale, "mad": ch.median_abs_deviation,
                    "classical_mean": ch.classical_mean, "classical_std": ch.classical_std,
                    "source": ch.scale_source,
                }
                for ch in baselines
            ],
            "verdicts": [
                {"token": d.well_token, "status": d.status, "reason": d.reason,
                 "max_z": d.max_robust_z, "weight": d.isolation_weight}
                for d in decisions
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def adjudicate_cell(
        self,
        cell_id: str,
        readings: Sequence[WellReading],
    ) -> CellBaselineAdjudication:
        """Adjudicate one cell from its canonical active readings."""
        ordered = tuple(sorted(readings, key=lambda r: r.canonical_key()))
        # Extract the four normalization channels once; baselines and verdicts share them.
        matrix: list[dict[str, float]] = [
            {channel: self.channel_values(r, channel) for channel in ADJUDICATION_CHANNELS}
            for r in ordered
        ]
        baselines = tuple(
            self.robust_channel_baseline(
                channel, [row[channel] for row in matrix]
            )
            for channel in ADJUDICATION_CHANNELS
        )
        baseline_map = {ch.channel: ch for ch in baselines}
        decisions = tuple(
            self._verdict_for(r, matrix[idx], baseline_map)
            for idx, r in enumerate(ordered)
        )
        extreme_tokens = tuple(d.well_token for d in decisions if d.is_extreme)
        digest = self._cell_digest(cell_id, baselines, decisions)
        return CellBaselineAdjudication(
            cell_id=cell_id, sample_count=len(ordered), channels=baselines,
            decisions=decisions, extreme_tokens=extreme_tokens, digest=digest,
        )

    def adjudicate(self, readings: Sequence[WellReading]) -> AdjudicationReport:
        """Adjudicate every cell in a reading sequence; result is order/shard invariant."""
        groups: dict[str, list[WellReading]] = defaultdict(list)
        for reading in readings:
            groups[reading.cell_id].append(reading)

        cells = tuple(
            self.adjudicate_cell(cell_id, groups[cell_id])
            for cell_id in sorted(groups)
        )
        report_digest = self._report_digest(cells)
        total = sum(c.sample_count for c in cells)
        accepted = sum(c.accepted_count for c in cells)
        watch = sum(c.watch_count for c in cells)
        extreme = sum(c.extreme_count for c in cells)
        return AdjudicationReport(
            cell_adjudications=cells, policy=self._policy, digest=report_digest,
            total_readings=total, accepted_count=accepted, watch_count=watch,
            extreme_count=extreme,
        )

    def adjudicate_slice(self, intake_slice: IntakeSlice) -> AdjudicationReport:
        """Adjudicate the canonical active readings of an ``IntakeSlice``."""
        return self.adjudicate(intake_slice.readings)

    def _report_digest(self, cells: Sequence[CellBaselineAdjudication]) -> str:
        payload = {
            "method": "median_mad_cell_adjudication",
            "policy": {
                "mad_scale_factor": self._policy.mad_scale_factor,
                "scale_floor": self._policy.scale_floor,
                "extreme_z_gate": self._policy.extreme_z_gate,
                "watch_z_gate": self._policy.watch_z_gate,
                "o2_warn_pct": self._policy.o2_warn_pct,
                "o2_quarantine_pct": self._policy.o2_quarantine_pct,
                "min_ch4_co2_ratio": self._policy.min_ch4_co2_ratio,
                "collapse_ratio_deficit": self._policy.collapse_ratio_deficit,
            },
            "cells": [
                {"cell_id": c.cell_id, "digest": c.digest, "count": c.sample_count,
                 "extreme_tokens": list(c.extreme_tokens)}
                for c in cells
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    # ------------------------------------------------------------- adaptation

    def reference_summaries(self, report: AdjudicationReport) -> dict[str, CellNormSummary]:
        """Adapt robust cell baselines into per-cell ``CellNormSummary`` references.

        The existing shift-anchored standardizer consumes ``ChannelMoments``; encoding the
        robust center as the mean anchor and the robust scale as the moment std lets every
        downstream z-score, fold integer, and ledger digest use the adjudicated baseline
        without changing the normalization/fold contracts.
        """
        refs: dict[str, CellNormSummary] = {}
        for cell in report.cell_adjudications:
            moments: dict[str, ChannelMoments] = {}
            for ch in cell.channels:
                moments[ch.channel] = ChannelMoments(
                    channel=ch.channel,
                    count=ch.count,
                    anchor=float(ch.center),
                    shifted_mean=0.0,
                    m2=float(ch.scale * ch.scale * ch.count),
                    is_degenerate=ch.scale <= self._policy.scale_floor,
                )
            refs[cell.cell_id] = CellNormSummary(
                cell_scope=cell.cell_id,
                sample_count=cell.sample_count,
                vacuum=moments["vacuum_kpa"],
                ch4_co2_ratio=moments["ch4_co2_ratio"],
                leachate_head=moments["leachate_head_m"],
                gas_flow=moments["gas_flow_nm3h"],
                is_empty=cell.sample_count == 0,
            )
        return refs


def compose_attenuation(
    guard_attenuation_by_token: Mapping[str, float],
    adjudication_or_isolation: "AdjudicationReport | Mapping[str, float]",
) -> dict[str, float]:
    """Compose guard attenuation with the adjudication isolation verdict.

    The second argument may be an :class:`AdjudicationReport` (convenience for callers
    that compose once) or a precomputed ``token -> isolation_weight`` mapping built once
    per epoch (the hot micro-batch path).  Only tokens present in the guard batch map are
    touched, so per-micro-batch cost is O(batch size) rather than O(cell population).

    Healthy/ watch wells keep the guard's graduated weight; adjudicated extreme-leak
    tokens receive an additional hard isolation factor of zero.  The result is a plain
    token -> weight map suitable for ``FlareShardFoldService.fold_vectors``.
    """
    if hasattr(adjudication_or_isolation, "isolation_weight_by_token"):
        isolation = adjudication_or_isolation.isolation_weight_by_token()
    else:
        isolation = adjudication_or_isolation
    composed: dict[str, float] = {}
    for token, guard_w in guard_attenuation_by_token.items():
        adj_w = float(isolation.get(token, 1.0))
        composed[token] = max(0.0, min(1.0, float(guard_w) * adj_w))
    return composed
