"""Deterministic extreme-leakage scenario generators for adjudication probes."""

from __future__ import annotations

import random
from typing import Sequence

from ..well_cell_intake.contracts import WellReading


def build_extreme_leak_scenario(
    n_healthy: int = 80,
    n_leak: int = 8,
    cell_ids: Sequence[str] = ("cell-leak-01", "cell-normal-02"),
    leak_cell_id: str = "cell-leak-01",
    cutoff_day: int = 120,
    seed: int = 20261210,
    include_borderline: int = 2,
) -> tuple[WellReading, ...]:
    """Build a canonical extreme-deviation cell mixed with tight healthy wells.

    The leakage wells combine severe oxygen ingress (o2 12-21%), collapsed CH4/CO2
    chemistry and extreme pressure/level/flow channels.  Healthy wells stay in tight
    clusters so a robust median/MAD baseline must remain close to their center while a
    classical mean/variance baseline is visibly pulled.
    """
    rng = random.Random(seed)
    if not cell_ids:
        raise ValueError("cell_ids must be non-empty")
    leak_cell = leak_cell_id if leak_cell_id in cell_ids else cell_ids[0]
    other_cells = [c for c in cell_ids if c != leak_cell] or [leak_cell]

    readings: list[WellReading] = []

    # Healthy population spread across all cells (the leak cell also keeps a healthy core).
    for i in range(n_healthy):
        cell_id = cell_ids[i % len(cell_ids)]
        readings.append(
            WellReading(
                cell_id=cell_id,
                well_id=f"H-{cell_id[-2:]}-{i:05d}",
                sample_day=cutoff_day - (i % 10),
                sample_seq=10_000 + i,
                vacuum_kpa=round(-2.5 + rng.uniform(-0.25, 0.25), 4),
                ch4_pct=round(52.0 + rng.uniform(-2.0, 2.0), 3),
                co2_pct=round(38.0 + rng.uniform(-1.5, 1.5), 3),
                o2_pct=round(0.6 + rng.uniform(-0.2, 0.5), 3),
                leachate_head_m=round(2.0 + rng.uniform(-0.3, 0.3), 3),
                gas_flow_nm3h=round(58.0 + rng.uniform(-4.0, 4.0), 3),
                barometric_drop_kpa=round(1.2 + rng.uniform(-0.4, 0.8), 3),
                waste_age_years=4.0 + (i % 5) * 0.2,
            )
        )

    # A few borderline elevated-oxygen but non-quarantined healthy-ish wells.
    for j in range(max(0, include_borderline)):
        cell_id = other_cells[j % len(other_cells)]
        readings.append(
            WellReading(
                cell_id=cell_id,
                well_id=f"BORDER-{j:02d}",
                sample_day=cutoff_day - 1,
                sample_seq=20_000 + j,
                vacuum_kpa=round(-2.7 + rng.uniform(-0.2, 0.2), 4),
                ch4_pct=round(50.0 + rng.uniform(-1.5, 1.5), 3),
                co2_pct=round(39.0 + rng.uniform(-1.0, 1.0), 3),
                o2_pct=round(2.3 + rng.uniform(0.0, 0.8), 3),
                leachate_head_m=round(2.2 + rng.uniform(-0.2, 0.2), 3),
                gas_flow_nm3h=round(56.0 + rng.uniform(-3.0, 3.0), 3),
                barometric_drop_kpa=round(2.0 + rng.uniform(0.0, 1.0), 3),
                waste_age_years=4.5,
            )
        )

    # Severe leakage / high-oxygen wells concentrated in the one outbreak cell.
    for j in range(n_leak):
        readings.append(
            WellReading(
                cell_id=leak_cell,
                well_id=f"LEAK-{j:03d}",
                sample_day=cutoff_day,
                sample_seq=30_000 + j,
                vacuum_kpa=round(-18.0 - rng.uniform(0.0, 14.0), 3),
                ch4_pct=round(2.0 + rng.uniform(0.0, 6.0), 3),
                co2_pct=round(0.4 + rng.uniform(0.0, 2.2), 3),
                o2_pct=round(11.0 + rng.uniform(0.0, 10.0), 3),
                leachate_head_m=round(38.0 + rng.uniform(0.0, 20.0), 3),
                gas_flow_nm3h=round(5.0 + rng.uniform(0.0, 15.0), 3),
                barometric_drop_kpa=round(5.0 + rng.uniform(0.0, 8.0), 3),
                waste_age_years=9.0 + (j % 3),
            )
        )

    return tuple(readings)


def build_ten_thousand_stress(seed: int = 20261210) -> tuple[WellReading, ...]:
    """Deterministic 10,000-well stress population with a leakage outbreak cell."""
    return build_extreme_leak_scenario(
        n_healthy=9_960,
        n_leak=36,
        cell_ids=("cell-north-01", "cell-south-02", "cell-east-03", "cell-west-04"),
        leak_cell_id="cell-north-01",
        seed=seed,
        include_borderline=4,
    )
