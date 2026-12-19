"""Empirical fleet-composition decomposition at the vessel (MMSI) level.

The structural selection model in :mod:`arctic_agent.selection` derives entry
shares from an explicit profit function, but the HAIS aggregate panel discards
the vessel identity, so it cannot test whether the observed regional speed
change reflects the behaviour of individual ships or a change in the set of
ships that report inside a region. This module answers that question directly
from the raw HAIS extracts.

Two windows are streamed, a pre-event window and a post-event window. Every
clean report is snapped to the study grid and accumulated per grid cell,
calendar month and MMSI. The empirical estimate in the paper weights every
cell-month equally, so this module adopts the same convention. For each
cell-month, a vessel's within-cell weight is its share of speed reports, and
its speed is the mean of those reports. A vessel's window weight is its mean
within-cell weight across the cell-months in the window, where a cell-month in
which it is absent contributes zero.

The change in a role mean is then split into:

* a within term, the speed change of vessels observed in both windows, holding
  their pre-window weights fixed;
* a composition term, the effect of weight shifts among persistent vessels and
  of vessels that enter or leave the role between the windows;
* an interaction term, the covariance of weight and speed changes.

The role-level terms are differenced across the treated and control roles to
produce a difference-in-differences decomposition. No language model and no
numerical optimisation enter this module, so the decomposition is fully
deterministic and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.ais import (
    _build_grid_tree,
    _period_label,
    _unit_vectors,
    clean_ais_points,
    count_ais_entries,
    iter_ais_entries,
)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RoleDecomposition:
    """Decomposition of one treatment role's mean-speed change."""

    role: str
    pre_mean: float
    post_mean: float
    change: float
    within: float
    composition: float
    interaction: float
    n_stayers: int
    n_entrants: int
    n_exiters: int


@dataclass(frozen=True)
class CompositionResult:
    """Role decompositions and their difference-in-differences aggregation."""

    pre_years: tuple[int, ...]
    post_years: tuple[int, ...]
    roles: tuple[RoleDecomposition, ...]
    did: float
    did_within: float
    did_composition: float
    did_interaction: float


# ---------------------------------------------------------------------------
# Streaming accumulation at the cell-month-MMSI level
# ---------------------------------------------------------------------------
def stream_cell_mmsi_stats(
    source,
    grid: pd.DataFrame,
    bbox: dict | None = None,
    progress=None,
) -> pd.DataFrame:
    """Stream HAIS zips and accumulate per (cell, month, MMSI) speed totals.

    The returned table has one row per grid cell, calendar month and vessel
    identity with the number of reports, the sum of speed reports and the count
    of valid speed reports. Only this reduced table is retained, so memory use
    does not scale with the raw number of position reports.
    """
    tree, grid_table = _build_grid_tree(grid)
    grid_units = grid_table["unit_id"].to_numpy()

    role_lookup = (
        grid[["unit_id", "role"]]
        .drop_duplicates(subset=["unit_id"])
        .set_index("unit_id")["role"]
    )
    unit_to_role = {unit: role_lookup[unit] for unit in grid_units}

    # Each accumulator holds [n_messages, speed_sum, speed_count].
    accumulator: dict[tuple, list[float]] = {}

    total_entries = count_ais_entries(source)
    reporter = progress("MMSI entries", total_entries) if progress else None
    try:
        for _, raw in iter_ais_entries(source):
            frame = clean_ais_points(raw, bbox=bbox)
            if not frame.empty:
                query = _unit_vectors(
                    frame["latitude"].to_numpy(),
                    frame["longitude"].to_numpy(),
                )
                _, index = tree.query(query)
                frame = frame.copy()
                frame["unit_id"] = grid_units[index]
                frame["role"] = frame["unit_id"].map(unit_to_role)
                frame["period"] = _period_label(frame, "ME")

                grouped = frame.groupby(
                    ["unit_id", "role", "period", "mmsi"], sort=False
                )
                message_counts = grouped.size()
                speed_sums = grouped["speed_over_ground"].sum()
                speed_counts = grouped["speed_over_ground"].count()

                for key, n_messages in message_counts.items():
                    entry = accumulator.setdefault(key, [0, 0.0, 0])
                    entry[0] += int(n_messages)
                    entry[1] += float(speed_sums[key])
                    entry[2] += int(speed_counts[key])
            if reporter is not None:
                reporter.update(1)
    finally:
        if reporter is not None:
            reporter.close()

    rows = [
        {
            "unit_id": unit_id,
            "role": role,
            "period": period,
            "mmsi": mmsi,
            "n_messages": int(values[0]),
            "speed_sum": float(values[1]),
            "speed_count": int(values[2]),
        }
        for (unit_id, role, period, mmsi), values in accumulator.items()
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "unit_id", "role", "period", "mmsi",
            "n_messages", "speed_sum", "speed_count",
        ],
    )


# ---------------------------------------------------------------------------
# Role-level decomposition under cell-month equal weighting
# ---------------------------------------------------------------------------
def _prepare_role(role: str, stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return vessel rows with within-cell weights and the cell-month totals."""
    sub = stats.loc[stats["role"] == role].copy()
    cell_totals = (
        sub.groupby(["unit_id", "period"])
        .agg(cell_count=("speed_count", "sum"), cell_sum=("speed_sum", "sum"))
        .reset_index()
    )
    cell_totals = cell_totals.loc[cell_totals["cell_count"] > 0]
    sub = sub.merge(cell_totals, on=["unit_id", "period"], how="inner")
    sub = sub.loc[sub["speed_count"] > 0].copy()
    sub["weight"] = sub["speed_count"] / sub["cell_count"]
    sub["speed"] = sub["speed_sum"] / sub["speed_count"]
    return sub, cell_totals


def decompose_role(
    role: str,
    pre_stats: pd.DataFrame,
    post_stats: pd.DataFrame,
) -> RoleDecomposition:
    """Split one role's mean-speed change into the three additive components."""
    pre, pre_cells = _prepare_role(role, pre_stats)
    post, post_cells = _prepare_role(role, post_stats)

    n_pre = len(pre_cells)
    n_post = len(post_cells)
    pre_mean = float((pre_cells["cell_sum"] / pre_cells["cell_count"]).mean())
    post_mean = float((post_cells["cell_sum"] / post_cells["cell_count"]).mean())

    pre_ids = set(pre["mmsi"])
    post_ids = set(post["mmsi"])
    stayers = pre_ids & post_ids
    entrants = post_ids - pre_ids
    exiters = pre_ids - post_ids

    pre_stay = pre.loc[pre["mmsi"].isin(stayers)]
    post_stay = post.loc[post["mmsi"].isin(stayers)]

    # Window weights A and window-typical speeds V for persistent vessels.
    weight_pre = pre_stay.groupby("mmsi")["weight"].sum() / n_pre
    weight_post = post_stay.groupby("mmsi")["weight"].sum() / n_post

    def _typical(frame: pd.DataFrame) -> pd.Series:
        weighted = frame.assign(wv=frame["weight"] * frame["speed"])
        grouped = weighted.groupby("mmsi")
        return grouped["wv"].sum() / grouped["weight"].sum()

    speed_pre = _typical(pre_stay)
    speed_post = _typical(post_stay)

    index = sorted(stayers)
    a0 = weight_pre.reindex(index).to_numpy()
    a1 = weight_post.reindex(index).to_numpy()
    v0 = speed_pre.reindex(index).to_numpy()
    v1 = speed_post.reindex(index).to_numpy()

    within = float(np.sum(a0 * (v1 - v0)))
    composition_stay = float(np.sum((a1 - a0) * v0))
    interaction = float(np.sum((a1 - a0) * (v1 - v0)))

    # Entering and leaving vessels contribute through the composition term.
    entrant_contribution = (
        post.loc[post["mmsi"].isin(entrants)]
        .assign(wv=lambda d: d["weight"] * d["speed"])["wv"].sum()
        / n_post
    )
    exiter_contribution = (
        pre.loc[pre["mmsi"].isin(exiters)]
        .assign(wv=lambda d: d["weight"] * d["speed"])["wv"].sum()
        / n_pre
    )
    composition = float(
        composition_stay + entrant_contribution - exiter_contribution
    )

    return RoleDecomposition(
        role=role,
        pre_mean=pre_mean,
        post_mean=post_mean,
        change=post_mean - pre_mean,
        within=within,
        composition=composition,
        interaction=interaction,
        n_stayers=len(stayers),
        n_entrants=len(entrants),
        n_exiters=len(exiters),
    )


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------
def _years_from_source(source) -> tuple[int, ...]:
    import pathlib

    return tuple(sorted(int(pathlib.Path(item).stem) for item in source))


def run_composition_decomposition(
    pre_source,
    post_source,
    grid: pd.DataFrame | None = None,
    bbox: dict | None = None,
    progress=None,
) -> CompositionResult:
    """Stream both windows and return the DiD fleet-composition decomposition."""
    if grid is None:
        from .data.regions import region_grid_frame

        grid = region_grid_frame()

    pre_stats = stream_cell_mmsi_stats(
        pre_source, grid, bbox=bbox, progress=progress
    )
    post_stats = stream_cell_mmsi_stats(
        post_source, grid, bbox=bbox, progress=progress
    )

    roles = sorted(set(pre_stats["role"]).union(post_stats["role"]))
    role_decompositions = tuple(
        decompose_role(role, pre_stats, post_stats) for role in roles
    )
    by_role = {
        decomposition.role: decomposition
        for decomposition in role_decompositions
    }

    treated = by_role["treated"]
    control = by_role["control"]

    return CompositionResult(
        pre_years=_years_from_source(pre_source),
        post_years=_years_from_source(post_source),
        roles=role_decompositions,
        did=treated.change - control.change,
        did_within=treated.within - control.within,
        did_composition=treated.composition - control.composition,
        did_interaction=treated.interaction - control.interaction,
    )
