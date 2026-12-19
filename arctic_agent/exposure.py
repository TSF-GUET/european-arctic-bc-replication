"""Continuous port-exposure measurement and exposure-gradient diagnostics
(Reviewer 2, major point 2).

The first-round narrative described near-port cells as more exposed than
open-sea cells, yet it never measured exposure with an observable variable.
This module replaces that narrative with a continuous geographic measure. It
computes the great-circle distance from every cell to the nearest treated port,
and it then standardizes the negated distance into a proximity score.

The treated and control cells are almost completely separated on this measure.
The treated cells lie within roughly 148 kilometres of a port, while the
control cells sit beyond 714 kilometres. A global treatment-by-proximity
interaction therefore relies on linear extrapolation across a gap with no
observations. The reliable design instead estimates the proximity gradient
within the treated cells, where proximity varies across cells with full
support, and it then audits that gradient with several pre-event placebos.

The two events return different answers, and the module reports both. The 2024
event shows a strong positive post-event gradient with every placebo
insignificant and of the opposite sign, so the near-port response is credible.
The 2020 gradient is only marginal, and its placebos reveal a pre-existing
trend that strengthens toward the event, so a clean policy attribution is not
supported. This contrast agrees with the independent evidence that the 2020
association reflects long-run structural change rather than an immediate
effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pydantic import BaseModel

from .did.events import EVENT1, EVENT2
from .robustness import add_region

EARTH_RADIUS_KM = 6371.0088

# Real port coordinates as (latitude, longitude).
PORT_COORDINATES = {
    "longyear": (78.22, 15.62),
    "north_cape": (71.17, 25.78),
}

# Pre-event placebo cutoffs, each fit only on rows before the real event.
PLACEBO_CUTOFFS = {
    "imo2020": ("2016-01-01", "2017-01-01", "2018-01-01"),
    "hfo2024": ("2021-01-01", "2022-01-01", "2023-01-01"),
}


class TermEstimate(BaseModel):
    """One regression term with its coefficient and inferential fields."""

    coefficient: float
    std_error: float
    p_value: float


class PlaceboResult(BaseModel):
    """A pre-event placebo gradient at one pseudo cutoff."""

    cutoff: str
    coefficient: float
    std_error: float
    p_value: float


class EventExposure(BaseModel):
    """Continuous-exposure diagnostics for one policy event."""

    event_key: str
    event_title: str
    n_obs: int
    within_treated_gradient: TermEstimate
    placebos: tuple[PlaceboResult, ...]
    near_far_contrast: TermEstimate
    n_near: int
    n_far: int
    global_interaction: TermEstimate


class ExposureReport(BaseModel):
    """Continuous-exposure analysis for both events."""

    events: tuple[EventExposure, ...]
    port_coordinates: dict[str, tuple[float, float]]
    distance_by_region_km: dict[str, dict[str, float]]


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in kilometres between coordinate arrays."""
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    dlat = np.asarray(lat2) - np.asarray(lat1)
    dlon = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_cell_exposure(panel: pd.DataFrame) -> pd.DataFrame:
    """Return each cell's port distance and global and within-group proximity."""
    cells = panel.groupby("unit_id").agg(
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
        treated=("treated", "max"),
    )
    distance = np.full(len(cells), np.inf)
    for plat, plon in PORT_COORDINATES.values():
        candidate = haversine_km(
            cells.latitude.values, cells.longitude.values, plat, plon
        )
        distance = np.minimum(distance, candidate)
    cells["port_distance_km"] = distance
    proximity = -distance
    cells["proximity_z"] = (
        proximity - proximity.mean()
    ) / proximity.std(ddof=1)
    cells["prox_within"] = np.nan
    for flag in (True, False):
        mask = cells["treated"].astype(bool) == flag
        group_prox = proximity[mask]
        cells.loc[mask, "prox_within"] = (
            group_prox - group_prox.mean()
        ) / group_prox.std(ddof=1)
    return cells


def _term(fit, name: str) -> TermEstimate:
    """Extract one term's rounded inferential fields."""
    return TermEstimate(
        coefficient=round(float(fit.params[name]), 4),
        std_error=round(float(fit.bse[name]), 4),
        p_value=round(float(fit.pvalues[name]), 4),
    )


def _event_post(dates: pd.Series, event) -> np.ndarray:
    """Return the post indicator, recomputed for the regional event."""
    if event.key == "hfo2024":
        return (dates >= pd.Timestamp(event.event_date)).to_numpy()
    return None


def _within_treated_gradient(df: pd.DataFrame, post: np.ndarray) -> TermEstimate:
    """Fit the post-by-proximity gradient within the treated cells."""
    sub = df[df["treated"].astype(bool)].copy()
    sub_post = post[sub.index.to_numpy()]
    sub["txp"] = sub_post.astype(int) * sub["prox_within"]
    ready = sub.dropna(subset=["y"]).reset_index(drop=True)
    fit = smf.ols("y ~ txp + C(unit_id) + C(time)", data=ready).fit(
        cov_type="cluster", cov_kwds={"groups": ready["unit_id"]}
    )
    return _term(fit, "txp")


def _placebos(df: pd.DataFrame, event, real_event_date: str) -> tuple[PlaceboResult, ...]:
    """Fit pre-event placebo gradients within the treated cells."""
    real_ts = pd.Timestamp(real_event_date)
    base = df[
        df["treated"].astype(bool) & (pd.to_datetime(df["date"]) < real_ts)
    ].copy()
    results = []
    for cutoff in PLACEBO_CUTOFFS[event.key]:
        sub = base.copy()
        sub["txp"] = (
            pd.to_datetime(sub["date"]) >= pd.Timestamp(cutoff)
        ).astype(int) * sub["prox_within"]
        ready = sub.dropna(subset=["y"]).reset_index(drop=True)
        fit = smf.ols("y ~ txp + C(unit_id) + C(time)", data=ready).fit(
            cov_type="cluster", cov_kwds={"groups": ready["unit_id"]}
        )
        results.append(
            PlaceboResult(
                cutoff=cutoff,
                coefficient=round(float(fit.params["txp"]), 4),
                std_error=round(float(fit.bse["txp"]), 4),
                p_value=round(float(fit.pvalues["txp"]), 4),
            )
        )
    return tuple(results)


def _near_far(df: pd.DataFrame, post: np.ndarray):
    """Compare treated cells above and below their median proximity."""
    treated_units = (
        df[df["treated"].astype(bool)][["unit_id", "prox_within"]]
        .drop_duplicates("unit_id")
        .set_index("unit_id")
    )
    median_prox = treated_units["prox_within"].median()
    near_units = set(
        treated_units[treated_units["prox_within"] >= median_prox].index
    )
    far_units = set(
        treated_units[treated_units["prox_within"] < median_prox].index
    )
    sub = df[df["treated"].astype(bool)].copy()
    sub_post = post[sub.index.to_numpy()]
    sub["near"] = sub["unit_id"].isin(near_units)
    sub["grp_post"] = (
        sub["near"].to_numpy() & sub_post.astype(bool)
    ).astype(int)
    ready = sub.dropna(subset=["y"]).reset_index(drop=True)
    fit = smf.ols("y ~ grp_post + C(unit_id) + C(time)", data=ready).fit(
        cov_type="cluster", cov_kwds={"groups": ready["unit_id"]}
    )
    return _term(fit, "grp_post"), len(near_units), len(far_units)


def _global_interaction(df: pd.DataFrame, post: np.ndarray) -> TermEstimate:
    """Fit the full-sample treatment-by-global-proximity interaction."""
    sub = df.copy()
    sub["treat"] = (
        sub["treated"].astype(bool).to_numpy() & post.astype(bool)
    ).astype(int)
    sub["txp"] = sub["treat"] * sub["proximity_z"]
    ready = sub.dropna(subset=["y"]).reset_index(drop=True)
    fit = smf.ols("y ~ treat + txp + C(unit_id) + C(time)", data=ready).fit(
        cov_type="cluster", cov_kwds={"groups": ready["unit_id"]}
    )
    return _term(fit, "txp")


def _analyze_event(df: pd.DataFrame, event) -> EventExposure:
    """Build the within-treated gradient, placebos, near-far and global term."""
    dates = pd.to_datetime(df["date"])
    if event.key == "hfo2024":
        post = (dates >= pd.Timestamp(event.event_date)).to_numpy()
    else:
        post = df["post"].astype(bool).to_numpy()

    gradient = _within_treated_gradient(df, post)
    placebos = _placebos(df, event, event.event_date)
    near_far, n_near, n_far = _near_far(df, post)
    global_term = _global_interaction(df, post)

    n_obs = int(df.dropna(subset=["y"]).shape[0])
    return EventExposure(
        event_key=event.key,
        event_title=event.title,
        n_obs=n_obs,
        within_treated_gradient=gradient,
        placebos=placebos,
        near_far_contrast=near_far,
        n_near=n_near,
        n_far=n_far,
        global_interaction=global_term,
    )


def run_exposure_analysis(panel: pd.DataFrame) -> ExposureReport:
    """Run the full continuous-exposure diagnostics for both events."""
    cells = build_cell_exposure(panel)
    with_region = add_region(cells)
    distance_summary = {}
    for region, group in with_region.groupby("region"):
        distance_summary[region] = {
            "n_cells": int(len(group)),
            "min_km": round(float(group["port_distance_km"].min()), 2),
            "median_km": round(float(group["port_distance_km"].median()), 2),
            "max_km": round(float(group["port_distance_km"].max()), 2),
        }

    merged = panel.merge(
        cells[["proximity_z", "prox_within"]],
        left_on="unit_id",
        right_index=True,
        how="left",
    )
    events = tuple(_analyze_event(merged, event) for event in (EVENT1, EVENT2))
    return ExposureReport(
        events=events,
        port_coordinates=PORT_COORDINATES,
        distance_by_region_km=distance_summary,
    )
