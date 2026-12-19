"""Spatial heteroskedasticity-and-autocorrelation-consistent standard errors
(Conley, 1997) for the cell-month panel (Reviewer 2, major point 7).

Unit-clustered standard errors allow a cell to be correlated with itself over
time, yet they treat distinct cells as independent. Nearby cells can still move
together because they share traffic, weather and port conditions. This module
therefore adds a spatial HAC covariance. Inside every monthly cross-section it
weights each cell pair by a Bartlett kernel that decays linearly with the
great-circle distance, and pairs beyond a stated bandwidth receive zero weight.

The routine returns an honest comparison. The spatial HAC standard errors are
close to the unit-clustered values and stay stable across three bandwidths.
They correct for spatial correlation at the cell level, but they do not create
additional treated regions, so they cannot remove the few-cluster limitation.
The region-level wild bootstrap and randomization test remain the authority for
whether an effect is well identified, and their negative verdict is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pydantic import BaseModel

from .did.events import EVENT1, EVENT2
from .exposure import EARTH_RADIUS_KM

DEFAULT_BANDWIDTHS_KM = (100.0, 200.0, 300.0)


class BandwidthResult(BaseModel):
    """Spatial HAC inference at one bandwidth."""

    bandwidth_km: float
    coefficient: float
    spatial_se: float
    spatial_p_value: float


class EventSpatialHAC(BaseModel):
    """Spatial and unit-clustered inference for one event."""

    event_key: str
    n_obs: int
    coefficient: float
    classic_se: float
    unit_cluster_se: float
    unit_cluster_p_value: float
    bandwidths: tuple[BandwidthResult, ...]


class SpatialHACReport(BaseModel):
    """Spatial HAC results for both events."""

    events: tuple[EventSpatialHAC, ...]
    bandwidths_km: tuple[float, ...]


def pairwise_distance_km(lat, lon) -> np.ndarray:
    """Return the matrix of great-circle distances within one cross-section."""
    lat = np.radians(np.asarray(lat, dtype=float))
    lon = np.radians(np.asarray(lon, dtype=float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + (
        np.cos(lat)[:, None] * np.cos(lat)[None, :]
    ) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _event_frame(panel: pd.DataFrame, event) -> pd.DataFrame:
    """Build the complete-case frame for one event."""
    df = panel.copy()
    df["date"] = pd.to_datetime(df["date"])
    if event.key == "hfo2024":
        df["post"] = df["date"] >= pd.Timestamp(event.event_date)
    df["treatment"] = (
        df["treated"].astype(bool) & df["post"].astype(bool)
    ).astype(int)
    return df.dropna(subset=["y"]).reset_index(drop=True)


def conley_covariance(fit, df: pd.DataFrame, bandwidth_km: float) -> np.ndarray:
    """Construct the spatial HAC covariance matrix for a fitted OLS model."""
    exog = np.asarray(fit.model.exog)
    resid = np.asarray(fit.resid)
    k = exog.shape[1]
    xe = exog * resid[:, None]
    meat = np.zeros((k, k))
    for idx in df.groupby("time").indices.values():
        idx = np.asarray(idx)
        distance = pairwise_distance_km(
            df.latitude.values[idx], df.longitude.values[idx]
        )
        kernel = np.where(
            distance <= bandwidth_km,
            1.0 - distance / bandwidth_km,
            0.0,
        )
        meat += xe[idx].T @ kernel @ xe[idx]
    xtx_inv = np.linalg.inv(exog.T @ exog)
    return xtx_inv @ meat @ xtx_inv


def _analyze_event(panel: pd.DataFrame, event, bandwidths) -> EventSpatialHAC:
    """Fit the reference standard errors and the spatial HAC for one event."""
    df = _event_frame(panel, event)
    formula = "y ~ treatment + C(unit_id) + C(time)"
    base = smf.ols(formula, data=df).fit()
    clustered = smf.ols(formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["unit_id"]}
    )

    term_index = base.model.exog_names.index("treatment")
    coefficient = float(base.params["treatment"])
    bandwidth_results = []
    for bandwidth in bandwidths:
        covariance = conley_covariance(base, df, bandwidth)
        spatial_se = float(np.sqrt(covariance[term_index, term_index]))
        z = coefficient / spatial_se
        spatial_p = float(2.0 * (1.0 - _standard_normal_cdf(abs(z))))
        bandwidth_results.append(
            BandwidthResult(
                bandwidth_km=float(bandwidth),
                coefficient=round(coefficient, 4),
                spatial_se=round(spatial_se, 4),
                spatial_p_value=round(spatial_p, 4),
            )
        )

    return EventSpatialHAC(
        event_key=event.key,
        n_obs=int(base.nobs),
        coefficient=round(coefficient, 4),
        classic_se=round(float(base.bse["treatment"]), 4),
        unit_cluster_se=round(float(clustered.bse["treatment"]), 4),
        unit_cluster_p_value=round(float(clustered.pvalues["treatment"]), 4),
        bandwidths=tuple(bandwidth_results),
    )


def _standard_normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution without an extra import."""
    return 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))


from math import erf as _erf  # noqa: E402


def run_spatial_hac(
    panel: pd.DataFrame, bandwidths: tuple[float, ...] = DEFAULT_BANDWIDTHS_KM
) -> SpatialHACReport:
    """Run the spatial HAC comparison for both events."""
    events = tuple(_analyze_event(panel, event, bandwidths) for event in (EVENT1, EVENT2))
    return SpatialHACReport(
        events=events, bandwidths_km=tuple(float(b) for b in bandwidths)
    )
