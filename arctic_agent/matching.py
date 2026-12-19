"""Covariate matching and reweighting for port versus open-sea comparability.

The treated cells enclose ports and sit at high latitude, while the control
cells are open-sea transit areas at lower latitude. The two groups therefore
differ in geography and environment, so an unadjusted difference in
differences compares units that are not obviously exchangeable. This module
makes the overlap problem measurable rather than assuming it away.

It builds unit-level pre-event features, standardizes them, and applies
nearest-neighbor matching and inverse-probability weighting. It reports the
standardized mean difference before and after each procedure, the number of
controls inside a caliper, and the weighted difference in differences. Two
covariate sets carry the main analysis. The full set keeps the coordinates,
while the environment-only set drops them. A complete-case specification adds
significant wave height, which is missing for a subset of treated units.

The honest finding is limited common support. Latitude does not overlap across
the two groups, so the full-set propensity score is perfectly separated and
nearest neighbors stay several standard deviations away. Matching cannot
balance the geographic contrast, and the environment-only estimate is highly
sensitive to the few controls it selects. No language model enters this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from pydantic import BaseModel

# Full set uses covariates that are observed for every unit in the pre window.
GEO_ENV_COVARS = ["latitude", "longitude", "u10", "v10"]
ENV_COVARS = ["u10", "v10"]
ENV_SWH_COVARS = ["u10", "v10", "swh"]


def unit_pre_features(panel: pd.DataFrame, covars: list[str]) -> pd.DataFrame:
    """Average each covariate over the pre-event window at the unit level."""
    pre = panel[~panel["post"].astype(bool)]
    features = pre.groupby(["unit_id", "treated"])[covars].mean().reset_index()
    if features[covars].isna().any().any():
        raise ValueError(
            "A selected covariate is missing for one or more units, so the "
            "feature table contains NaN. Use complete cases or drop the "
            "sparse covariate before matching."
        )
    return features


def standardize(features: pd.DataFrame, covars: list[str]) -> pd.DataFrame:
    """Return a copy with every covariate scaled to a pooled z-score."""
    z = features.copy()
    for col in covars:
        sd = features[col].std(ddof=0)
        if sd <= 0:
            raise ValueError(f"Covariate {col} has no variation to scale.")
        z[col] = (features[col] - features[col].mean()) / sd
    return z


def standardized_mean_differences(
    features: pd.DataFrame,
    covars: list[str],
    control_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute the standardized mean difference for every covariate.

    Treated units receive equal weight, while the control units can carry
    matching or inverse-probability weights. A value near zero marks balance.
    """
    treated = features[features["treated"]].reset_index(drop=True)
    control = features[~features["treated"]].reset_index(drop=True)
    if control_weights is None:
        control_weights = np.ones(len(control))
    control_weights = np.asarray(control_weights, dtype=float)
    out: dict[str, float] = {}
    for col in covars:
        mean_t = treated[col].mean()
        mean_c = np.average(control[col], weights=control_weights)
        var_t = treated[col].var(ddof=0)
        var_c = np.average(
            (control[col] - mean_c) ** 2, weights=control_weights
        )
        denom = np.sqrt((var_t + var_c) / 2.0)
        out[col] = float((mean_t - mean_c) / denom)
    return out


class PropensityResult(BaseModel):
    """Propensity-score fit and the common-support diagnosis."""

    covars: list[str]
    separated: bool
    ps_treated_min: float
    ps_treated_max: float
    ps_control_min: float
    ps_control_max: float


def _penalized_logit(
    design: np.ndarray,
    outcome: np.ndarray,
    l2: float = 1e-6,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> np.ndarray:
    """Fit a logistic model with a small ridge penalty by Newton iteration.

    The penalty keeps the Hessian positive definite even when the two classes
    are perfectly separated, so the fitted probabilities stay finite and no
    singular-matrix inversion is attempted.
    """
    beta = np.zeros(design.shape[1])
    identity = np.eye(design.shape[1])
    for _ in range(max_iter):
        eta = design @ beta
        probability = 1.0 / (1.0 + np.exp(-eta))
        gradient = design.T @ (probability - outcome) + l2 * beta
        weight = probability * (1.0 - probability)
        hessian = (design.T * weight) @ design + l2 * identity
        step = np.linalg.solve(hessian, gradient)
        beta = beta - step
        if np.max(np.abs(step)) < tol:
            break
    return 1.0 / (1.0 + np.exp(-design @ beta))


def fit_propensity(features: pd.DataFrame, covars: list[str]) -> tuple[
    np.ndarray, PropensityResult
]:
    """Fit a penalized logistic propensity score and detect perfect separation.

    Separation is read from the fitted probability distribution rather than
    from probabilities pinned exactly at the boundary. When every treated
    probability exceeds 0.95 and every control probability falls below 0.05,
    the two classes do not share a common support.
    """
    design = np.column_stack(
        [np.ones(len(features)), features[covars].values]
    )
    outcome = features["treated"].astype(int).values
    ps = _penalized_logit(design, outcome)
    treated_mask = features["treated"].values.astype(bool)
    ps_t = ps[treated_mask]
    ps_c = ps[~treated_mask]
    separated = bool(ps_t.min() > 0.95 and ps_c.max() < 0.05)
    result = PropensityResult(
        covars=list(covars),
        separated=separated,
        ps_treated_min=float(ps_t.min()),
        ps_treated_max=float(ps_t.max()),
        ps_control_min=float(ps_c.min()),
        ps_control_max=float(ps_c.max()),
    )
    return ps, result


class MatchPair(BaseModel):
    """One treated unit and its matched control with the standardized distance."""

    treated_unit: str
    control_unit: str
    distance: float
    within_caliper: bool


def nearest_neighbor_pairs(
    features: pd.DataFrame,
    covars: list[str],
    caliper: float,
) -> list[MatchPair]:
    """Match each treated unit to its nearest control with replacement.

    Distances use the standardized covariate space, so a caliper of one is a
    radius of one pooled standard deviation. Replacement lets one control serve
    several treated units, which is the appropriate convention when the treated
    group is larger than the control group.
    """
    z = standardize(features, covars)
    treated = z[z["treated"]].reset_index(drop=True)
    control = z[~z["treated"]].reset_index(drop=True)
    distances = cdist(treated[covars].values, control[covars].values)
    nearest = distances.argmin(axis=1)
    pairs: list[MatchPair] = []
    for row, control_index in enumerate(nearest):
        distance = float(distances[row, control_index])
        pairs.append(
            MatchPair(
                treated_unit=str(treated.loc[row, "unit_id"]),
                control_unit=str(control.loc[control_index, "unit_id"]),
                distance=distance,
                within_caliper=bool(distance <= caliper),
            )
        )
    return pairs


def pairs_to_unit_weights(
    features: pd.DataFrame, pairs: list[MatchPair]
) -> np.ndarray:
    """Count how often each control unit is matched."""
    control = features[~features["treated"]].reset_index(drop=True)
    index_of = {unit: i for i, unit in enumerate(control["unit_id"].values)}
    weights = np.zeros(len(control), dtype=float)
    for pair in pairs:
        weights[index_of[pair.control_unit]] += 1.0
    return weights


def ipw_unit_weights(
    features: pd.DataFrame,
    covars: list[str],
    trim: float,
) -> tuple[np.ndarray, PropensityResult]:
    """Return control weights from the inverse probability of treatment.

    Treated units keep a weight of one, and a control receives
    ``ps / (1 - ps)``. Scores outside the trim bounds are clipped, which keeps
    the weights finite when the overlap is thin. Perfect separation makes the
    untrimmed weights non-finite, so the caller should not interpret that case.
    """
    ps, propensity = fit_propensity(features, covars)
    lower, upper = trim, 1.0 - trim
    ps_clipped = np.clip(ps, lower, upper)
    control = features[~features["treated"]].reset_index(drop=True)
    control_ps = ps_clipped[~features["treated"].values.astype(bool)]
    weights = control_ps / (1.0 - control_ps)
    return weights, propensity


class BalanceEntry(BaseModel):
    """Covariate balance before and after one procedure."""

    covariate: str
    smd_before: float
    smd_after: float


class SpecResult(BaseModel):
    """One matching or weighting specification with its estimate and balance."""

    specification: str
    method: str
    covars: list[str]
    n_treated_units: int
    n_control_units: int
    caliper: float | None
    n_controls_used: int
    n_treated_within_caliper: int
    nearest_distance_min: float
    nearest_distance_median: float
    nearest_distance_max: float
    weighted_att: float
    balance: list[BalanceEntry]
    propensity: PropensityResult | None = None


def weighted_did_att(
    panel: pd.DataFrame,
    features: pd.DataFrame,
    control_weights: np.ndarray,
) -> float:
    """Recompute the difference in differences with unit-level weights."""
    weight_map = dict(
        zip(
            features[~features["treated"]]["unit_id"].values,
            np.asarray(control_weights, dtype=float),
        )
    )
    frame = panel.dropna(subset=["y"]).copy()
    frame["unit_weight"] = np.where(
        frame["treated"].astype(bool),
        1.0,
        frame["unit_id"].map(weight_map).astype(float),
    )
    # Unmatched controls carry a zero weight and do not enter the means.
    def group_mean(treated: bool, post: bool) -> float:
        sub = frame[(frame["treated"] == treated) & (frame["post"] == post)]
        return float(np.average(sub["y"], weights=sub["unit_weight"]))

    treated_post = group_mean(True, True)
    treated_pre = group_mean(True, False)
    control_post = group_mean(False, True)
    control_pre = group_mean(False, False)
    return float(
        (treated_post - treated_pre) - (control_post - control_pre)
    )


def _nn_spec(
    name: str,
    panel: pd.DataFrame,
    covars: list[str],
    caliper: float,
) -> SpecResult:
    features = unit_pre_features(panel, covars)
    before = standardized_mean_differences(features, covars)
    pairs = nearest_neighbor_pairs(features, covars, caliper)
    weights = pairs_to_unit_weights(features, pairs)
    after = standardized_mean_differences(features, covars, weights)
    distances = np.array([pair.distance for pair in pairs])
    att = weighted_did_att(panel, features, weights)
    return SpecResult(
        specification=name,
        method="nearest neighbor with replacement",
        covars=list(covars),
        n_treated_units=int(features["treated"].sum()),
        n_control_units=int((~features["treated"]).sum()),
        caliper=caliper,
        n_controls_used=int((weights > 0).sum()),
        n_treated_within_caliper=sum(pair.within_caliper for pair in pairs),
        nearest_distance_min=float(distances.min()),
        nearest_distance_median=float(np.median(distances)),
        nearest_distance_max=float(distances.max()),
        weighted_att=att,
        balance=[
            BalanceEntry(
                covariate=col,
                smd_before=before[col],
                smd_after=after[col],
            )
            for col in covars
        ],
    )


def _ipw_spec(
    name: str,
    panel: pd.DataFrame,
    covars: list[str],
    trim: float,
) -> SpecResult:
    features = unit_pre_features(panel, covars)
    before = standardized_mean_differences(features, covars)
    weights, propensity = ipw_unit_weights(features, covars, trim)
    after = standardized_mean_differences(features, covars, weights)
    att = weighted_did_att(panel, features, weights)
    # Reuse the nearest-neighbor distance fields for the same control count.
    z = standardize(features, covars)
    treated_z = z[z["treated"]].reset_index(drop=True)
    control_z = z[~z["treated"]].reset_index(drop=True)
    distances = cdist(treated_z[covars].values, control_z[covars].values).min(
        axis=1
    )
    return SpecResult(
        specification=name,
        method="inverse probability weighting",
        covars=list(covars),
        n_treated_units=int(features["treated"].sum()),
        n_control_units=int((~features["treated"]).sum()),
        caliper=None,
        n_controls_used=int((weights > 0).sum()),
        n_treated_within_caliper=len(features[features["treated"]]),
        nearest_distance_min=float(distances.min()),
        nearest_distance_median=float(np.median(distances)),
        nearest_distance_max=float(distances.max()),
        weighted_att=att,
        balance=[
            BalanceEntry(
                covariate=col,
                smd_before=before[col],
                smd_after=after[col],
            )
            for col in covars
        ],
        propensity=propensity,
    )


class MatchingStudy(BaseModel):
    """Complete matching and reweighting study for one panel."""

    n_units: int
    n_treated_units: int
    n_control_units: int
    n_treated_units_missing_swh: int
    geo_propensity_separated: bool
    headline_two_by_two_att: float
    specs: list[SpecResult]


def run_matching_study(
    panel: pd.DataFrame,
    caliper: float = 1.0,
    trim: float = 0.01,
) -> MatchingStudy:
    """Run every matching and weighting specification.

    The complete-case wave specification drops the treated units whose wave
    height is never observed, so it is reported on a smaller sample. The two
    main specifications keep every unit and use the covariates without missing
    values.
    """
    geo_features = unit_pre_features(panel, GEO_ENV_COVARS)
    _, geo_propensity = fit_propensity(geo_features, GEO_ENV_COVARS)

    pre = panel[~panel["post"].astype(bool)]
    swh_missing = (
        pre.groupby("unit_id")["swh"].apply(lambda s: s.isna().all())
    )
    treated_units = geo_features[geo_features["treated"]]["unit_id"].values
    missing_swh = int(
        sum(swh_missing.get(unit, False) for unit in treated_units)
    )

    complete_panel = panel.copy()
    complete_units = swh_missing[~swh_missing].index
    complete_panel = complete_panel[
        complete_panel["unit_id"].isin(complete_units)
    ]

    headline = _nn_spec(
        "nn_geo_env", panel, GEO_ENV_COVARS, caliper
    )
    env_nn = _nn_spec(
        "nn_env_only", panel, ENV_COVARS, caliper
    )
    env_ipw = _ipw_spec(
        "ipw_env_only", panel, ENV_COVARS, trim
    )
    swh_nn = _nn_spec(
        "nn_env_swh_complete", complete_panel, ENV_SWH_COVARS, caliper
    )

    return MatchingStudy(
        n_units=int(panel["unit_id"].nunique()),
        n_treated_units=int(len(treated_units)),
        n_control_units=int(
            geo_features[~geo_features["treated"]]["unit_id"].nunique()
        ),
        n_treated_units_missing_swh=missing_swh,
        geo_propensity_separated=geo_propensity.separated,
        headline_two_by_two_att=headline.weighted_att,
        specs=[headline, env_nn, env_ipw, swh_nn],
    )
