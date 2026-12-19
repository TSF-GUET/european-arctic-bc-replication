"""Region-aware inference under few treated clusters.

The policy is assigned at the level of four regions, while the regressions are
run on 267 cells. Cell-level clustering therefore treats cells inside one
region as independent, and it understates uncertainty. This module moves every
inference to the region level. It reports a region-clustered robust standard
error, a wild cluster bootstrap that is designed for few clusters, and an exact
randomization test that reassigns the treated label across regions rather than
cells.

The two-way fixed effects are absorbed by an alternating unit and time
demeaning step, which is algebraically identical to adding unit and time dummy
variables but fast enough to support thousands of bootstrap iterations. The
point estimate from this routine is checked against the dummy-variable
regression in the test suite.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .did.events import EVENT1, EventConfig
from .robustness import add_region

# Wild bootstrap weight distributions. Rademacher uses two symmetric points,
# while the six-point Webb distribution supplies many more distinct draws when
# the number of clusters is very small.
RADEMACHER_POINTS = (-1.0, 1.0)
WEBB_POINTS = (
    -np.sqrt(1.5), -1.0, -np.sqrt(0.5),
    np.sqrt(0.5), 1.0, np.sqrt(1.5),
)


@dataclass
class EventIndex:
    """Precomputed integer indices and counts for one event frame."""

    frame: pd.DataFrame
    u_idx: np.ndarray
    t_idx: np.ndarray
    r_idx: np.ndarray
    n_u: int
    n_t: int
    n_r: int
    u_count: np.ndarray
    t_count: np.ndarray
    region_codes: np.ndarray


def build_event_frame(panel: pd.DataFrame, event: EventConfig) -> EventIndex:
    """Return the complete-case frame and indices for one event."""
    df = panel.copy()
    df["date"] = pd.to_datetime(df["date"])
    if event.key == "hfo2024":
        df["post"] = df["date"] >= pd.Timestamp(event.event_date)
    df["treated"] = df["treated"].astype(bool)
    df["treatment"] = (df["treated"] & df["post"].astype(bool)).astype(int)
    df = add_region(df).dropna(subset=["y"]).reset_index(drop=True)

    _, u_idx = np.unique(df["unit_id"].values, return_inverse=True)
    _, t_idx = np.unique(df["time"].values, return_inverse=True)
    r_codes, r_idx = np.unique(df["region"].values, return_inverse=True)
    n_u, n_t, n_r = u_idx.max() + 1, t_idx.max() + 1, len(r_codes)
    return EventIndex(
        frame=df,
        u_idx=u_idx,
        t_idx=t_idx,
        r_idx=r_idx,
        n_u=n_u,
        n_t=n_t,
        n_r=n_r,
        u_count=np.bincount(u_idx, minlength=n_u),
        t_count=np.bincount(t_idx, minlength=n_t),
        region_codes=r_codes,
    )


def absorb(idx: EventIndex, x, tol: float = 1e-10, max_iter: int = 5000) -> np.ndarray:
    """Remove unit and time fixed effects by alternating demeaning."""
    z = np.asarray(x, dtype=float).copy()
    for _ in range(max_iter):
        prev = z
        u_mean = np.bincount(idx.u_idx, weights=z, minlength=idx.n_u)
        z = z - u_mean[idx.u_idx] / idx.u_count[idx.u_idx]
        t_mean = np.bincount(idx.t_idx, weights=z, minlength=idx.n_t)
        z = z - t_mean[idx.t_idx] / idx.t_count[idx.t_idx]
        if np.max(np.abs(z - prev)) < tol:
            break
    return z


def point_estimate(idx: EventIndex) -> dict:
    """Compute the FE-absorbed point estimate and restricted residual."""
    y = idx.frame["y"].values
    treatment = idx.frame["treatment"].values
    resid = absorb(idx, y)
    t_dot = absorb(idx, treatment)
    beta = float(t_dot @ resid / (t_dot @ t_dot))
    restricted_fitted = y - resid
    return {
        "att": beta,
        "restricted_residual": resid,
        "treatment_dot": t_dot,
        "restricted_fitted": restricted_fitted,
    }


def region_crve(idx: EventIndex) -> dict:
    """Fit the dummy regression with region-clustered robust standard errors."""
    df = idx.frame
    fit = smf.ols(
        "y ~ treatment + C(unit_id) + C(time)", data=df
    ).fit(cov_type="cluster", cov_kwds={"groups": df["region"]})
    conf = fit.conf_int().loc["treatment"]
    return {
        "att": float(fit.params["treatment"]),
        "region_se": float(fit.bse["treatment"]),
        "p_value": float(fit.pvalues["treatment"]),
        "ci_low": float(conf[0]),
        "ci_high": float(conf[1]),
        "n_clusters": idx.n_r,
    }


def wcr_rademacher(idx: EventIndex, point: dict, observed_beta: float) -> dict:
    """Enumerate every Rademacher sign vector for an exact wild bootstrap."""
    resid = point["restricted_residual"]
    fitted = point["restricted_fitted"]
    t_dot = point["treatment_dot"]
    betas = []
    for sign in itertools.product(RADEMACHER_POINTS, repeat=idx.n_r):
        weights = np.asarray(sign)[idx.r_idx]
        y_dot = absorb(idx, fitted + resid * weights)
        betas.append(float(t_dot @ y_dot / (t_dot @ t_dot)))
    betas = np.asarray(betas)
    p_value = float(np.mean(np.abs(betas) >= abs(observed_beta)))
    return {
        "kind": "rademacher",
        "n_sign_vectors": int(len(betas)),
        "p_value": p_value,
        "bootstrap_att": betas.tolist(),
    }


def wcr_webb(
    idx: EventIndex,
    point: dict,
    observed_beta: float,
    n_rep: int,
    seed: int,
) -> dict:
    """Run the six-point Webb wild cluster bootstrap by Monte Carlo."""
    resid = point["restricted_residual"]
    fitted = point["restricted_fitted"]
    t_dot = point["treatment_dot"]
    rng = np.random.default_rng(seed)
    betas = np.empty(n_rep)
    for i in range(n_rep):
        sign = rng.choice(WEBB_POINTS, size=idx.n_r)
        weights = sign[idx.r_idx]
        y_dot = absorb(idx, fitted + resid * weights)
        betas[i] = float(t_dot @ y_dot / (t_dot @ t_dot))
    # The plus-one correction keeps the Monte Carlo p value above zero.
    p_value = float((1 + np.sum(np.abs(betas) >= abs(observed_beta))) / (1 + n_rep))
    return {
        "kind": "webb6",
        "n_rep": int(n_rep),
        "seed": seed,
        "p_value": p_value,
        "bootstrap_att_mean": float(np.mean(betas)),
        "bootstrap_att_std": float(np.std(betas, ddof=1)),
    }


def region_randomization(idx: EventIndex) -> dict:
    """Enumerate every two-region treated assignment as an exact permutation."""
    y = idx.frame["y"].values
    post = idx.frame["post"].values.astype(bool)
    y_dot = absorb(idx, y)

    observed_regions = set(int(r) for r in idx.r_idx[idx.frame["treated"].values])
    assignments = []
    for combo in itertools.combinations(range(idx.n_r), 2):
        pseudo_treated = np.isin(idx.r_idx, combo)
        pseudo_treatment = (pseudo_treated & post).astype(int)
        t_dot = absorb(idx, pseudo_treatment)
        beta = float(t_dot @ y_dot / (t_dot @ t_dot))
        assignments.append(
            {
                "treated_regions": [str(idx.region_codes[r]) for r in combo],
                "att": beta,
                "is_observed": set(combo) == observed_regions,
            }
        )

    observed_beta = next(item["att"] for item in assignments if item["is_observed"])
    p_value = float(
        np.mean([abs(item["att"]) >= abs(observed_beta) for item in assignments])
    )
    return {
        "n_combinations": int(len(assignments)),
        "minimum_two_sided_p": round(1.0 / len(assignments), 4),
        "observed_att": observed_beta,
        "p_value": p_value,
        "per_assignment": assignments,
    }


def run_event_inference(
    panel: pd.DataFrame,
    event: EventConfig,
    webb_rep: int = 9999,
    seed: int = 20240701,
) -> dict:
    """Run the full region-aware inference for one event."""
    idx = build_event_frame(panel, event)
    point = point_estimate(idx)
    observed_beta = point["att"]
    crve = region_crve(idx)
    rademacher = wcr_rademacher(idx, point, observed_beta)
    webb = wcr_webb(idx, point, observed_beta, webb_rep, seed)
    randomization = region_randomization(idx)
    return {
        "event_key": event.key,
        "event_date": event.event_date,
        "n_regions": idx.n_r,
        "n_obs": int(len(idx.frame)),
        "n_units": int(idx.n_u),
        "n_periods": int(idx.n_t),
        "region_unit_counts": {
            str(name): int((idx.r_idx == i).sum())
            for i, name in enumerate(idx.region_codes)
        },
        "observed_att": observed_beta,
        "region_crve": crve,
        "wild_cluster_bootstrap": {
            "rademacher": rademacher,
            "webb6": webb,
        },
        "region_randomization": randomization,
    }
