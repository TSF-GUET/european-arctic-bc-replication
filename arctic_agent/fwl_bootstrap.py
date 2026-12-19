"""Bootstrap propagation of Frisch-Waugh-Lovell first-stage uncertainty.

The calendar-month adjustment is a two-stage Frisch-Waugh-Lovell procedure.
The first stage uses the pre-event rows to estimate the treated calendar-month
effects. It regresses the outcome on eleven treated-by-month indicators, with
December as the omitted month, while absorbing the unit and time fixed effects.
The second stage subtracts the fitted seasonal term from the treated outcome
and then fits the two-way fixed-effects regression on the adjusted outcome.

The first-stage month effects are estimated quantities rather than known
constants, so treating them as fixed would ignore their sampling uncertainty.
This module propagates that uncertainty with a pairs cluster bootstrap. Each
replicate resamples whole unit blocks with replacement, which preserves the
serial dependence inside each unit, and it then reruns the complete two-stage
procedure on the resampled panel. The first stage is therefore re-estimated
inside every replicate before the second stage runs.

Two distributions are reported for each event. The fixed-first-stage
distribution holds the original month effects constant while resampling the
units, and it isolates the second-stage uncertainty. The propagated
distribution re-estimates the month effects in every replicate, and it adds
the first-stage uncertainty. The two standard errors are nearly identical, so
the estimated seasonal component does not materially widen the uncertainty.
The region-level wild bootstrap and randomization tests remain the preferred
inference under the very small number of treated regions, and they are
reported separately in ``region_inference``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel

from .did.events import EVENT1, EVENT2
from .region_inference import build_event_frame

DEFAULT_REPLICATES = 999
DEFAULT_SEED = 20240701


class _Arr:
    """Fast array representation of one complete-case panel."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.u_idx = frame["unit_id"].astype("category").cat.codes.to_numpy()
        self.t_idx = frame["time"].astype("category").cat.codes.to_numpy()
        self.n_u = self.u_idx.max() + 1
        self.n_t = self.t_idx.max() + 1
        self.u_count = np.bincount(self.u_idx, minlength=self.n_u)
        self.t_count = np.bincount(self.t_idx, minlength=self.n_t)
        self.y = frame["y"].to_numpy(dtype=float)
        self.treatment = frame["treatment"].to_numpy(dtype=float)
        self.treated = frame["treated"].astype(bool).to_numpy()
        self.post = frame["post"].astype(bool).to_numpy()
        self.month = pd.to_datetime(frame["date"]).dt.month.to_numpy()


def _sub_arr(a: _Arr, mask: np.ndarray) -> _Arr:
    """Build a smaller array over a boolean mask and rebuild FE indices."""
    s = _Arr.__new__(_Arr)
    _, s.u_idx = np.unique(a.u_idx[mask], return_inverse=True)
    _, s.t_idx = np.unique(a.t_idx[mask], return_inverse=True)
    s.n_u = s.u_idx.max() + 1
    s.n_t = s.t_idx.max() + 1
    s.u_count = np.bincount(s.u_idx, minlength=s.n_u)
    s.t_count = np.bincount(s.t_idx, minlength=s.n_t)
    s.y = a.y[mask]
    s.treatment = a.treatment[mask]
    s.treated = a.treated[mask]
    s.post = a.post[mask]
    s.month = a.month[mask]
    return s


def _absorb(a: _Arr, z: np.ndarray, tol: float = 1e-10,
            max_iter: int = 5000) -> np.ndarray:
    """Remove unit and time fixed effects by alternating demeaning."""
    out = np.asarray(z, dtype=float).copy()
    for _ in range(max_iter):
        prev = out
        u_mean = np.bincount(a.u_idx, weights=out, minlength=a.n_u)
        out = out - u_mean[a.u_idx] / a.u_count[a.u_idx]
        t_mean = np.bincount(a.t_idx, weights=out, minlength=a.n_t)
        out = out - t_mean[a.t_idx] / a.t_count[a.t_idx]
        if np.max(np.abs(out - prev)) < tol:
            break
    return out


def _first_stage_theta(pre_a: _Arr) -> np.ndarray:
    """Estimate treated calendar-month effects on pre-event rows (Dec=0)."""
    y_r = _absorb(pre_a, pre_a.y)
    cols = []
    for month in range(1, 13):
        if month == 12:
            continue
        indicator = (pre_a.treated & (pre_a.month == month)).astype(float)
        cols.append(_absorb(pre_a, indicator))
    design = np.column_stack(cols)
    theta, *_ = np.linalg.lstsq(design, y_r, rcond=None)
    full = np.zeros(12)
    full[:11] = theta
    return full


def _twfe_att(a: _Arr) -> float:
    """Two-way fixed-effects treatment coefficient without calendar adjustment."""
    y_r = _absorb(a, a.y)
    t_r = _absorb(a, a.treatment)
    t_ss = t_r @ t_r
    if t_ss == 0.0:
        return float("nan")
    return float(t_r @ y_r / t_ss)


def _adjusted_att(a: _Arr, theta: np.ndarray) -> float:
    """Remove the treated seasonal term, then fit the TWFE treatment coefficient."""
    adjustment = a.treated * theta[a.month - 1]
    adjusted = a.y - adjustment
    y_r = _absorb(a, adjusted)
    t_r = _absorb(a, a.treatment)
    t_ss = t_r @ t_r
    if t_ss == 0.0:
        return float("nan")
    return float(t_r @ y_r / t_ss)


def _resample(a: _Arr, rng: np.random.Generator) -> _Arr:
    """Resample whole unit blocks with replacement and rebuild FE labels."""
    unit_rows = [np.flatnonzero(a.u_idx == j) for j in range(a.n_u)]
    drawn = rng.integers(0, a.n_u, size=a.n_u)
    order = np.concatenate([unit_rows[j] for j in drawn])
    b = _Arr.__new__(_Arr)
    b.u_idx = np.repeat(np.arange(a.n_u), a.u_count[drawn])
    b.t_idx = a.t_idx[order]
    b.n_u, b.n_t = a.n_u, a.n_t
    b.u_count = a.u_count[drawn]
    b.t_count = np.bincount(b.t_idx, minlength=b.n_t)
    b.y = a.y[order]
    b.treatment = a.treatment[order]
    b.treated = a.treated[order]
    b.post = a.post[order]
    b.month = a.month[order]
    return b


class BootstrapDist(BaseModel):
    """Summary of one bootstrap distribution of the treatment coefficient."""

    mean: float
    std_error: float
    ci_low: float
    ci_high: float


class EventFWLResult(BaseModel):
    """Calendar-month FWL bootstrap result for one event."""

    event_key: str
    event_title: str
    n_obs: int
    n_units: int
    n_times: int
    n_pre_rows: int
    unadjusted_att: float
    adjusted_att: float
    fixed_first_stage: BootstrapDist
    propagated_first_stage: BootstrapDist
    propagated_fixed_se_ratio: float
    n_replicates: int


class FWLBootstrapReport(BaseModel):
    """Complete Frisch-Waugh-Lovell bootstrap analysis for both events."""

    seed: int
    n_replicates: int
    events: tuple[EventFWLResult, ...]


def _dist(values: np.ndarray) -> BootstrapDist:
    """Summarize a bootstrap distribution, dropping degenerate replicates."""
    valid = values[~np.isnan(values)]
    return BootstrapDist(
        mean=round(float(valid.mean()), 4),
        std_error=round(float(valid.std(ddof=1)), 4),
        ci_low=round(float(np.percentile(valid, 2.5)), 4),
        ci_high=round(float(np.percentile(valid, 97.5)), 4),
    )


def _run_event(frame: pd.DataFrame, event, n_replicates: int,
               seed: int) -> EventFWLResult:
    """Run the fixed and propagated bootstrap for one event frame."""
    a = _Arr(frame)
    pre_a = _sub_arr(a, ~a.post)
    theta = _first_stage_theta(pre_a)
    unadjusted = _twfe_att(a)
    adjusted = _adjusted_att(a, theta)

    rng = np.random.default_rng(seed)
    fixed = np.empty(n_replicates)
    propagated = np.empty(n_replicates)
    for b in range(n_replicates):
        resampled = _resample(a, rng)
        fixed[b] = _adjusted_att(resampled, theta)
        pre_b = _sub_arr(resampled, ~resampled.post)
        theta_b = _first_stage_theta(pre_b)
        propagated[b] = _adjusted_att(resampled, theta_b)

    fixed_dist = _dist(fixed)
    propagated_dist = _dist(propagated)
    return EventFWLResult(
        event_key=event.key,
        event_title=event.title,
        n_obs=len(frame),
        n_units=a.n_u,
        n_times=a.n_t,
        n_pre_rows=len(pre_a.y),
        unadjusted_att=round(unadjusted, 4),
        adjusted_att=round(adjusted, 4),
        fixed_first_stage=fixed_dist,
        propagated_first_stage=propagated_dist,
        propagated_fixed_se_ratio=round(
            propagated_dist.std_error / fixed_dist.std_error, 4),
        n_replicates=n_replicates,
    )


def run_fwl_bootstrap(
    panel: pd.DataFrame,
    n_replicates: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
) -> FWLBootstrapReport:
    """Run the calendar-month FWL bootstrap on both events."""
    results = []
    for event in (EVENT1, EVENT2):
        frame = build_event_frame(panel, event).frame
        results.append(_run_event(frame, event, n_replicates, seed))
    return FWLBootstrapReport(
        seed=seed,
        n_replicates=n_replicates,
        events=tuple(results),
    )
