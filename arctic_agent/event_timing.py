"""Event-timing diagnostics for the 2020 calibration event.

The headline two-way fixed-effects estimate pools the whole 2013-2026 window,
so it can conflate the 2020 sulfur cap with later policy, the pandemic and
long-run structural change. The seasonally adjusted event study already shows
no distinct jump at January 2020. This module makes that conclusion precise
with three complementary tests that do not rely on a single modeling choice.

``narrow_window_did`` restricts the panel to 2018-2021, which removes the 2024
Arctic ban and long-run drift, and refits the two-way fixed-effects model.
``within_treated_shift`` drops the open-sea controls entirely and tests a
January 2020 level shift on the seasonally adjusted treated series.
``structural_break_search`` scans every candidate date for a level-and-trend
break and reports where the strongest break falls relative to January 2020.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pydantic import BaseModel

EVENT_2020 = pd.Timestamp("2020-01-01")
NARROW_START = pd.Timestamp("2018-01-01")
NARROW_END = pd.Timestamp("2021-12-31")


class NarrowWindowResult(BaseModel):
    """Short-window two-way fixed-effects and two-by-two estimates."""

    window_start: str
    window_end: str
    twfe_att: float
    twfe_se: float
    twfe_p_value: float
    twfe_ci_low: float
    twfe_ci_high: float
    two_by_two_att: float
    n_obs: int
    n_units: int
    n_periods: int


class WithinTreatedResult(BaseModel):
    """Level-shift test on the seasonally adjusted treated series."""

    level_shift_2020: float
    se: float
    p_value: float
    ci_low: float
    ci_high: float
    n_months: int


class BreakpointProfile(BaseModel):
    """Chow F statistic at one candidate break."""

    date: str
    chow_f: float


class StructuralBreakResult(BaseModel):
    """Outcome of the level-and-trend break search."""

    best_break_date: str
    best_chow_f: float
    chow_f_at_2020: float
    rank_of_2020: int
    n_candidates: int
    profile: list[BreakpointProfile]


class EventTimingReport(BaseModel):
    """The three event-timing diagnostics together."""

    narrow_window: NarrowWindowResult
    within_treated: WithinTreatedResult
    structural_break: StructuralBreakResult


def treated_monthly_series(panel: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted treated monthly mean with a calendar-month column."""
    treated = panel[panel["treated"].astype(bool)].copy()
    treated["date"] = pd.to_datetime(treated["date"])
    series = treated.groupby("date")["y"].mean().reset_index()
    series["month"] = series["date"].dt.month
    return series.sort_values("date").reset_index(drop=True)


def seasonally_adjusted_treated(panel: pd.DataFrame) -> pd.DataFrame:
    """Remove the recurring calendar-month pattern from the treated series."""
    series = treated_monthly_series(panel)
    fit = smf.ols("y ~ C(month)", data=series).fit()
    series["adj_y"] = fit.resid
    series["t"] = np.arange(1, len(series) + 1)
    return series


def narrow_window_did(panel: pd.DataFrame) -> NarrowWindowResult:
    """Refit the two-way fixed-effects model on the 2018-2021 window."""
    work = panel.copy()
    work["date"] = pd.to_datetime(work["date"])
    window = work[
        (work["date"] >= NARROW_START) & (work["date"] <= NARROW_END)
    ].copy()
    window["post_2020"] = (window["date"] >= EVENT_2020).astype(int)
    window["active"] = (
        window["treated"].astype(int) * window["post_2020"]
    )
    fit_df = window.dropna(subset=["y"]).reset_index(drop=True)
    fit = smf.ols(
        "y ~ active + C(unit_id) + C(date)", data=fit_df
    ).fit(cov_type="cluster", cov_kwds={"groups": fit_df["unit_id"]})
    ci = fit.conf_int().loc["active"]

    # Two-by-two equal-weighted estimate for the same window.
    means = fit_df.groupby(["treated", "post_2020"])["y"].mean()
    two_by_two = float(
        (means[(True, 1)] - means[(True, 0)])
        - (means[(False, 1)] - means[(False, 0)])
    )
    return NarrowWindowResult(
        window_start=NARROW_START.date().isoformat(),
        window_end=NARROW_END.date().isoformat(),
        twfe_att=round(float(fit.params["active"]), 4),
        twfe_se=round(float(fit.bse["active"]), 4),
        twfe_p_value=round(float(fit.pvalues["active"]), 4),
        twfe_ci_low=round(float(ci[0]), 4),
        twfe_ci_high=round(float(ci[1]), 4),
        two_by_two_att=round(two_by_two, 4),
        n_obs=int(fit.nobs),
        n_units=int(fit_df["unit_id"].nunique()),
        n_periods=int(fit_df["date"].nunique()),
    )


def within_treated_shift(panel: pd.DataFrame) -> WithinTreatedResult:
    """Test a January 2020 level shift with a linear trend control."""
    series = seasonally_adjusted_treated(panel)
    series["post_2020"] = (series["date"] >= EVENT_2020).astype(int)
    fit = smf.ols("adj_y ~ post_2020 + t", data=series).fit()
    ci = fit.conf_int().loc["post_2020"]
    return WithinTreatedResult(
        level_shift_2020=round(float(fit.params["post_2020"]), 4),
        se=round(float(fit.bse["post_2020"]), 4),
        p_value=round(float(fit.pvalues["post_2020"]), 4),
        ci_low=round(float(ci[0]), 4),
        ci_high=round(float(ci[1]), 4),
        n_months=int(len(series)),
    )


def _chow_f(series: pd.DataFrame, break_index: int) -> float:
    """Chow F for a joint level-and-trend break at one row index.

    The constrained model fits one intercept and one trend, while the
    unconstrained model adds a break indicator and its interaction with the
    trend. The F statistic compares their residual sums of squares.
    """
    n = len(series)
    constrained = smf.ols("adj_y ~ t", data=series).fit()
    rss_constrained = float(constrained.ssr)

    work = series.copy()
    work["brk"] = (work["t"] > break_index).astype(int)
    work["brk_t"] = work["brk"] * work["t"]
    unconstrained = smf.ols(
        "adj_y ~ t + brk + brk_t", data=work
    ).fit()
    rss_unconstrained = float(unconstrained.ssr)

    k = 2  # Extra parameters: break level and break trend.
    denominator = rss_unconstrained / (n - 4)
    return float(((rss_constrained - rss_unconstrained) / k) / denominator)


def structural_break_search(
    panel: pd.DataFrame,
    trim_fraction: float = 0.15,
) -> StructuralBreakResult:
    """Scan interior candidate dates for the strongest level-and-trend break."""
    series = seasonally_adjusted_treated(panel)
    n = len(series)
    margin = int(round(n * trim_fraction))
    candidates = list(range(margin, n - margin + 1))

    profile: list[BreakpointProfile] = []
    for break_index in candidates:
        f_value = _chow_f(series, break_index)
        # The break takes effect in the month after break_index, so label the
        # profile with the first month in which the break is active.
        first_active = series.loc[
            series["t"] == break_index + 1, "date"
        ].iloc[0]
        label = pd.Timestamp(first_active).strftime("%Y-%m")
        profile.append(
            BreakpointProfile(date=label, chow_f=round(f_value, 4))
        )

    ordered = sorted(profile, key=lambda item: item.chow_f, reverse=True)
    best = ordered[0]
    f_at_2020 = next(
        item.chow_f for item in profile
        if item.date == EVENT_2020.strftime("%Y-%m")
    )
    rank_of_2020 = 1 + sum(
        item.chow_f > f_at_2020 for item in profile
    )
    return StructuralBreakResult(
        best_break_date=best.date,
        best_chow_f=best.chow_f,
        chow_f_at_2020=round(f_at_2020, 4),
        rank_of_2020=int(rank_of_2020),
        n_candidates=len(candidates),
        profile=profile,
    )


def run_event_timing(panel: pd.DataFrame) -> EventTimingReport:
    """Run all three event-timing diagnostics on one panel."""
    return EventTimingReport(
        narrow_window=narrow_window_did(panel),
        within_treated=within_treated_shift(panel),
        structural_break=structural_break_search(panel),
    )
