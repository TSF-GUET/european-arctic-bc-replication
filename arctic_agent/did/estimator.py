"""Difference-in-differences estimators built on statsmodels.

Two specifications are provided, both with unit-clustered robust standard
errors:

``estimate_twfe`` fits the canonical two-way fixed-effects regression
``y ~ treatment + unit FE + time FE``; the coefficient on ``treatment`` is the
average treatment effect.

``estimate_event_study`` fits a dynamic specification with one indicator per
relative event time for the treated group, omitting the period immediately
before the event (``-1``) as the reference. Pre-treatment coefficients should
be statistically indistinguishable from zero under parallel trends, while
post-treatment coefficients trace the dynamic effect path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .data import PanelData
from .results import DIDResult, EventStudyResult


def _indicator_name(relative_time: int) -> str:
    """Patsy-safe column name for an event-time indicator."""
    if relative_time < 0:
        return f"rt_m{abs(relative_time)}"
    return f"rt_p{relative_time}"


def _cluster_fit(formula: str, data):
    model = smf.ols(formula, data=data)
    return model.fit(
        cov_type="cluster",
        cov_kwds={"groups": data["unit_id"]},
    )


def _validate_controls(df, control_columns):
    """Validate regression controls before fitting.

    A control constant across units within every period is collinear with the
    time fixed effects and cannot be identified, so that case raises with a
    clear message. Missing values are handled by dropping incomplete rows
    before the fit rather than relying on statsmodels' internal dropna, which
    can leave the cluster groups out of sync with the design matrix.
    """
    present = [c for c in control_columns if c in df.columns]
    if not present:
        return present

    collinear = [
        c for c in present
        if (df.groupby("time")[c].nunique(dropna=False) <= 1).all()
    ]
    if collinear:
        raise ValueError(
            f"Controls {collinear} are constant across units within each "
            "period, so they are perfectly collinear with the time fixed "
            "effects and cannot be identified. Use cell- or vessel-level "
            "covariates that vary across units rather than a regional daily "
            "average."
        )
    return present


def _build_event_study_frame(panel: PanelData, baseline_time: int):
    """Return the design frame, indicator names and observed relative times."""
    df = panel.frame.copy()
    relative_times = sorted(
        df.loc[df["treated"].astype(bool), "relative_time"].unique().tolist()
    )
    if baseline_time not in relative_times:
        raise ValueError(
            f"Baseline period {baseline_time} is not observed; choose one of "
            f"{relative_times}."
        )
    indicator_cols = []
    for k in relative_times:
        if k == baseline_time:
            continue
        col = _indicator_name(k)
        df[col] = (
            df["treated"].astype(bool) & (df["relative_time"] == k)
        ).astype(int)
        indicator_cols.append(col)
    return df, indicator_cols, relative_times


def _season_month_name(month: int) -> str:
    """Patsy-safe column name for a treated calendar-month indicator."""
    return f"sm_{month:02d}"


def _estimate_treated_month_effects(df, month_baseline: int = 12):
    """Estimate treated calendar-month effects using pre-event rows only.

    The pre-event window repeats every calendar month across several years,
    so the treated-versus-control month contrast is identified even though
    each relative time maps to a single period. Restricting the fit to
    pre-event rows prevents the post-event treatment from leaking into the
    estimated seasonal pattern. ``month_baseline`` is the omitted month.
    """
    if "date" not in df.columns:
        raise ValueError(
            "Calendar-month controls require a 'date' column in the panel frame."
        )

    pre = df[~df["post"].astype(bool)].copy()
    if pre.empty:
        raise ValueError(
            "No pre-event rows are available to estimate the calendar-month "
            "effects. Provide multiple pre-event years."
        )
    pre["_month"] = pd.to_datetime(pre["date"]).dt.month
    season_cols = []
    for month in range(1, 13):
        if month == month_baseline:
            continue
        col = _season_month_name(month)
        pre[col] = (
            pre["treated"].astype(bool) & (pre["_month"] == month)
        ).astype(int)
        season_cols.append(col)

    formula = (
        "y ~ " + " + ".join(season_cols)
        + " + C(unit_id) + C(time)"
    )
    fit = _cluster_fit(formula, data=pre.dropna(subset=["y"]))

    effects = {month: 0.0 for month in range(1, 13)}
    for month in range(1, 13):
        if month == month_baseline:
            continue
        effects[month] = float(fit.params[_season_month_name(month)])
    return effects


def estimate_twfe(panel: PanelData, control_columns=None) -> DIDResult:
    """Estimate the average treatment effect with two-way fixed effects.

    ``control_columns`` optionally names covariates (for example the
    cell-level u10, v10, swh, sic) to add as controls; columns absent from
    the frame are ignored. Incomplete rows are dropped before the fit, so the
    reported ``n_obs`` reflects the sample actually used and the clustered
    covariance stays aligned with the design matrix.
    """
    df = panel.frame
    formula = "y ~ treatment"
    present = []
    if control_columns:
        present = _validate_controls(df, control_columns)
        if present:
            formula += " + " + " + ".join(present)
    formula += " + C(unit_id) + C(time)"
    fit_df = df.dropna(subset=["y", "unit_id", "treatment"] + present)
    result = _cluster_fit(formula, data=fit_df)
    ci = result.conf_int().loc["treatment"]
    return DIDResult(
        att=float(result.params["treatment"]),
        std_error=float(result.bse["treatment"]),
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        p_value=float(result.pvalues["treatment"]),
        n_obs=int(result.nobs),
        n_units=panel.n_units,
        n_periods=panel.n_periods,
        r_squared=float(result.rsquared),
    )


def estimate_event_study(
    panel: PanelData,
    baseline_time: int = -1,
    calendar_month_fe: bool = False,
    month_baseline: int = 12,
) -> EventStudyResult:
    """Estimate dynamic effects over relative event time.

    When ``calendar_month_fe`` is true, the treated group's regular
    calendar-month pattern is estimated from pre-event rows and removed from
    the outcome before the event study. This stops a recurring treated
    seasonal response from being mistaken for a post-event dynamic effect.
    The unadjusted specification is retained when the flag stays false.
    """
    df, indicator_cols, relative_times = _build_event_study_frame(
        panel, baseline_time
    )
    # Drop incomplete rows before the fit, as in the TWFE estimator, so the
    # cluster groups stay aligned with the design matrix.
    df = df.dropna(subset=["y"]).reset_index(drop=True)

    month_effects = None
    if calendar_month_fe:
        month_effects = _estimate_treated_month_effects(
            df, month_baseline=month_baseline
        )
        months = pd.to_datetime(df["date"]).dt.month
        adjustment = np.where(
            df["treated"].astype(bool),
            months.map(month_effects).astype(float),
            0.0,
        )
        df["y"] = df["y"].astype(float) - adjustment

    # An indicator with no treated variation after dropping is not identified
    # and would make the design rank deficient, so it is excluded from the fit.
    active_cols = [col for col in indicator_cols if df[col].sum() > 0]
    formula = (
        "y ~ " + " + ".join(active_cols)
        + " + C(unit_id) + C(time)"
    )
    result = _cluster_fit(formula, data=df)
    ci = result.conf_int()

    coefficients, std_errors, ci_low, ci_high, ordered_times = [], [], [], [], []
    for k in relative_times:
        ordered_times.append(k)
        if k == baseline_time:
            # The reference period is normalized to zero by construction.
            coefficients.append(0.0)
            std_errors.append(0.0)
            ci_low.append(0.0)
            ci_high.append(0.0)
        else:
            col = _indicator_name(k)
            if col not in active_cols:
                # No treated variation in this period, so the coefficient is
                # not identified rather than estimated as zero.
                coefficients.append(float("nan"))
                std_errors.append(float("nan"))
                ci_low.append(float("nan"))
                ci_high.append(float("nan"))
                continue
            coefficients.append(float(result.params[col]))
            std_errors.append(float(result.bse[col]))
            ci_low.append(float(ci.loc[col, 0]))
            ci_high.append(float(ci.loc[col, 1]))

    return EventStudyResult(
        relative_times=ordered_times,
        coefficients=coefficients,
        std_errors=std_errors,
        ci_low=ci_low,
        ci_high=ci_high,
        baseline_time=baseline_time,
        month_effects=month_effects,
    )
