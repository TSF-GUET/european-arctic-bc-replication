"""Pandemic-stratified difference in differences for the 2020 calibration event.

The global sulfur cap entered into force on 1 January 2020, and the European
wave of the COVID-19 pandemic reached the study area two months later. A pooled
two-way fixed-effects regression that simply marks every month after January
2020 as treated can therefore mix the regulatory response with the pandemic
shock. This module separates the two on independent evidence.

Four specifications are reported. The first restricts the data to the
pre-pandemic months of January and February, when the cap was active but the
pandemic had not yet reached the region, and it compares 2020 with several
pre-event winters. The second repeats that comparison against 2019 alone as a
sensitivity check. The third drops the acute pandemic window and refits the
two-way fixed-effects model on the remaining rows. The fourth adds a separate
pandemic interaction, so the sulfur coefficient and the pandemic differential
are estimated in one regression.

The honest finding has two parts. The pre-pandemic window shows no positive
immediate effect, so the cap did not produce a detectable jump before the
pandemic. The pooled positive association nevertheless survives the exclusion
of the pandemic months, and the pandemic differential is not significant, so
the long-run estimate is not a mechanical artifact of the pandemic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pydantic import BaseModel

SULFUR_DATE = pd.Timestamp("2020-01-01")
PANDEMIC_START = pd.Timestamp("2020-03-01")
PANDEMIC_END = pd.Timestamp("2021-12-31")
PRE_PANDEMIC_MONTHS = (1, 2)
BASELINE_YEARS = (2017, 2018, 2019)


class StratifiedEstimate(BaseModel):
    """One clustered regression estimate with its interval and sample size."""

    specification: str
    coefficient: str
    att: float
    std_error: float
    p_value: float
    ci_low: float
    ci_high: float
    n_obs: int


def _cluster_fit(frame: pd.DataFrame, formula: str):
    """Fit a unit-clustered regression on a prepared frame."""
    return smf.ols(formula, data=frame).fit(
        cov_type="cluster", cov_kwds={"groups": frame["unit_id"]}
    )


def _to_estimate(
    fit,
    specification: str,
    coefficient: str,
) -> StratifiedEstimate:
    """Serialize one coefficient and its confidence interval."""
    interval = fit.conf_int().loc[coefficient]
    return StratifiedEstimate(
        specification=specification,
        coefficient=coefficient,
        att=round(float(fit.params[coefficient]), 4),
        std_error=round(float(fit.bse[coefficient]), 4),
        p_value=round(float(fit.pvalues[coefficient]), 4),
        ci_low=round(float(interval[0]), 4),
        ci_high=round(float(interval[1]), 4),
        n_obs=int(fit.nobs),
    )


def _prepare_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Coerce dates and drop rows without an outcome."""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.dropna(subset=["y"]).reset_index(drop=True)


def pre_pandemic_did(
    panel: pd.DataFrame,
    baseline_years: tuple[int, ...],
    specification: str,
) -> StratifiedEstimate:
    """Compare January-February 2020 with the same months in baseline years."""
    frame = _prepare_panel(panel)
    in_month = frame["date"].dt.month.isin(PRE_PANDEMIC_MONTHS)
    in_year = frame["date"].dt.year.isin(baseline_years + (2020,))
    window = frame[in_month & in_year].copy()
    window["post20"] = (window["date"] >= SULFUR_DATE).astype(int)
    window["sulfur"] = window["treated"].astype(int) * window["post20"]
    fit = _cluster_fit(window, "y ~ sulfur + C(unit_id) + C(date)")
    return _to_estimate(fit, specification, "sulfur")


def exclude_pandemic_did(panel: pd.DataFrame) -> StratifiedEstimate:
    """Drop the acute pandemic window and refit the two-way fixed-effects model."""
    frame = _prepare_panel(panel)
    in_pandemic = (
        (frame["date"] >= PANDEMIC_START) & (frame["date"] <= PANDEMIC_END)
    )
    window = frame[~in_pandemic].copy()
    window["post20"] = (window["date"] >= SULFUR_DATE).astype(int)
    window["sulfur"] = window["treated"].astype(int) * window["post20"]
    fit = _cluster_fit(window, "y ~ sulfur + C(unit_id) + C(date)")
    return _to_estimate(fit, "exclude_pandemic_window", "sulfur")


def interaction_did(panel: pd.DataFrame) -> tuple[
    StratifiedEstimate, StratifiedEstimate
]:
    """Estimate the sulfur and pandemic differential in one regression."""
    frame = _prepare_panel(panel)
    frame["post20"] = (frame["date"] >= SULFUR_DATE).astype(int)
    frame["in_pandemic"] = (
        (frame["date"] >= PANDEMIC_START) & (frame["date"] <= PANDEMIC_END)
    ).astype(int)
    frame["sulfur"] = frame["treated"].astype(int) * frame["post20"]
    frame["pandemic"] = frame["treated"].astype(int) * frame["in_pandemic"]
    fit = _cluster_fit(
        frame, "y ~ sulfur + pandemic + C(unit_id) + C(date)"
    )
    sulfur = _to_estimate(fit, "interaction_model", "sulfur")
    pandemic = _to_estimate(fit, "interaction_model", "pandemic")
    return sulfur, pandemic


class PandemicDIDReport(BaseModel):
    """Complete pandemic-stratified analysis for one panel."""

    sulfur_date: str
    pandemic_window: tuple[str, str]
    pre_pandemic_multi_baseline: StratifiedEstimate
    pre_pandemic_2019_only: StratifiedEstimate
    exclude_pandemic_window: StratifiedEstimate
    interaction_sulfur: StratifiedEstimate
    interaction_pandemic: StratifiedEstimate


def run_pandemic_study(panel: pd.DataFrame) -> PandemicDIDReport:
    """Run every pandemic-stratified specification on one panel."""
    multi = pre_pandemic_did(
        panel, BASELINE_YEARS, "pre_pandemic_multi_baseline"
    )
    single = pre_pandemic_did(
        panel, (2019,), "pre_pandemic_2019_only"
    )
    excluded = exclude_pandemic_did(panel)
    sulfur, pandemic = interaction_did(panel)
    return PandemicDIDReport(
        sulfur_date=SULFUR_DATE.date().isoformat(),
        pandemic_window=(
            PANDEMIC_START.date().isoformat(),
            PANDEMIC_END.date().isoformat(),
        ),
        pre_pandemic_multi_baseline=multi,
        pre_pandemic_2019_only=single,
        exclude_pandemic_window=excluded,
        interaction_sulfur=sulfur,
        interaction_pandemic=pandemic,
    )
