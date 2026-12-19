"""Identification diagnostics for the two-event DiD design.

Three checks translate the identification assumptions into explicit go/no-go
verdicts:

``test_parallel_trends`` runs a joint Wald test on all pre-treatment event-study
coefficients. Failure to reject the null (all pre effects equal zero) is
consistent with parallel trends.

``placebo_lead_time`` places a fictitious event inside the pre-treatment window
and re-estimates the TWFE model. A spurious effect there signals that the
specification would have produced an effect even without the policy.

``placebo_random_assignment`` permutes treated-group labels and compares the
real estimate with the resulting placebo distribution. The real effect should
lie in the tails of that distribution.
"""

from __future__ import annotations

import numpy as np

from .data import PanelData
from .estimator import (
    _build_event_study_frame,
    _cluster_fit,
    _indicator_name,
    estimate_twfe,
)
from .results import DiagnosticReport, DiagnosticResult


def test_parallel_trends(
    panel: PanelData, baseline_time: int = -1
) -> DiagnosticResult:
    """Joint Wald test that all pre-treatment coefficients are zero."""
    df, indicator_cols, relative_times = _build_event_study_frame(
        panel, baseline_time
    )
    formula = (
        "y ~ " + " + ".join(indicator_cols) + " + C(unit_id) + C(time)"
    )
    fit = _cluster_fit(formula, df)
    pre_cols = [
        _indicator_name(k) for k in relative_times if k < baseline_time
    ]
    hypothesis = " = 0, ".join(pre_cols) + " = 0"
    wald = fit.wald_test(hypothesis, use_f=True)
    statistic = float(np.asarray(wald.statistic).ravel()[0])
    p_value = float(np.asarray(wald.pvalue).ravel()[0])
    passed = p_value > 0.05
    return DiagnosticResult(
        name="Parallel trends (joint Wald on pre-event coefficients)",
        passed=passed,
        detail=(
            "Pre-treatment effects are jointly indistinguishable from zero "
            f"(F={statistic:.3f}, p={p_value:.3f}), so parallel trends is "
            "not rejected."
        )
        if passed
        else (
            f"Pre-treatment effects are jointly significant (F={statistic:.3f}, "
            f"p={p_value:.3f}), which rejects parallel trends."
        ),
        statistic=statistic,
        p_value=p_value,
    )


def placebo_lead_time(
    panel: PanelData, lead_periods: int = 6
) -> DiagnosticResult:
    """Placebo event placed within the real pre-treatment window."""
    real_event = panel.event_time
    placebo_event = real_event - lead_periods
    sub = panel.frame.loc[panel.frame["time"] < real_event].copy()
    sub["post"] = (sub["time"] >= placebo_event).astype(int)
    sub["treatment"] = (
        sub["treated"].astype(bool) & sub["post"].astype(bool)
    ).astype(int)
    fit = _cluster_fit(
        "y ~ treatment + C(unit_id) + C(time)", sub
    )
    att = float(fit.params["treatment"])
    p_value = float(fit.pvalues["treatment"])
    passed = p_value >= 0.05
    return DiagnosticResult(
        name=f"Placebo event {lead_periods} periods before the real event",
        passed=passed,
        detail=(
            f"The fictitious event yields no significant effect (ATT={att:.3f}, "
            f"p={p_value:.3f}), as expected."
        )
        if passed
        else (
            f"The fictitious event yields a significant effect (ATT={att:.3f}, "
            f"p={p_value:.3f}), which indicates a pre-existing divergence."
        ),
        statistic=att,
        p_value=p_value,
    )


def placebo_random_assignment(
    panel: PanelData, n_perm: int = 200, seed: int = 123
) -> DiagnosticResult:
    """Permute treated labels and compare against the real estimate."""
    rng = np.random.default_rng(seed)
    real_att = estimate_twfe(panel).att
    units = panel.frame["unit_id"].unique()
    n_treated = len(panel.treated_units)

    placebo_atts = np.empty(n_perm)
    for i in range(n_perm):
        chosen = rng.choice(units, size=n_treated, replace=False)
        df = panel.frame.copy()
        df["treated"] = df["unit_id"].isin(chosen).astype(int)
        df["treatment"] = (
            df["treated"].astype(bool) & df["post"].astype(bool)
        ).astype(int)
        fit = _cluster_fit(
            "y ~ treatment + C(unit_id) + C(time)", df
        )
        placebo_atts[i] = fit.params["treatment"]

    empirical_p = float(
        np.mean(np.abs(placebo_atts) >= abs(real_att))
    )
    passed = empirical_p < 0.05
    return DiagnosticResult(
        name=f"Random-assignment placebo ({n_perm} permutations)",
        passed=passed,
        detail=(
            f"The real ATT ({real_att:.3f}) exceeds the placebo distribution "
            f"(empirical p={empirical_p:.3f}), so it is unlikely to arise from "
            "random group labels."
        )
        if passed
        else (
            f"The real ATT ({real_att:.3f}) is not distinguishable from the "
            f"placebo distribution (empirical p={empirical_p:.3f})."
        ),
        statistic=float(real_att),
        p_value=empirical_p,
    )


def run_diagnostics(
    panel: PanelData, *, n_perm: int = 200
) -> DiagnosticReport:
    """Run the full identification diagnostic suite."""
    report = DiagnosticReport()
    report.add(test_parallel_trends(panel))
    report.add(placebo_lead_time(panel))
    report.add(placebo_random_assignment(panel, n_perm=n_perm))
    return report
