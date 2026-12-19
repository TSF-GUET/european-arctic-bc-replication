"""Monte Carlo validation of the causal pipeline (reviewer point M8).

A single run that recovers an implanted effect on one synthetic panel is open
to the circularity objection, because the synthetic data generator and the
estimator could share the same structure. This module instead evaluates the
frequentist properties of the production estimator over many independent
noise realizations, and it adds the negative controls and misspecification
cases that the reviewer requests.

Five scenarios are exercised. The correctly specified non-zero-effect
scenario measures bias, root mean squared error and confidence-interval
coverage together with power. The zero-effect scenario treats the same
correctly specified data generating process with a null effect, so its
rejection rate is the empirical test size and should sit near the nominal
five percent. The differential-trend scenario breaks parallel trends while
the true level effect stays zero, and the parallel-trend Wald diagnostic is
run on every replicate to measure its detection rate. The wrong-policy-date
and the wrong-treated-group scenarios keep the null effect but alter the
timing or the group labels, and they test whether either error manufactures
a spurious effect.

The exercise is not circular for three reasons. First, the data generator
:func:`arctic_agent.did.data.make_synthetic_panel` and the estimator
:func:`arctic_agent.did.estimator.estimate_twfe` are separate code paths.
Second, the estimator is the same statsmodels two-way fixed-effects routine
that runs on the real panel, rather than a simplified validator written for
this test. Third, every replicate draws a fresh noise realization and the
reported quantities describe behavior across repeated samples rather than
the recovery of one fixed number.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from .did.data import PanelData, make_synthetic_panel
from .did.diagnostics import test_parallel_trends
from .did.estimator import estimate_twfe

DEFAULT_REPLICATES = 200
DEFAULT_SEED = 20261202

# Fixed dimensions of the synthetic design; only the mechanism changes.
N_TREATED = 40
N_CONTROL = 40
N_PRE = 12
N_POST = 12
NOISE_SCALE = 1.0
DIFFERENTIAL_TREND = 0.3
WRONG_DATE_OFFSET = 4
_LABEL_SALT = 7_777_777


class MCScenarioResult(BaseModel):
    """Frequentist summary of one Monte Carlo scenario."""

    scenario: str
    description: str
    n_replicates: int
    true_att: float
    mean_estimate: float
    bias: float
    rmse: float
    sd_estimate: float
    mean_se: float
    se_calibration_ratio: float | None
    coverage_95: float
    rejection_rate: float
    diagnostic_detection_rate: float | None = None


class MonteCarloReport(BaseModel):
    """Complete Monte Carlo study across every validation scenario."""

    seed: int
    n_replicates: int
    scenarios: tuple[MCScenarioResult, ...]


# ---------------------------------------------------------------------------
# Panel factories: one fresh, scenario-specific panel per replicate
# ---------------------------------------------------------------------------
def _base_kwargs(replicate_seed: int) -> dict:
    return dict(
        n_treated=N_TREATED,
        n_control=N_CONTROL,
        n_pre=N_PRE,
        n_post=N_POST,
        noise_scale=NOISE_SCALE,
        seed=replicate_seed,
    )


def _correct_panel(replicate_seed: int) -> PanelData:
    return make_synthetic_panel(
        **_base_kwargs(replicate_seed),
        true_att=2.0,
        differential_trend=0.0,
    )


def _zero_panel(replicate_seed: int) -> PanelData:
    return make_synthetic_panel(
        **_base_kwargs(replicate_seed),
        true_att=0.0,
        differential_trend=0.0,
    )


def _trend_panel(replicate_seed: int) -> PanelData:
    return make_synthetic_panel(
        **_base_kwargs(replicate_seed),
        true_att=0.0,
        differential_trend=DIFFERENTIAL_TREND,
    )


def _wrong_date_panel(replicate_seed: int) -> PanelData:
    base = make_synthetic_panel(
        **_base_kwargs(replicate_seed),
        true_att=0.0,
        differential_trend=0.0,
    )
    wrong_event_time = base.event_time - WRONG_DATE_OFFSET
    frame = base.frame.copy()
    frame["post"] = (frame["time"] >= wrong_event_time).astype(int)
    return PanelData(frame, wrong_event_time)


def _wrong_group_panel(replicate_seed: int) -> PanelData:
    base = make_synthetic_panel(
        **_base_kwargs(replicate_seed),
        true_att=0.0,
        differential_trend=0.0,
    )
    rng = np.random.default_rng(replicate_seed + _LABEL_SALT)
    units = sorted(base.frame["unit_id"].unique())
    n_treated = len(base.treated_units)
    chosen = rng.choice(units, size=n_treated, replace=False)
    frame = base.frame.copy()
    frame["treated"] = frame["unit_id"].isin(chosen).astype(int)
    return PanelData(frame, base.event_time)


SCENARIOS = (
    (
        "correct_nonzero_effect",
        "Correctly specified two-way design with a true effect of 2.0, which "
        "tests bias, root mean squared error, interval coverage and power.",
        _correct_panel,
        2.0,
        False,
    ),
    (
        "zero_effect_test_size",
        "Correctly specified design with a null effect, whose rejection rate "
        "is the empirical five-percent test size.",
        _zero_panel,
        0.0,
        False,
    ),
    (
        "differential_trend_misspecification",
        "Null level effect with a treated-specific trend that breaks parallel "
        "trends, together with the Wald detection rate.",
        _trend_panel,
        0.0,
        True,
    ),
    (
        "wrong_policy_date",
        "Null effect with the event moved four periods earlier, which tests "
        "whether a false date creates a spurious effect.",
        _wrong_date_panel,
        0.0,
        False,
    ),
    (
        "wrong_treated_group",
        "Null effect with the treated labels permuted across units, which "
        "tests whether false group assignments create a spurious effect.",
        _wrong_group_panel,
        0.0,
        False,
    ),
)


def _run_scenario(
    name: str,
    description: str,
    factory,
    true_att: float,
    n_replicates: int,
    base_seed: int,
    with_diagnostic: bool,
) -> MCScenarioResult:
    """Estimate the production TWFE routine over independent replicates."""
    estimates = np.empty(n_replicates)
    std_errors = np.empty(n_replicates)
    covered = np.empty(n_replicates, dtype=bool)
    rejected = np.empty(n_replicates, dtype=bool)
    detected = np.empty(n_replicates, dtype=bool) if with_diagnostic else None

    for k in range(n_replicates):
        panel = factory(base_seed + k)
        result = estimate_twfe(panel)
        estimates[k] = result.att
        std_errors[k] = result.std_error
        covered[k] = result.ci_low <= true_att <= result.ci_high
        rejected[k] = result.p_value < 0.05
        if with_diagnostic:
            detected[k] = not test_parallel_trends(panel).passed

    sd_estimate = float(estimates.std(ddof=1))
    mean_se = float(std_errors.mean())
    errors = estimates - true_att
    return MCScenarioResult(
        scenario=name,
        description=description,
        n_replicates=n_replicates,
        true_att=round(true_att, 4),
        mean_estimate=round(float(estimates.mean()), 4),
        bias=round(float(errors.mean()), 4),
        rmse=round(float(np.sqrt(np.mean(errors ** 2))), 4),
        sd_estimate=round(sd_estimate, 4),
        mean_se=round(mean_se, 4),
        se_calibration_ratio=(
            round(mean_se / sd_estimate, 4) if sd_estimate > 0 else None
        ),
        coverage_95=round(float(covered.mean()), 4),
        rejection_rate=round(float(rejected.mean()), 4),
        diagnostic_detection_rate=(
            round(float(detected.mean()), 4) if with_diagnostic else None
        ),
    )


def run_monte_carlo(
    n_replicates: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
) -> MonteCarloReport:
    """Run every Monte Carlo scenario with independent noise realizations."""
    scenarios = tuple(
        _run_scenario(
            name,
            description,
            factory,
            true_att,
            n_replicates,
            seed,
            with_diagnostic,
        )
        for (name, description, factory, true_att, with_diagnostic) in SCENARIOS
    )
    return MonteCarloReport(
        seed=seed,
        n_replicates=n_replicates,
        scenarios=scenarios,
    )
