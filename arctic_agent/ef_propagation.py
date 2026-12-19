"""Joint propagation of the emission-factor uncertainty into the gate decisions.

The one-at-a-time factor audit varies a single factor while every other factor
stays at its default value. That design cannot perturb several factors at once,
so it does not measure the joint uncertainty that arises when the residual
factor, the distillate factor and the scrubber removal fraction move together.
The wording that the factor uncertainty is propagated therefore needs a real
joint experiment behind it.

This module runs a Monte Carlo propagation. On every draw it samples each of
the three factors independently from a uniform distribution over the same
literature bounds that define the one-at-a-time grids, and it then recomputes
the three black-carbon scenarios and the two reduction percentages. The module
also evaluates three gate-style binary decisions on each draw, and it reports
the frequency with which every decision holds across the joint draws.

The result is honest rather than uniformly reassuring. The scrubber path
reduces black carbon on every draw, yet the claims that VLSFO reduces black
carbon and that the scrubbed path emits less than VLSFO do not hold on every
draw, because a corner with a low residual factor and a high distillate factor
can reverse them. Those corners are invisible to a one-at-a-time scan.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from .emissions import BlackCarbonFactors
from .factor_sensitivity import (
    DISTILLATE_FACTOR_GRID,
    RESIDUAL_FACTOR_GRID,
    SCRUBBER_REMOVAL_GRID,
    _scenario_black_carbon,
)
from .schemas import VesselParams, VoyageParams

N_DRAWS = 2000
SEED = 20261202

# Joint sampling bounds, taken from the one-at-a-time grids so both analyses
# share one source of literature range.
FACTOR_BOUNDS = {
    "scrubber_removal": (
        float(SCRUBBER_REMOVAL_GRID.min()),
        float(SCRUBBER_REMOVAL_GRID.max()),
    ),
    "ef_main_residual": (
        float(RESIDUAL_FACTOR_GRID.min()),
        float(RESIDUAL_FACTOR_GRID.max()),
    ),
    "ef_main_distillate": (
        float(DISTILLATE_FACTOR_GRID.min()),
        float(DISTILLATE_FACTOR_GRID.max()),
    ),
}

BC_QUANTITIES = ("baseline_hfo", "scrubbed_hfo", "vlsfo")
REDUCTION_QUANTITIES = ("scrubbed_reduction_percent", "vlsfo_reduction_percent")


class QuantileSummary(BaseModel):
    """Mean and selected percentiles of one propagated quantity."""

    quantity: str
    mean: float
    p5: float
    p50: float
    p95: float


class DecisionFrequency(BaseModel):
    """The share of joint draws on which one gate-style decision holds."""

    decision: str
    description: str
    frequency: float


class EFPropagationResult(BaseModel):
    """Full joint emission-factor propagation for the reference voyage."""

    seed: int
    n_draws: int
    speed: float
    bc_quantiles: list[QuantileSummary]
    reduction_quantiles: list[QuantileSummary]
    decision_frequencies: list[DecisionFrequency]


def _quantile_summary(quantity: str, values: np.ndarray) -> QuantileSummary:
    return QuantileSummary(
        quantity=quantity,
        mean=round(float(values.mean()), 4),
        p5=round(float(np.percentile(values, 5)), 4),
        p50=round(float(np.percentile(values, 50)), 4),
        p95=round(float(np.percentile(values, 95)), 4),
    )


def run_ef_propagation(
    vessel: VesselParams,
    voyage: VoyageParams,
    speed: float,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> EFPropagationResult:
    """Sample the factors jointly and propagate the uncertainty into the gates."""
    rng = np.random.default_rng(seed)
    scrub_low, scrub_high = FACTOR_BOUNDS["scrubber_removal"]
    resid_low, resid_high = FACTOR_BOUNDS["ef_main_residual"]
    dist_low, dist_high = FACTOR_BOUNDS["ef_main_distillate"]

    scrub = rng.uniform(scrub_low, scrub_high, n_draws)
    resid = rng.uniform(resid_low, resid_high, n_draws)
    dist = rng.uniform(dist_low, dist_high, n_draws)

    bc = {name: np.empty(n_draws) for name in BC_QUANTITIES}
    for i in range(n_draws):
        factors = BlackCarbonFactors(
            scrubber_removal=float(scrub[i]),
            ef_main_residual=float(resid[i]),
            ef_main_distillate=float(dist[i]),
        )
        values = _scenario_black_carbon(vessel, voyage, speed, factors)
        for name in BC_QUANTITIES:
            bc[name][i] = values[name]

    baseline = bc["baseline_hfo"]
    reductions = {
        "scrubbed_reduction_percent": 100.0
        * (baseline - bc["scrubbed_hfo"]) / baseline,
        "vlsfo_reduction_percent": 100.0
        * (baseline - bc["vlsfo"]) / baseline,
    }

    decisions = [
        DecisionFrequency(
            decision="scrubber_reduces_bc",
            description=(
                "The scrubbed HFO path emits less black carbon than the "
                "unscrubbed baseline."
            ),
            frequency=round(float((reductions["scrubbed_reduction_percent"] > 0).mean()), 4),
        ),
        DecisionFrequency(
            decision="vlsfo_reduces_bc",
            description=(
                "The VLSFO path emits less black carbon than the unscrubbed "
                "baseline."
            ),
            frequency=round(float((reductions["vlsfo_reduction_percent"] > 0).mean()), 4),
        ),
        DecisionFrequency(
            decision="scrubbed_below_vlsfo",
            description=(
                "The scrubbed HFO path emits less black carbon than the VLSFO "
                "path."
            ),
            frequency=round(float((bc["scrubbed_hfo"] < bc["vlsfo"]).mean()), 4),
        ),
    ]

    return EFPropagationResult(
        seed=seed,
        n_draws=n_draws,
        speed=speed,
        bc_quantiles=[
            _quantile_summary(name, bc[name]) for name in BC_QUANTITIES
        ],
        reduction_quantiles=[
            _quantile_summary(name, reductions[name])
            for name in REDUCTION_QUANTITIES
        ],
        decision_frequencies=decisions,
    )
