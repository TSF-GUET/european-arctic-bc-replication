"""Sensitivity of black-carbon results to the literature emission factors.

The black-carbon audit uses three declared factors, namely the residual and
distillate main-engine factors and the scrubber removal fraction, and each
carries literature uncertainty. This module varies one factor at a time over a
range anchored to the cited sources while the reference vessel, voyage and
sailing speed stay fixed, and it then reports the black-carbon envelope for each
scenario and the range of the implied reduction percentages.

The three scenarios are the unscrubbed heavy-fuel baseline, the scrubbed
heavy-fuel path of the first event and the distillate path of the second event.
No language model and no randomness enter this module, so every value is a
deterministic function of the declared factors.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from .emissions import BlackCarbonFactors, black_carbon_breakdown
from .schemas import FuelType, VesselParams, VoyageParams

# Literature-anchored ranges. Comer et al. report 0.30-0.56 g/kg, while plume
# measurements place treated and untreated factors near 0.15 and 0.83 g/kg.
SCRUBBER_REMOVAL_GRID = np.round(np.linspace(0.60, 0.95, 8), 3)
RESIDUAL_FACTOR_GRID = np.round(np.linspace(0.40, 0.80, 9), 3)
DISTILLATE_FACTOR_GRID = np.round(np.linspace(0.20, 0.50, 7), 3)

PARAMETERS = ("scrubber_removal", "ef_main_residual", "ef_main_distillate")
GRIDS = {
    "scrubber_removal": SCRUBBER_REMOVAL_GRID,
    "ef_main_residual": RESIDUAL_FACTOR_GRID,
    "ef_main_distillate": DISTILLATE_FACTOR_GRID,
}
SCENARIOS = ("baseline_hfo", "scrubbed_hfo", "vlsfo")


class OneAxisRow(BaseModel):
    """Black carbon of the three scenarios at one factor value."""

    parameter: str
    value: float
    baseline_hfo: float
    scrubbed_hfo: float
    vlsfo: float


class ScenarioEnvelope(BaseModel):
    """The default value and the one-at-a-time range for one scenario."""

    scenario: str
    default_bc: float
    bc_low: float
    bc_high: float


class ReductionRange(BaseModel):
    """The default and the range of one reduction percentage."""

    comparison: str
    default_percent: float
    percent_low: float
    percent_high: float


class FactorSensitivityResult(BaseModel):
    """The full emission-factor sensitivity analysis."""

    speed: float
    one_axis_rows: list[OneAxisRow]
    scenario_envelopes: list[ScenarioEnvelope]
    reduction_ranges: list[ReductionRange]


def _make_factors(**overrides) -> BlackCarbonFactors:
    factors = BlackCarbonFactors()
    return factors.model_copy(update=overrides)


def _scenario_black_carbon(
    vessel: VesselParams,
    voyage: VoyageParams,
    speed: float,
    factors: BlackCarbonFactors,
) -> dict[str, float]:
    baseline = black_carbon_breakdown(
        vessel, voyage, FuelType.HSFO, speed, factors,
        scrubber_fitted=False,
    ).total_bc_kg
    scrubbed = black_carbon_breakdown(
        vessel, voyage, FuelType.HSFO, speed, factors,
        scrubber_fitted=True,
    ).total_bc_kg
    vlsfo = black_carbon_breakdown(
        vessel, voyage, FuelType.VLSFO, speed, factors,
        scrubber_fitted=False,
    ).total_bc_kg
    return {
        "baseline_hfo": float(baseline),
        "scrubbed_hfo": float(scrubbed),
        "vlsfo": float(vlsfo),
    }


def _reduction_percent(values: dict[str, float], candidate: str) -> float:
    baseline = values["baseline_hfo"]
    return 100.0 * (baseline - values[candidate]) / baseline


def run_factor_sensitivity(
    vessel: VesselParams,
    voyage: VoyageParams,
    speed: float,
) -> FactorSensitivityResult:
    """Vary each factor one at a time and collect the envelopes."""
    default_factors = BlackCarbonFactors()
    default_values = _scenario_black_carbon(
        vessel, voyage, speed, default_factors
    )
    default_reductions = {
        "scrubbed_hfo": _reduction_percent(
            default_values, "scrubbed_hfo"
        ),
        "vlsfo": _reduction_percent(default_values, "vlsfo"),
    }

    rows: list[OneAxisRow] = []
    # Track the running extrema and reduction extrema.
    minima = dict(default_values)
    maxima = dict(default_values)
    reduction_extrema = {
        candidate: [percent, percent]
        for candidate, percent in default_reductions.items()
    }

    for parameter in PARAMETERS:
        for value in GRIDS[parameter]:
            factors = _make_factors(**{parameter: float(value)})
            values = _scenario_black_carbon(
                vessel, voyage, speed, factors
            )
            rows.append(
                OneAxisRow(
                    parameter=parameter,
                    value=float(value),
                    **{name: round(bc, 4)
                       for name, bc in values.items()},
                )
            )
            for scenario in SCENARIOS:
                minima[scenario] = min(minima[scenario], values[scenario])
                maxima[scenario] = max(maxima[scenario], values[scenario])
            for candidate in ("scrubbed_hfo", "vlsfo"):
                percent = _reduction_percent(values, candidate)
                reduction_extrema[candidate][0] = min(
                    reduction_extrema[candidate][0], percent
                )
                reduction_extrema[candidate][1] = max(
                    reduction_extrema[candidate][1], percent
                )

    envelopes = [
        ScenarioEnvelope(
            scenario=scenario,
            default_bc=round(default_values[scenario], 4),
            bc_low=round(minima[scenario], 4),
            bc_high=round(maxima[scenario], 4),
        )
        for scenario in SCENARIOS
    ]
    reduction_ranges = [
        ReductionRange(
            comparison="scrubbed HFO vs baseline",
            default_percent=round(default_reductions["scrubbed_hfo"], 4),
            percent_low=round(reduction_extrema["scrubbed_hfo"][0], 4),
            percent_high=round(reduction_extrema["scrubbed_hfo"][1], 4),
        ),
        ReductionRange(
            comparison="VLSFO vs baseline",
            default_percent=round(default_reductions["vlsfo"], 4),
            percent_low=round(reduction_extrema["vlsfo"][0], 4),
            percent_high=round(reduction_extrema["vlsfo"][1], 4),
        ),
    ]
    return FactorSensitivityResult(
        speed=speed,
        one_axis_rows=rows,
        scenario_envelopes=envelopes,
        reduction_ranges=reduction_ranges,
    )
