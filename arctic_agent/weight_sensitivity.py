"""Sensitivity of multi-agent decisions to the declared preference weights.

The five archetypes use preference weights that are declared rather than
estimated, so the module tests whether the decisions and population shares
depend on those particular values. It evaluates the shared context once with
the deterministic tools, and it then scans the black-carbon weight and the
scrubber penalty over explicit grids. A two-dimensional grid produces a
decision-region map, while a profile-scaling exercise measures how far the
population shares move when every declared weight is perturbed together.

Every grid point is scored with the same deterministic utility, so the scan
contains no language model and no new randomness.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .multiagent import (
    DEFAULT_SCRUBBER_DAY_COST,
    AgentProfile,
    Archetype,
    FuelPriceSet,
    OptionEvaluation,
    decide,
    default_profiles,
    evaluate_options,
)
from .emissions import BlackCarbonFactors
from .schemas import VesselParams, VoyageParams

DEFAULT_BC_GRID = [0.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 400.0]
DEFAULT_PENALTY_GRID = [
    0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 4000.0,
]
SCALING_FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5]


class GridPoint(BaseModel):
    """The deterministic choice at one weight combination."""

    bc_weight: float
    scrubber_penalty: float
    exclude_scrubber: bool
    chosen_fuel: str
    chosen_utility: float


class OneDimensionalScan(BaseModel):
    """Choices along one weight axis with the other weight held fixed."""

    axis: str
    fixed_bc_weight: float | None
    fixed_scrubber_penalty: float | None
    points: list[GridPoint]
    fuels_observed: list[str]


class JointGrid(BaseModel):
    """The full two-dimensional decision region."""

    bc_weights: list[float]
    scrubber_penalties: list[float]
    points: list[GridPoint]


class ShareScalingPoint(BaseModel):
    """Population shares under one global scaling of the declared weights."""

    scaling_factor: float
    fuel_shares: dict[str, float]


class ShareSensitivity(BaseModel):
    """How population shares respond to a global weight perturbation."""

    points: list[ShareScalingPoint]
    share_ranges: dict[str, list[float]]


class WeightSensitivityResult(BaseModel):
    """The complete weight-sensitivity study."""

    bc_scan: OneDimensionalScan
    penalty_scan: OneDimensionalScan
    joint_grid: JointGrid
    share_sensitivity: ShareSensitivity


def baseline_evaluations(
    vessel: VesselParams,
    voyage: VoyageParams,
    prices: FuelPriceSet,
    factors: BlackCarbonFactors | None = None,
    scrubber_day_cost: float = DEFAULT_SCRUBBER_DAY_COST,
) -> list[OptionEvaluation]:
    """Evaluate the shared options once for the whole grid scan."""
    chosen_factors = factors or BlackCarbonFactors()
    return evaluate_options(
        vessel,
        voyage,
        prices,
        chosen_factors,
        scrubber_day_cost=scrubber_day_cost,
        hfo_compliant=True,
    )


def _grid_profile(
    bc_weight: float,
    scrubber_penalty: float,
    exclude_scrubber: bool,
) -> AgentProfile:
    return AgentProfile(
        agent_id="grid",
        name="grid probe",
        archetype=Archetype.TCE_MAXIMIZER,
        bc_weight=bc_weight,
        scrubber_penalty=scrubber_penalty,
        exclude_scrubber=exclude_scrubber,
        rationale="Deterministic grid probe; the archetype field is a placeholder.",
    )


def _choice(
    evaluations: list[OptionEvaluation],
    bc_weight: float,
    scrubber_penalty: float,
    exclude_scrubber: bool = False,
) -> GridPoint:
    profile = _grid_profile(bc_weight, scrubber_penalty, exclude_scrubber)
    decision = decide(profile, evaluations)
    return GridPoint(
        bc_weight=bc_weight,
        scrubber_penalty=scrubber_penalty,
        exclude_scrubber=exclude_scrubber,
        chosen_fuel=decision.chosen_fuel.value,
        chosen_utility=round(decision.chosen_utility, 3),
    )


def scan_bc_weight(
    evaluations: list[OptionEvaluation],
    bc_weights: list[float],
    fixed_penalty: float = 0.0,
) -> OneDimensionalScan:
    """Vary the black-carbon weight while the scrubber penalty is fixed."""
    points = [
        _choice(evaluations, bc_weight, fixed_penalty)
        for bc_weight in bc_weights
    ]
    return OneDimensionalScan(
        axis="bc_weight",
        fixed_bc_weight=None,
        fixed_scrubber_penalty=fixed_penalty,
        points=points,
        fuels_observed=sorted({p.chosen_fuel for p in points}),
    )


def scan_scrubber_penalty(
    evaluations: list[OptionEvaluation],
    penalties: list[float],
    fixed_bc_weight: float = 0.0,
) -> OneDimensionalScan:
    """Vary the scrubber penalty while the black-carbon weight is fixed."""
    points = [
        _choice(evaluations, fixed_bc_weight, penalty)
        for penalty in penalties
    ]
    return OneDimensionalScan(
        axis="scrubber_penalty",
        fixed_bc_weight=fixed_bc_weight,
        fixed_scrubber_penalty=None,
        points=points,
        fuels_observed=sorted({p.chosen_fuel for p in points}),
    )


def build_joint_grid(
    evaluations: list[OptionEvaluation],
    bc_weights: list[float],
    penalties: list[float],
) -> JointGrid:
    """Evaluate every combination of the two preference weights."""
    points = [
        _choice(evaluations, bc_weight, penalty)
        for penalty in penalties
        for bc_weight in bc_weights
    ]
    return JointGrid(
        bc_weights=list(bc_weights),
        scrubber_penalties=list(penalties),
        points=points,
    )


def _scale_profile(profile: AgentProfile, factor: float) -> AgentProfile:
    return profile.model_copy(
        update={
            "bc_weight": profile.bc_weight * factor,
            "scrubber_penalty": profile.scrubber_penalty * factor,
        }
    )


def run_share_sensitivity(
    evaluations: list[OptionEvaluation],
    factors_list: list[float] | None = None,
) -> ShareSensitivity:
    """Scale every declared weight and recompute the population shares."""
    chosen_factors = factors_list or SCALING_FACTORS
    profiles = default_profiles()
    points: list[ShareScalingPoint] = []
    for factor in chosen_factors:
        scaled = [_scale_profile(profile, factor) for profile in profiles]
        decisions = [decide(profile, evaluations) for profile in scaled]
        counts: dict[str, int] = {}
        for decision in decisions:
            key = decision.chosen_fuel.value
            counts[key] = counts.get(key, 0) + 1
        shares = {
            fuel: round(count / len(decisions), 4)
            for fuel, count in counts.items()
        }
        points.append(
            ShareScalingPoint(scaling_factor=factor, fuel_shares=shares)
        )

    all_fuels = sorted(
        {fuel for point in points for fuel in point.fuel_shares}
    )
    ranges = {}
    for fuel in all_fuels:
        values = [point.fuel_shares.get(fuel, 0.0) for point in points]
        ranges[fuel] = [round(min(values), 4), round(max(values), 4)]
    return ShareSensitivity(points=points, share_ranges=ranges)


def run_weight_sensitivity(
    vessel: VesselParams,
    voyage: VoyageParams,
    prices: FuelPriceSet,
    bc_weights: list[float] | None = None,
    penalties: list[float] | None = None,
) -> WeightSensitivityResult:
    """Run the one-dimensional scans, the joint grid and the share study."""
    chosen_bc = bc_weights or DEFAULT_BC_GRID
    chosen_penalties = penalties or DEFAULT_PENALTY_GRID
    evaluations = baseline_evaluations(vessel, voyage, prices)
    return WeightSensitivityResult(
        bc_scan=scan_bc_weight(evaluations, chosen_bc),
        penalty_scan=scan_scrubber_penalty(evaluations, chosen_penalties),
        joint_grid=build_joint_grid(
            evaluations, chosen_bc, chosen_penalties
        ),
        share_sensitivity=run_share_sensitivity(evaluations),
    )
