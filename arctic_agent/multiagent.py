"""Heterogeneous multi-agent decision simulation and cross-seed stability.

The module is independent of the chat model and of the observed estimates, and it
follows the same discipline as the deterministic solver: every numerical value is
computed by the solver or the black-carbon accounting rather than by a language
model. The heterogeneity that this module adds lives at the decision-maker level
rather than at the vessel level. A set of operators with different objective
functions face the same vessel, voyage and market, yet they reach different
fuel, technology and speed decisions because their preferences differ.

Each agent scores every compliant option with a shared utility form
    U = TCE - w_bc * black_carbon - w_scrubber * 1[scrubber],
where the two weights encode the agent's black-carbon aversion and its combined
risk, capital and wash-water aversion to an exhaust-gas system. The cross-seed
study perturbs the vessel, voyage and prices with fixed random streams and then
reports how robust each agent's choice is across those draws.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
from pydantic import BaseModel, Field

from .emissions import BlackCarbonFactors, black_carbon_breakdown
from .schemas import (
    FuelType,
    MarketParams,
    VesselParams,
    VoyageParams,
)
from .solver import optimize_speed

# Default reference prices (USD/tonne) and scrubber charge (USD/day).
DEFAULT_PRICES = {"hsfo": 450.0, "vlsfo": 600.0, "mgo": 700.0}
DEFAULT_SCRUBBER_DAY_COST = 2500.0


class Archetype(str, Enum):
    """The five operator archetypes used in the multi-agent study."""

    TCE_MAXIMIZER = "tce_maximizer"
    RISK_AVERSE = "risk_averse"
    CAPITAL_CONSTRAINED = "capital_constrained"
    ENVIRONMENTAL = "environmental"
    BC_FOCUSED = "bc_focused"


class FuelPriceSet(BaseModel):
    """Delivered bunker prices for the three represented fuels."""

    hsfo: float = Field(..., gt=0)
    vlsfo: float = Field(..., gt=0)
    mgo: float = Field(..., gt=0)


class OptionEvaluation(BaseModel):
    """Deterministic evaluation of one compliance option in one context."""

    fuel: FuelType
    price: float
    requires_scrubber: bool
    speed: float
    tce_per_day: float
    total_bc_kg: float
    fuel_cost: float
    scrubber_cost: float
    all_in_cost: float


class AgentProfile(BaseModel):
    """Preferences and identifying information for one operator."""

    agent_id: str
    name: str
    archetype: Archetype
    bc_weight: float = Field(..., ge=0, description="Monetary BC aversion, USD/kg")
    scrubber_penalty: float = Field(
        ..., ge=0, description="Per-day soft scrubber penalty, USD/day"
    )
    exclude_scrubber: bool = Field(
        False,
        description="Hard constraint that removes the scrubber option from the choice set",
    )
    rationale: str


class AgentDecision(BaseModel):
    """The choice of one agent together with the full option evidence."""

    agent_id: str
    archetype: Archetype
    chosen_fuel: FuelType
    chosen_speed: float
    tce_per_day: float
    total_bc_kg: float
    chosen_utility: float
    evaluations: list[OptionEvaluation]


class PopulationSummary(BaseModel):
    """Aggregate choices across the agent population in one context."""

    n_agents: int
    fuel_shares: dict[str, float]
    mean_tce_per_day: float
    mean_bc_kg: float


class MultiAgentResult(BaseModel):
    """All agent decisions and the population summary for one context."""

    seed: int
    decisions: list[AgentDecision]
    summary: PopulationSummary


class AgentStability(BaseModel):
    """Cross-seed choice stability for one agent."""

    agent_id: str
    archetype: Archetype
    dominant_choice: FuelType
    choice_counts: dict[str, int]
    choice_shares: dict[str, float]
    robustness: float = Field(
        ..., description="Share of seeds choosing the dominant option"
    )


class CrossSeedSummary(BaseModel):
    """Mean and standard deviation of key outcomes across seeds."""

    speed_mean: float
    speed_std: float
    tce_mean: float
    tce_std: float
    bc_mean: float
    bc_std: float


class SeedStudyResult(BaseModel):
    """The full cross-seed study, including per-agent stability."""

    seeds: list[int]
    per_seed: list[MultiAgentResult]
    stability: list[AgentStability]
    cross_seed: dict[str, CrossSeedSummary]
    population_fuel_share_mean: dict[str, float]
    population_fuel_share_std: dict[str, float]


# Preference weights. The soft scrubber penalty is calibrated against the
# baseline TCE gap between HSFO plus scrubber and VLSFO, and the BC weight
# against the TCE gap between VLSFO and MGO relative to their black-carbon
# difference. The hard exclusion models constraints that remove the scrubber
# from the choice set altogether rather than penalising it.
PROFILE_SPECS = [
    (
        "agent_tce",
        "TCE-maximizing operator",
        Archetype.TCE_MAXIMIZER,
        0.0,
        0.0,
        False,
        "Pursues the highest time-charter equivalent without an explicit "
        "black-carbon or scrubber penalty.",
    ),
    (
        "agent_risk",
        "Risk-averse operator",
        Archetype.RISK_AVERSE,
        0.0,
        1500.0,
        False,
        "Avoids the technical, regulatory and wash-water uncertainty of an "
        "exhaust-gas system through a soft penalty, and therefore stays on a "
        "compliant distillate.",
    ),
    (
        "agent_capital",
        "Capital-constrained operator",
        Archetype.CAPITAL_CONSTRAINED,
        0.0,
        0.0,
        True,
        "Cannot fund the upfront scrubber investment, so the option is removed "
        "from the choice set by a hard constraint.",
    ),
    (
        "agent_env",
        "Clean-fuel environmental advocate",
        Archetype.ENVIRONMENTAL,
        150.0,
        0.0,
        True,
        "Rejects the scrubber on environmental and wash-water grounds, and then "
        "selects the distillate with the lowest black-carbon mass.",
    ),
    (
        "agent_bc",
        "Black-carbon-focused climate optimizer",
        Archetype.BC_FOCUSED,
        150.0,
        0.0,
        False,
        "Does not reject the scrubber and instead adopts whichever option "
        "minimizes black carbon, including a treated residual-fuel path.",
    ),
]


def default_profiles() -> list[AgentProfile]:
    """Return the five default operator profiles."""
    return [
        AgentProfile(
            agent_id=agent_id,
            name=name,
            archetype=archetype,
            bc_weight=bc_weight,
            scrubber_penalty=scrubber_penalty,
            exclude_scrubber=exclude_scrubber,
            rationale=rationale,
        )
        for (
            agent_id,
            name,
            archetype,
            bc_weight,
            scrubber_penalty,
            exclude_scrubber,
            rationale,
        ) in PROFILE_SPECS
    ]


def _option_specs(
    prices: FuelPriceSet,
    hfo_compliant: bool,
    hfo_requires_scrubber: bool,
) -> list[tuple[FuelType, float, bool]]:
    specs = [
        (FuelType.VLSFO, prices.vlsfo, False),
        (FuelType.MGO, prices.mgo, False),
    ]
    if hfo_compliant:
        specs.append(
            (FuelType.HSFO, prices.hsfo, hfo_requires_scrubber)
        )
    return specs


def evaluate_options(
    vessel: VesselParams,
    voyage: VoyageParams,
    prices: FuelPriceSet,
    factors: BlackCarbonFactors,
    scrubber_day_cost: float = DEFAULT_SCRUBBER_DAY_COST,
    hfo_compliant: bool = True,
    hfo_requires_scrubber: bool = True,
) -> list[OptionEvaluation]:
    """Evaluate every compliant option with the deterministic tools."""
    evaluations: list[OptionEvaluation] = []
    for fuel, price, requires_scrubber in _option_specs(
        prices, hfo_compliant, hfo_requires_scrubber
    ):
        opt = optimize_speed(vessel, voyage, MarketParams(fuel_price=price))
        breakdown = opt.breakdown
        scrubber_cost = scrubber_day_cost * breakdown.total_days if requires_scrubber else 0.0
        tce = opt.optimal_tce_per_day - (
            scrubber_day_cost if requires_scrubber else 0.0
        )
        bc = black_carbon_breakdown(
            vessel,
            voyage,
            fuel,
            opt.optimal_speed,
            factors,
            scrubber_fitted=requires_scrubber,
        )
        evaluations.append(
            OptionEvaluation(
                fuel=fuel,
                price=price,
                requires_scrubber=requires_scrubber,
                speed=opt.optimal_speed,
                tce_per_day=tce,
                total_bc_kg=bc.total_bc_kg,
                fuel_cost=breakdown.fuel_cost,
                scrubber_cost=scrubber_cost,
                all_in_cost=breakdown.fuel_cost + scrubber_cost,
            )
        )
    return evaluations


def _utility(profile: AgentProfile, option: OptionEvaluation) -> float:
    """Score one option under the agent's preferences."""
    scrubber_term = profile.scrubber_penalty if option.requires_scrubber else 0.0
    return (
        option.tce_per_day
        - profile.bc_weight * option.total_bc_kg
        - scrubber_term
    )


def decide(
    profile: AgentProfile,
    evaluations: list[OptionEvaluation],
) -> AgentDecision:
    """Choose the utility-maximizing option for one agent."""
    if not evaluations:
        raise ValueError("At least one option evaluation is required")
    feasible = [
        option
        for option in evaluations
        if not (profile.exclude_scrubber and option.requires_scrubber)
    ]
    if not feasible:
        raise ValueError(
            f"Agent {profile.agent_id} has no feasible option after applying "
            "its hard constraints."
        )
    scored = [(option, _utility(profile, option)) for option in feasible]
    chosen, utility = max(scored, key=lambda pair: pair[1])
    return AgentDecision(
        agent_id=profile.agent_id,
        archetype=profile.archetype,
        chosen_fuel=chosen.fuel,
        chosen_speed=chosen.speed,
        tce_per_day=chosen.tce_per_day,
        total_bc_kg=chosen.total_bc_kg,
        chosen_utility=utility,
        evaluations=evaluations,
    )


def _population_summary(decisions: list[AgentDecision]) -> PopulationSummary:
    counts: dict[str, int] = {}
    for decision in decisions:
        key = decision.chosen_fuel.value
        counts[key] = counts.get(key, 0) + 1
    shares = {key: count / len(decisions) for key, count in counts.items()}
    return PopulationSummary(
        n_agents=len(decisions),
        fuel_shares=shares,
        mean_tce_per_day=float(np.mean([d.tce_per_day for d in decisions])),
        mean_bc_kg=float(np.mean([d.total_bc_kg for d in decisions])),
    )


def run_multiagent(
    profiles: list[AgentProfile],
    vessel: VesselParams,
    voyage: VoyageParams,
    prices: FuelPriceSet | None = None,
    factors: BlackCarbonFactors | None = None,
    scrubber_day_cost: float = DEFAULT_SCRUBBER_DAY_COST,
    hfo_compliant: bool = True,
    seed: int = 0,
) -> MultiAgentResult:
    """Evaluate the shared context once and decide for every agent."""
    chosen_prices = prices or FuelPriceSet(**DEFAULT_PRICES)
    chosen_factors = factors or BlackCarbonFactors()
    evaluations = evaluate_options(
        vessel,
        voyage,
        chosen_prices,
        chosen_factors,
        scrubber_day_cost=scrubber_day_cost,
        hfo_compliant=hfo_compliant,
    )
    decisions = [decide(profile, evaluations) for profile in profiles]
    return MultiAgentResult(
        seed=seed,
        decisions=decisions,
        summary=_population_summary(decisions),
    )


def _perturb_context(
    vessel: VesselParams,
    voyage: VoyageParams,
    prices: FuelPriceSet,
    rng: np.random.Generator,
) -> tuple[VesselParams, VoyageParams, FuelPriceSet]:
    """Apply bounded multiplicative perturbations to the shared context."""
    v_factor = float(rng.normal(1.0, 0.03))
    f_factor = float(rng.normal(1.0, 0.03))
    new_v_design = vessel.v_design * v_factor
    speed_margin = vessel.v_max - vessel.v_design
    perturbed_vessel = vessel.model_copy(
        update={
            "v_design": new_v_design,
            "f_design": vessel.f_design * f_factor,
            "v_max": new_v_design + speed_margin,
            "name": vessel.name,
        }
    )

    distance_factor = float(rng.normal(1.0, 0.04))
    freight_factor = float(rng.normal(1.0, 0.04))
    perturbed_voyage = voyage.model_copy(
        update={
            "distance_nm": voyage.distance_nm * distance_factor,
            "freight_revenue": voyage.freight_revenue * freight_factor,
        }
    )

    def jitter(value: float) -> float:
        return value * float(rng.normal(1.0, 0.06))

    perturbed_prices = FuelPriceSet(
        hsfo=jitter(prices.hsfo),
        vlsfo=jitter(prices.vlsfo),
        mgo=jitter(prices.mgo),
    )
    return perturbed_vessel, perturbed_voyage, perturbed_prices


def run_seed_study(
    profiles: list[AgentProfile],
    vessel: VesselParams,
    voyage: VoyageParams,
    seeds: list[int],
    prices: FuelPriceSet | None = None,
    factors: BlackCarbonFactors | None = None,
    scrubber_day_cost: float = DEFAULT_SCRUBBER_DAY_COST,
    hfo_compliant: bool = True,
) -> SeedStudyResult:
    """Run the multi-agent simulation under perturbed contexts across seeds."""
    base_prices = prices or FuelPriceSet(**DEFAULT_PRICES)
    base_factors = factors or BlackCarbonFactors()
    per_seed: list[MultiAgentResult] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        p_vessel, p_voyage, p_prices = _perturb_context(
            vessel, voyage, base_prices, rng
        )
        result = run_multiagent(
            profiles,
            p_vessel,
            p_voyage,
            prices=p_prices,
            factors=base_factors,
            scrubber_day_cost=scrubber_day_cost,
            hfo_compliant=hfo_compliant,
            seed=seed,
        )
        per_seed.append(result)

    stability = _build_stability(profiles, per_seed)
    cross_seed = _build_cross_seed(profiles, per_seed)
    share_mean, share_std = _population_share_distribution(per_seed)

    return SeedStudyResult(
        seeds=list(seeds),
        per_seed=per_seed,
        stability=stability,
        cross_seed=cross_seed,
        population_fuel_share_mean=share_mean,
        population_fuel_share_std=share_std,
    )


def _build_stability(
    profiles: list[AgentProfile],
    per_seed: list[MultiAgentResult],
) -> list[AgentStability]:
    stability: list[AgentStability] = []
    for profile in profiles:
        choices = [
            _decision_for(profile.agent_id, result).chosen_fuel
            for result in per_seed
        ]
        counts: dict[str, int] = {}
        for fuel in choices:
            key = fuel.value
            counts[key] = counts.get(key, 0) + 1
        dominant = max(counts, key=counts.get)
        total = len(choices)
        shares = {key: count / total for key, count in counts.items()}
        stability.append(
            AgentStability(
                agent_id=profile.agent_id,
                archetype=profile.archetype,
                dominant_choice=FuelType(dominant),
                choice_counts=counts,
                choice_shares=shares,
                robustness=counts[dominant] / total,
            )
        )
    return stability


def _decision_for(agent_id: str, result: MultiAgentResult) -> AgentDecision:
    for decision in result.decisions:
        if decision.agent_id == agent_id:
            return decision
    raise KeyError(f"Agent {agent_id} not found in result")


def _build_cross_seed(
    profiles: list[AgentProfile],
    per_seed: list[MultiAgentResult],
) -> dict[str, CrossSeedSummary]:
    summaries: dict[str, CrossSeedSummary] = {}
    for profile in profiles:
        decisions = [
            _decision_for(profile.agent_id, result) for result in per_seed
        ]
        speed = [d.chosen_speed for d in decisions]
        tce = [d.tce_per_day for d in decisions]
        bc = [d.total_bc_kg for d in decisions]
        summaries[profile.agent_id] = CrossSeedSummary(
            speed_mean=float(np.mean(speed)),
            speed_std=float(np.std(speed)),
            tce_mean=float(np.mean(tce)),
            tce_std=float(np.std(tce)),
            bc_mean=float(np.mean(bc)),
            bc_std=float(np.std(bc)),
        )
    return summaries


def _population_share_distribution(
    per_seed: list[MultiAgentResult],
) -> tuple[dict[str, float], dict[str, float]]:
    all_keys = set()
    for result in per_seed:
        all_keys.update(result.summary.fuel_shares)
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for key in sorted(all_keys):
        values = [result.summary.fuel_shares.get(key, 0.0) for result in per_seed]
        means[key] = float(np.mean(values))
        stds[key] = float(np.std(values))
    return means, stds
