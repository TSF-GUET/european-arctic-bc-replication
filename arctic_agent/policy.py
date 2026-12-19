"""Policy simulation over a heterogeneous fleet.

The module is independent of the language model and of the observed estimates.
It builds a heterogeneous fleet from declared structural priors, applies each
policy scenario through the deterministic solver, and aggregates a fleet-level
difference-in-differences speed effect in knots.

The simulated effect is produced without reading the observed causal estimate,
so it can be passed to the validation gate as genuine out-of-event evidence.
Near-port treated vessels and open-sea control vessels differ in voyage length,
port-time share and speed bounds, and these structural differences drive the
relative speed response rather than any calibration to the observed means.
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

# Fixed pre-policy HSFO price (USD/tonne) used for the counterfactual path.
BASELINE_HSFO_PRICE = 450.0


class GroupKey(str, Enum):
    """The two fleet groups that mirror the empirical treated and control cells."""

    TREATED = "treated"
    CONTROL = "control"


class VesselRecord(BaseModel):
    """One vessel together with its structural and voyage parameters."""

    vessel_id: str
    group: GroupKey
    vessel: VesselParams
    voyage: VoyageParams


class ScenarioConfig(BaseModel):
    """A policy and market configuration applied to the whole fleet."""

    name: str
    p_hsfo: float = Field(..., gt=0, description="HSFO bunker price, USD/tonne")
    p_vlsfo: float = Field(..., gt=0, description="VLSFO bunker price, USD/tonne")
    p_mgo: float = Field(..., gt=0, description="MGO bunker price, USD/tonne")
    scrubber_day_cost: float = Field(
        2500.0, ge=0, description="Amortised scrubber cost, USD/day"
    )
    bc_tax_per_kg: float = Field(
        0.0, ge=0, description="Black-carbon charge, USD per kilogram of black carbon"
    )
    hfo_compliant: bool = Field(
        True, description="Whether HSFO is a compliant fuel under the policy"
    )
    hfo_requires_scrubber: bool = Field(
        True, description="Whether compliant HSFO requires an installed scrubber"
    )
    freight_multiplier: float = Field(
        1.0, gt=0, description="Scaling factor applied to voyage freight revenue"
    )


class PathOutcome(BaseModel):
    """The decision and emissions of one vessel on one path."""

    fuel: FuelType
    speed: float
    tce_per_day: float
    total_bc_kg: float
    fuel_cost: float
    scrubber_fitted: bool


class VesselSimulation(BaseModel):
    """The pre and post paths for one vessel and its speed change."""

    vessel_id: str
    group: GroupKey
    pre: PathOutcome
    post: PathOutcome
    speed_change: float


class FleetEffect(BaseModel):
    """Aggregated fleet response to one scenario."""

    scenario: str
    n_vessels: int
    treated_pre_speed: float
    treated_post_speed: float
    control_pre_speed: float
    control_post_speed: float
    delta_sim: float
    treated_pre_bc: float
    treated_post_bc: float
    control_pre_bc: float
    control_post_bc: float
    fleet_bc_reduction_percent: float
    fuel_shares_post: dict[str, float]


def _vessel_record(
    rng: np.random.Generator, group: GroupKey, index: int
) -> VesselRecord:
    """Sample one vessel from the structural priors of its group."""
    if group == GroupKey.TREATED:
        # Near-port vessels run short voyages with long port time and a high
        # minimum maneuvering speed. Low freight rates push the unconstrained
        # optimum onto that lower bound, so the sailing speed is anchored by
        # port operations and responds little to the fuel-price shock.
        v_design = rng.uniform(12.5, 14.0)
        f_design = rng.uniform(26.0, 32.0)
        v_min = rng.uniform(7.5, 8.5)
        distance = rng.uniform(1500.0, 3500.0)
        port_days = rng.uniform(4.0, 8.0)
        fee = rng.uniform(80000.0, 140000.0)
        freight_rate = rng.uniform(80.0, 95.0)
        v_max = v_design + 1.0
    else:
        # Open-sea vessels run long voyages with short port time and wide speed
        # bounds, so they stay on interior optima and absorb a cost shock through
        # slow steaming whenever they switch to the more expensive distillate.
        v_design = rng.uniform(14.5, 16.0)
        f_design = rng.uniform(28.0, 34.0)
        v_min = rng.uniform(5.5, 6.5)
        distance = rng.uniform(7000.0, 10000.0)
        port_days = rng.uniform(1.0, 3.0)
        fee = rng.uniform(120000.0, 200000.0)
        freight_rate = rng.uniform(110.0, 135.0)
        v_max = v_design + 1.5

    f_aux = rng.uniform(1.0, 1.6)
    freight_revenue = freight_rate * distance

    vessel = VesselParams(
        name=f"{group.value}-{index:03d}",
        v_design=v_design,
        f_design=f_design,
        f_aux=f_aux,
        dwt=rng.uniform(55000.0, 65000.0),
        v_min=v_min,
        v_max=v_max,
    )
    voyage = VoyageParams(
        distance_nm=distance,
        port_days=port_days,
        port_canal_fee=fee,
        freight_revenue=freight_revenue,
    )
    return VesselRecord(
        vessel_id=f"{group.value}_{index:03d}",
        group=group,
        vessel=vessel,
        voyage=voyage,
    )


def build_fleet(n_per_group: int = 20, base_seed: int = 2026) -> list[VesselRecord]:
    """Build the two-group fleet from fixed, reproducible random streams."""
    records: list[VesselRecord] = []
    for offset, group in (
        (0, GroupKey.TREATED),
        (10000, GroupKey.CONTROL),
    ):
        rng = np.random.default_rng(base_seed + offset)
        for index in range(n_per_group):
            records.append(_vessel_record(rng, group, index))
    return records


def _effective_fuel_price(
    fuel: FuelType,
    listed_price: float,
    bc_tax: float,
    factors: BlackCarbonFactors,
) -> float:
    """Add the per-tonne black-carbon charge to the listed bunker price.

    One tonne of fuel emits a number of black-carbon kilograms equal to the
    factor in grams per kilogram, so the tax adds factor times the charge per
    kilogram to each tonne of fuel.
    """
    if fuel == FuelType.HSFO:
        ef = factors.ef_main_residual
    else:
        ef = factors.ef_main_distillate
    return listed_price + ef * bc_tax


def _scaled_voyage(
    voyage: VoyageParams, multiplier: float
) -> VoyageParams:
    """Return a voyage with freight revenue scaled by the market multiplier."""
    if multiplier == 1.0:
        return voyage
    return voyage.model_copy(
        update={"freight_revenue": voyage.freight_revenue * multiplier}
    )


def _optimize_path(
    record: VesselRecord,
    fuel: FuelType,
    listed_price: float,
    scenario: ScenarioConfig,
    factors: BlackCarbonFactors,
    scrubber_fitted: bool,
) -> PathOutcome:
    """Optimize one compliant fuel path and measure its black carbon."""
    eff_price = _effective_fuel_price(
        fuel, listed_price, scenario.bc_tax_per_kg, factors
    )
    market = MarketParams(fuel_price=eff_price)
    voyage = _scaled_voyage(record.voyage, scenario.freight_multiplier)
    opt = optimize_speed(record.vessel, voyage, market)

    tce = opt.optimal_tce_per_day
    if scrubber_fitted:
        tce -= scenario.scrubber_day_cost

    bc = black_carbon_breakdown(
        record.vessel,
        voyage,
        fuel,
        opt.optimal_speed,
        factors,
        scrubber_fitted=scrubber_fitted,
    )
    return PathOutcome(
        fuel=fuel,
        speed=opt.optimal_speed,
        tce_per_day=tce,
        total_bc_kg=bc.total_bc_kg,
        fuel_cost=opt.breakdown.fuel_cost,
        scrubber_fitted=scrubber_fitted,
    )


def _pre_path(
    record: VesselRecord, factors: BlackCarbonFactors
) -> PathOutcome:
    """Compute the unregulated counterfactual path on unscrubbed HSFO."""
    market = MarketParams(fuel_price=BASELINE_HSFO_PRICE)
    opt = optimize_speed(record.vessel, record.voyage, market)
    bc = black_carbon_breakdown(
        record.vessel,
        record.voyage,
        FuelType.HSFO,
        opt.optimal_speed,
        factors,
        scrubber_fitted=False,
    )
    return PathOutcome(
        fuel=FuelType.HSFO,
        speed=opt.optimal_speed,
        tce_per_day=opt.optimal_tce_per_day,
        total_bc_kg=bc.total_bc_kg,
        fuel_cost=opt.breakdown.fuel_cost,
        scrubber_fitted=False,
    )


def _post_path(
    record: VesselRecord,
    scenario: ScenarioConfig,
    factors: BlackCarbonFactors,
) -> PathOutcome:
    """Select the TCE-maximizing compliant path under the policy."""
    candidates = [
        _optimize_path(
            record, FuelType.VLSFO, scenario.p_vlsfo, scenario, factors, False
        ),
        _optimize_path(
            record, FuelType.MGO, scenario.p_mgo, scenario, factors, False
        ),
    ]
    if scenario.hfo_compliant:
        candidates.append(
            _optimize_path(
                record,
                FuelType.HSFO,
                scenario.p_hsfo,
                scenario,
                factors,
                scenario.hfo_requires_scrubber,
            )
        )
    return max(candidates, key=lambda path: path.tce_per_day)


def simulate_vessel(
    record: VesselRecord,
    scenario: ScenarioConfig,
    factors: BlackCarbonFactors | None = None,
) -> VesselSimulation:
    """Simulate the pre and post decisions for a single vessel."""
    chosen_factors = factors or BlackCarbonFactors()
    pre = _pre_path(record, chosen_factors)
    post = _post_path(record, scenario, chosen_factors)
    return VesselSimulation(
        vessel_id=record.vessel_id,
        group=record.group,
        pre=pre,
        post=post,
        speed_change=post.speed - pre.speed,
    )


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def simulate_fleet(
    records: list[VesselRecord],
    scenario: ScenarioConfig,
    factors: BlackCarbonFactors | None = None,
) -> FleetEffect:
    """Simulate every vessel and aggregate the fleet-level effect."""
    chosen_factors = factors or BlackCarbonFactors()
    sims = [simulate_vessel(r, scenario, chosen_factors) for r in records]
    treated = [s for s in sims if s.group == GroupKey.TREATED]
    control = [s for s in sims if s.group == GroupKey.CONTROL]

    treated_pre = _mean([s.pre.speed for s in treated])
    treated_post = _mean([s.post.speed for s in treated])
    control_pre = _mean([s.pre.speed for s in control])
    control_post = _mean([s.post.speed for s in control])
    delta_sim = (treated_post - treated_pre) - (control_post - control_pre)

    treated_pre_bc = _mean([s.pre.total_bc_kg for s in treated])
    treated_post_bc = _mean([s.post.total_bc_kg for s in treated])
    control_pre_bc = _mean([s.pre.total_bc_kg for s in control])
    control_post_bc = _mean([s.post.total_bc_kg for s in control])

    pre_bc_total = sum(s.pre.total_bc_kg for s in sims)
    post_bc_total = sum(s.post.total_bc_kg for s in sims)
    fleet_bc_reduction = (
        100.0 * (pre_bc_total - post_bc_total) / pre_bc_total
        if pre_bc_total > 0
        else 0.0
    )

    fuel_counts: dict[str, int] = {}
    for sim in sims:
        key = sim.post.fuel.value
        if sim.post.scrubber_fitted:
            key += "+scrubber"
        fuel_counts[key] = fuel_counts.get(key, 0) + 1
    fuel_shares = {key: count / len(sims) for key, count in fuel_counts.items()}

    return FleetEffect(
        scenario=scenario.name,
        n_vessels=len(sims),
        treated_pre_speed=treated_pre,
        treated_post_speed=treated_post,
        control_pre_speed=control_pre,
        control_post_speed=control_post,
        delta_sim=delta_sim,
        treated_pre_bc=treated_pre_bc,
        treated_post_bc=treated_post_bc,
        control_pre_bc=control_pre_bc,
        control_post_bc=control_post_bc,
        fleet_bc_reduction_percent=fleet_bc_reduction,
        fuel_shares_post=fuel_shares,
    )
