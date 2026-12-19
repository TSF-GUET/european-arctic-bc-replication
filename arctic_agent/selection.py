"""Structural fleet composition and selection model.

The single-vessel policy model holds the fleet mix fixed, so it captures only
the within-vessel speed response. This module adds the missing selection
channel. It defines a pool of vessel types, evaluates each type's profit under
every policy through the deterministic solver, and converts the profits into
entry probabilities through a discrete logit rule.

The regional mean speed is then decomposed into a within-vessel term, a
composition term, and their interaction, and the two groups are compared in the
same difference-in-differences logic as the empirical analysis. No observed
estimate enters the model, and the resulting simulated effect is independent
evidence for the validation gate.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

import numpy as np

from .emissions import BlackCarbonFactors
from .policy import (
    GroupKey,
    PathOutcome,
    ScenarioConfig,
    VesselRecord,
    _post_path,
    _pre_path,
)
from .schemas import VesselParams, VoyageParams


class VesselTypeProfile(BaseModel):
    """Technical priors that distinguish one vessel type from another."""

    type_name: str
    v_design: float
    f_design: float
    f_aux: float
    v_min: float
    dwt: float


# Fixed vessel-type pool. The priors span the speed range observed in merchant
# Arctic traffic, and they are declared without reference to the causal estimate.
DEFAULT_TYPE_PROFILES: list[VesselTypeProfile] = [
    VesselTypeProfile(
        type_name="slow_feeder",
        v_design=12.8,
        f_design=27.0,
        f_aux=1.3,
        v_min=8.0,
        dwt=58000.0,
    ),
    VesselTypeProfile(
        type_name="eco_handymax",
        v_design=13.6,
        f_design=28.5,
        f_aux=1.2,
        v_min=7.5,
        dwt=60000.0,
    ),
    VesselTypeProfile(
        type_name="handymax",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        v_min=7.0,
        dwt=60000.0,
    ),
    VesselTypeProfile(
        type_name="fast_bulk",
        v_design=15.8,
        f_design=33.0,
        f_aux=1.1,
        v_min=6.0,
        dwt=63000.0,
    ),
]

# Structural voyage priors that separate near-port from open-sea operations.
GROUP_VOYAGE: dict[GroupKey, dict] = {
    GroupKey.TREATED: dict(
        distance_nm=2500.0,
        port_days=6.0,
        port_canal_fee=110000.0,
        freight_rate=87.0,
    ),
    GroupKey.CONTROL: dict(
        distance_nm=8500.0,
        port_days=2.0,
        port_canal_fee=160000.0,
        freight_rate=122.0,
    ),
}


def _build_record(
    profile: VesselTypeProfile, group: GroupKey
):
    """Build the vessel and voyage for one type inside one group."""
    spec = GROUP_VOYAGE[group]
    vessel = VesselParams(
        name=f"{profile.type_name}_{group.value}",
        v_design=profile.v_design,
        f_design=profile.f_design,
        f_aux=profile.f_aux,
        dwt=profile.dwt,
        v_min=profile.v_min,
        v_max=profile.v_design + 1.0,
    )
    voyage = VoyageParams(
        distance_nm=spec["distance_nm"],
        port_days=spec["port_days"],
        port_canal_fee=spec["port_canal_fee"],
        freight_revenue=spec["freight_rate"] * spec["distance_nm"],
    )
    return vessel, voyage


def _logit_shares(tces: np.ndarray, beta: float) -> np.ndarray:
    """Return softmax entry probabilities with a stable numerical transform."""
    scaled = beta * np.asarray(tces, dtype=float)
    centered = scaled - np.max(scaled)
    exp_values = np.exp(centered)
    return exp_values / np.sum(exp_values)


class TypeCell(BaseModel):
    """Pre and post paths for one type inside one group."""

    type_name: str
    pre: PathOutcome
    post: PathOutcome


class GroupDecomposition(BaseModel):
    """Mean-speed decomposition for one group across the policy."""

    group: str
    pre_shares: list[float]
    post_shares: list[float]
    pre_speeds: list[float]
    post_speeds: list[float]
    pre_mean_speed: float
    post_mean_speed: float
    within_effect: float
    composition_effect: float
    interaction_effect: float
    total_change: float


class SelectionResult(BaseModel):
    """Two-group selection result and the simulated difference-in-differences."""

    scenario: str
    beta: float
    type_names: list[str]
    treated: GroupDecomposition
    control: GroupDecomposition
    delta_sim_total: float
    delta_sim_within: float
    delta_sim_composition: float
    delta_sim_interaction: float


def _type_scrubber_cost(
    scenario: ScenarioConfig, profile: VesselTypeProfile
) -> float:
    """Scale the scrubber day cost by the main-engine size of the type.

    The reference cost of 2500 corresponds to a design fuel use of 30 tonnes
    per day, so a larger engine carries a proportionally higher daily charge.
    """
    return scenario.scrubber_day_cost * (profile.f_design / 30.0)


def _evaluate_types(
    group: GroupKey,
    scenario: ScenarioConfig,
    profiles: list[VesselTypeProfile],
    factors: BlackCarbonFactors,
) -> list[TypeCell]:
    """Evaluate the pre and post path of every type in a group."""
    cells: list[TypeCell] = []
    for profile in profiles:
        vessel, voyage = _build_record(profile, group)
        record = VesselRecord(
            vessel_id=f"{profile.type_name}_{group.value}",
            group=group,
            vessel=vessel,
            voyage=voyage,
        )
        type_scenario = scenario.model_copy(
            update={
                "scrubber_day_cost": _type_scrubber_cost(scenario, profile)
            }
        )
        pre = _pre_path(record, factors)
        post = _post_path(record, type_scenario, factors)
        cells.append(
            TypeCell(type_name=profile.type_name, pre=pre, post=post)
        )
    return cells


def _decompose(
    group: GroupKey,
    cells: list[TypeCell],
    beta: float,
) -> GroupDecomposition:
    """Compute entry shares and the within versus composition decomposition."""
    pre_tces = np.array([cell.pre.tce_per_day for cell in cells])
    post_tces = np.array([cell.post.tce_per_day for cell in cells])
    pre_shares = _logit_shares(pre_tces, beta)
    post_shares = _logit_shares(post_tces, beta)

    pre_speeds = np.array([cell.pre.speed for cell in cells])
    post_speeds = np.array([cell.post.speed for cell in cells])

    pre_mean = float(np.sum(pre_shares * pre_speeds))
    post_mean = float(np.sum(post_shares * post_speeds))

    share_change = post_shares - pre_shares
    speed_change = post_speeds - pre_speeds

    within = float(np.sum(pre_shares * speed_change))
    composition = float(np.sum(share_change * pre_speeds))
    interaction = float(np.sum(share_change * speed_change))
    total = float(post_mean - pre_mean)

    return GroupDecomposition(
        group=group.value,
        pre_shares=[float(x) for x in pre_shares],
        post_shares=[float(x) for x in post_shares],
        pre_speeds=[float(x) for x in pre_speeds],
        post_speeds=[float(x) for x in post_speeds],
        pre_mean_speed=pre_mean,
        post_mean_speed=post_mean,
        within_effect=within,
        composition_effect=composition,
        interaction_effect=interaction,
        total_change=total,
    )


def simulate_selection(
    scenario: ScenarioConfig,
    beta: float = 0.0003,
    profiles: list[VesselTypeProfile] | None = None,
    factors: BlackCarbonFactors | None = None,
) -> SelectionResult:
    """Run the full selection model and aggregate the simulated effect."""
    chosen_profiles = profiles or DEFAULT_TYPE_PROFILES
    chosen_factors = factors or BlackCarbonFactors()

    treated_cells = _evaluate_types(
        GroupKey.TREATED, scenario, chosen_profiles, chosen_factors
    )
    control_cells = _evaluate_types(
        GroupKey.CONTROL, scenario, chosen_profiles, chosen_factors
    )
    treated = _decompose(GroupKey.TREATED, treated_cells, beta)
    control = _decompose(GroupKey.CONTROL, control_cells, beta)

    delta_total = treated.total_change - control.total_change
    delta_within = treated.within_effect - control.within_effect
    delta_composition = (
        treated.composition_effect - control.composition_effect
    )
    delta_interaction = (
        treated.interaction_effect - control.interaction_effect
    )

    return SelectionResult(
        scenario=scenario.name,
        beta=beta,
        type_names=[p.type_name for p in chosen_profiles],
        treated=treated,
        control=control,
        delta_sim_total=delta_total,
        delta_sim_within=delta_within,
        delta_sim_composition=delta_composition,
        delta_sim_interaction=delta_interaction,
    )
