"""Deterministic vessel-economics solver.

This module is intentionally independent of any LLM. It reproduces the
time-charter-equivalent (TCE) accounting and the speed/fuel optimization as
pure, deterministic functions so that the LLM never performs numerical
computation; instead, the agent calls these functions as tools.

Main-engine fuel consumption follows the standard cubic law
    F(v) = F_design * (v / v_design) ** 3.
Speed optimization uses bounded scalar minimization of the negative TCE, with
two independent analytic checks:
  * the no-port/no-aux closed form sqrt(A / 3k), which is exact under those
    simplifying assumptions and is used in unit tests;
  * the Ronen (1982) / Stopford classical speed v_design * (r / (3 p F_design))^(1/3).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar

from .schemas import (
    FuelChoiceResult,
    FuelOption,
    FuelOptionCost,
    MarketParams,
    ResistancePowerResult,
    SpeedOptimizationResult,
    TCEBreakdown,
    VesselParams,
    VoyageParams,
)

_TOL = 1e-6
KNOT_TO_MPS = 0.514444


def main_engine_daily_fuel(vessel: VesselParams, speed: float) -> float:
    """Main-engine daily fuel consumption at ``speed``, tonnes/day."""
    return vessel.f_design * (speed / vessel.v_design) ** 3


def design_shaft_power(vessel: VesselParams) -> float:
    """Design-point shaft power in kW implied by the design fuel burn.

    The design fuel use is given in tonnes per day. Converting it to grams per
    hour and dividing by the specific fuel consumption c_f in g/kWh yields the
    design shaft power.
    """
    grams_per_hour = vessel.f_design * 1_000_000.0 / 24.0
    return grams_per_hour / vessel.specific_fuel_consumption


def resistance_and_power(
    vessel: VesselParams, speed: float
) -> ResistancePowerResult:
    """Hull resistance and required power at ``speed``.

    The model is calibrated at the design point so that it stays consistent
    with the cubic fuel law. At the design speed the shaft power equals the
    design shaft power inferred from f_design and c_f. Resistance scales with
    the square of speed while power scales with its cube, and the two resistance
    coefficients split the total into frictional and residual components.
    """
    if speed <= 0.0:
        raise ValueError("Speed must be positive")

    p_design = design_shaft_power(vessel)
    v_design_mps = vessel.v_design * KNOT_TO_MPS
    v_mps = speed * KNOT_TO_MPS

    # Effective power at the design point and the matching total resistance.
    pe_design_w = p_design * 1000.0 * vessel.propulsive_efficiency
    r_design_n = pe_design_w / v_design_mps

    # Split the design resistance according to the coefficient ratio.
    c_sum = vessel.frictional_coef + vessel.residual_coef
    rf_design = r_design_n * vessel.frictional_coef / c_sum
    rr_design = r_design_n * vessel.residual_coef / c_sum

    speed_ratio = speed / vessel.v_design
    r_factor = speed_ratio**2
    r_f = rf_design * r_factor
    r_r = rr_design * r_factor
    r_total = r_design_n * r_factor

    p_e_kw = r_total * v_mps / 1000.0
    p_s_kw = p_e_kw / vessel.propulsive_efficiency

    return ResistancePowerResult(
        speed_knots=speed,
        speed_mps=v_mps,
        frictional_resistance_n=r_f,
        residual_resistance_n=r_r,
        total_resistance_n=r_total,
        effective_power_kw=p_e_kw,
        shaft_power_kw=p_s_kw,
        design_shaft_power_kw=p_design,
    )


def sea_days(voyage: VoyageParams, speed: float) -> float:
    """Days required to sail the voyage distance at ``speed``."""
    return voyage.distance_nm / (24.0 * speed)


def tce_breakdown(
    vessel: VesselParams,
    voyage: VoyageParams,
    fuel_price: float,
    speed: float,
) -> TCEBreakdown:
    """Compute the full TCE accounting at a single speed."""
    sd = sea_days(voyage, speed)
    total_days = sd + voyage.port_days

    main_tonnes = main_engine_daily_fuel(vessel, speed) * sd
    aux_tonnes = vessel.f_aux * total_days
    fuel_cost = (main_tonnes + aux_tonnes) * fuel_price

    total_cost = fuel_cost + voyage.port_canal_fee
    tce = (voyage.freight_revenue - total_cost) / total_days

    return TCEBreakdown(
        speed=speed,
        sea_days=sd,
        total_days=total_days,
        main_fuel_tonnes=main_tonnes,
        aux_fuel_tonnes=aux_tonnes,
        fuel_cost=fuel_cost,
        port_canal_fee=voyage.port_canal_fee,
        total_cost=total_cost,
        freight_revenue=voyage.freight_revenue,
        tce_per_day=tce,
    )


def tce_per_day(
    vessel: VesselParams,
    voyage: VoyageParams,
    fuel_price: float,
    speed: float,
) -> float:
    """TCE per day at a given speed; convenience scalar used by the optimizer."""
    return tce_breakdown(vessel, voyage, fuel_price, speed).tce_per_day


def ronen_speed(vessel: VesselParams, market: MarketParams) -> Optional[float]:
    """Classical Ronen (1982) optimal speed.

    v* = v_design * (r / (3 * p_fuel * F_design))^(1/3), where r is the daily
    time value of the vessel. Returns None when r is not supplied.
    """
    if market.daily_charter_rate is None:
        return None
    denominator = 3.0 * market.fuel_price * vessel.f_design
    return vessel.v_design * (market.daily_charter_rate / denominator) ** (1.0 / 3.0)


def simple_analytic_speed(
    vessel: VesselParams,
    voyage: VoyageParams,
    fuel_price: float,
) -> Optional[float]:
    """Exact no-port/no-aux closed form sqrt(A / 3k).

    Here A = freight revenue minus port/canal fees and
    k = p_fuel * F_design * distance / (24 * v_design^3), so that the main-engine
    fuel bill is k * v^2. This is the analytic target used in unit tests under
    port_days = 0 and f_aux = 0.
    """
    fixed = voyage.freight_revenue - voyage.port_canal_fee
    k = (
        fuel_price
        * vessel.f_design
        * voyage.distance_nm
        / (24.0 * vessel.v_design**3)
    )
    if fixed <= 0.0 or k <= 0.0:
        return None
    return float(math.sqrt(fixed / (3.0 * k)))


def optimize_speed(
    vessel: VesselParams,
    voyage: VoyageParams,
    market: MarketParams,
) -> SpeedOptimizationResult:
    """Find the TCE-maximizing speed with bounded scalar optimization."""
    v_low = vessel.v_min
    v_high = vessel.effective_v_max()
    if v_high <= v_low:
        raise ValueError("Effective upper speed bound must exceed v_min")

    def objective(speed: float) -> float:
        return -tce_per_day(vessel, voyage, market.fuel_price, speed)

    result = minimize_scalar(
        objective,
        bounds=(v_low, v_high),
        method="bounded",
        options={"xatol": 1e-9},
    )
    if not result.success:  # pragma: no cover - scipy bounded is robust here
        raise RuntimeError(f"Speed optimization failed: {result.message}")

    v_opt = float(result.x)
    breakdown = tce_breakdown(vessel, voyage, market.fuel_price, v_opt)
    bound_hit = (
        abs(v_opt - v_low) < 1e-5 or abs(v_opt - v_high) < 1e-5
    )

    ronen = ronen_speed(vessel, market)
    simple = simple_analytic_speed(vessel, voyage, market.fuel_price)

    notes = [
        "Numerical result maximizes the full TCE objective including auxiliary "
        "fuel, port days and speed bounds.",
        "The simple analytic speed ignores port days and auxiliary fuel; expect "
        "deviation when either is material.",
        "The Ronen speed treats the daily charter rate as the time value and "
        "ignores port time; it is an independent classical benchmark.",
    ]
    if vessel.ice_speed_cap is not None and vessel.ice_speed_cap < vessel.v_max:
        notes.append(
            "An ice speed cap is active; the upper bound used is the ice cap."
        )

    return SpeedOptimizationResult(
        optimal_speed=v_opt,
        optimal_tce_per_day=breakdown.tce_per_day,
        analytic_ronen_speed=ronen,
        analytic_simple_speed=simple,
        bound_hit=bound_hit,
        sea_days=breakdown.sea_days,
        total_days=breakdown.total_days,
        breakdown=breakdown,
        method="scipy.optimize.minimize_scalar (bounded)",
        notes=notes,
    )


def compare_fuels(
    vessel: VesselParams,
    voyage: VoyageParams,
    options: list[FuelOption],
    speed: float,
) -> FuelChoiceResult:
    """Compare fuel options at ``speed`` and return the cheapest compliant one."""
    if not options:
        raise ValueError("At least one fuel option is required")

    sd = sea_days(voyage, speed)
    total_days = sd + voyage.port_days
    main_tonnes = main_engine_daily_fuel(vessel, speed) * sd
    aux_tonnes = vessel.f_aux * total_days
    fuel_tonnes = main_tonnes + aux_tonnes

    evaluated: list[FuelOptionCost] = []
    for option in options:
        fuel_cost = fuel_tonnes * option.price
        scrubber_cost = (
            option.scrubber_day_cost * total_days if option.requires_scrubber else 0.0
        )
        evaluated.append(
            FuelOptionCost(
                fuel=option.fuel,
                price=option.price,
                compliant=option.compliant,
                fuel_cost=fuel_cost,
                scrubber_cost=scrubber_cost,
                total_cost=fuel_cost + scrubber_cost,
            )
        )

    compliant = [row for row in evaluated if row.compliant]
    if not compliant:
        raise ValueError(
            "No compliant fuel option under the current policy constraints"
        )

    best = min(compliant, key=lambda row: row.total_cost)
    reason = (
        f"{best.fuel.value} has the lowest all-in cost "
        f"({best.total_cost:,.0f} USD) among the policy-compliant options; "
        "non-compliant options are excluded regardless of price."
    )
    return FuelChoiceResult(
        speed=speed,
        options=evaluated,
        recommended_fuel=best.fuel,
        recommended_total_cost=best.total_cost,
        reason=reason,
    )
