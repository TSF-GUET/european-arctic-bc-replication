"""Deterministic black-carbon accounting.

This module is independent of the LLM and follows the same discipline as the
economics solver. It converts the fuel burned by the main and auxiliary engines
into black-carbon mass through literature emission factors, and it reports the
reduction relative to an unscrubbed heavy-fuel baseline.

Default factors are in grams of black carbon per kilogram of fuel. They follow
Comer et al. (2017), whose range of 0.30 to 0.56 g/kg was adopted in the IMO
Fourth Greenhouse Gas Study (2020). The exhaust-gas cleaning removal rate is
calibrated to direct plume measurements, which report a factor near 0.15 g/kg
for fitted vessels against about 0.83 g/kg without treatment (ACP, 2024).
These values are declared literature inputs rather than new measurements, and
they can be replaced through the configuration for sensitivity analysis.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .schemas import FuelType, VesselParams, VoyageParams
from .solver import main_engine_daily_fuel, sea_days

# Human-readable provenance for the default factor choices.
FACTOR_SOURCES = {
    "comer2017": (
        "Comer et al. (2017), adopted in the IMO Fourth GHG Study (2020)"
    ),
    "acp2024": "Direct plume measurements, Atmospheric Chemistry and Physics (2024)",
    "mckuin2016": "McKuin et al., Journal of Geophysical Research (2016)",
}


class BlackCarbonFactors(BaseModel):
    """Literature black-carbon factors in grams per kilogram of fuel."""

    # Slow-speed two-stroke main engine burning residual heavy fuel.
    ef_main_residual: float = Field(0.56, gt=0)
    # Main engine burning distillate or very-low-sulfur fuel.
    ef_main_distillate: float = Field(0.30, gt=0)
    # Medium-speed four-stroke auxiliary engine.
    ef_aux: float = Field(0.40, gt=0)
    # Fraction of main-engine black carbon removed by an exhaust-gas system.
    scrubber_removal: float = Field(0.80, ge=0, le=1)


class BlackCarbonResult(BaseModel):
    """Black-carbon mass for one fuel and sailing condition."""

    fuel: FuelType
    speed: float
    scrubber_fitted: bool
    main_fuel_tonnes: float
    aux_fuel_tonnes: float
    ef_main_used: float
    ef_aux_used: float
    main_bc_kg: float
    aux_bc_kg: float
    total_bc_kg: float


class BlackCarbonReductionResult(BaseModel):
    """Candidate black carbon and its reduction against the HFO baseline."""

    candidate: BlackCarbonResult
    baseline: BlackCarbonResult
    reduction_kg: float
    reduction_percent: float
    factor_sources: dict[str, str]


def _is_residual(fuel: FuelType) -> bool:
    return fuel == FuelType.HSFO


def black_carbon_breakdown(
    vessel: VesselParams,
    voyage: VoyageParams,
    fuel: FuelType,
    speed: float,
    factors: BlackCarbonFactors,
    scrubber_fitted: bool = False,
) -> BlackCarbonResult:
    """Compute black-carbon mass for one declared fuel and speed.

    Fuel is measured in tonnes while the factor is grams per kilogram. A tonne
    holds one thousand kilograms, and one kilogram holds one thousand grams, so
    the conversions cancel and the black-carbon mass in kilograms equals the
    fuel mass in tonnes multiplied by the factor.
    """
    sd = sea_days(voyage, speed)
    total_days = sd + voyage.port_days
    main_tonnes = main_engine_daily_fuel(vessel, speed) * sd
    aux_tonnes = vessel.f_aux * total_days

    ef_main = (
        factors.ef_main_residual
        if _is_residual(fuel)
        else factors.ef_main_distillate
    )
    main_bc_kg = main_tonnes * ef_main
    if scrubber_fitted:
        main_bc_kg *= 1.0 - factors.scrubber_removal
    aux_bc_kg = aux_tonnes * factors.ef_aux

    return BlackCarbonResult(
        fuel=fuel,
        speed=speed,
        scrubber_fitted=scrubber_fitted,
        main_fuel_tonnes=main_tonnes,
        aux_fuel_tonnes=aux_tonnes,
        ef_main_used=ef_main,
        ef_aux_used=factors.ef_aux,
        main_bc_kg=main_bc_kg,
        aux_bc_kg=aux_bc_kg,
        total_bc_kg=main_bc_kg + aux_bc_kg,
    )


def black_carbon_reduction(
    vessel: VesselParams,
    voyage: VoyageParams,
    fuel: FuelType,
    speed: float,
    scrubber_fitted: bool = False,
    factors: BlackCarbonFactors | None = None,
) -> BlackCarbonReductionResult:
    """Compare a candidate against unscrubbed HFO at the same sailing speed.

    The speed is held fixed so that the contrast isolates the fuel and the
    exhaust-gas treatment rather than a change in voyage duration.
    """
    chosen_factors = factors or BlackCarbonFactors()
    candidate = black_carbon_breakdown(
        vessel,
        voyage,
        fuel,
        speed,
        chosen_factors,
        scrubber_fitted=scrubber_fitted,
    )
    baseline = black_carbon_breakdown(
        vessel,
        voyage,
        FuelType.HSFO,
        speed,
        chosen_factors,
        scrubber_fitted=False,
    )
    reduction_kg = baseline.total_bc_kg - candidate.total_bc_kg
    reduction_percent = (
        100.0 * reduction_kg / baseline.total_bc_kg
        if baseline.total_bc_kg > 0
        else 0.0
    )
    return BlackCarbonReductionResult(
        candidate=candidate,
        baseline=baseline,
        reduction_kg=reduction_kg,
        reduction_percent=reduction_percent,
        factor_sources=dict(FACTOR_SOURCES),
    )
