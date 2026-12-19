"""Pydantic schemas for the deterministic vessel-economics solver.

The schemas define the exact contract between the LLM (which only reasons and
decides) and the deterministic solver (which performs every numerical
calculation). All inputs are validated, and all outputs are serialisable so
that they can be returned through a DeepSeek/OpenAI tool-call response.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class FuelType(str, Enum):
    """Bunker fuels currently represented; extend as alternative fuels join."""

    HSFO = "HSFO"
    VLSFO = "VLSFO"
    MGO = "MGO"


class VesselParams(BaseModel):
    """Static technical parameters of a vessel."""

    name: str = Field(..., description="Vessel identifier")
    v_design: float = Field(..., gt=0, description="Design speed in knots")
    f_design: float = Field(
        ..., gt=0, description="Main-engine daily fuel use at design speed, tonnes/day"
    )
    f_aux: float = Field(
        0.0, ge=0, description="Auxiliary-engine daily fuel use, tonnes/day"
    )
    dwt: float = Field(..., gt=0, description="Deadweight tonnage")
    v_min: float = Field(..., gt=0, description="Minimum operating speed, knots")
    v_max: float = Field(..., gt=0, description="Maximum operating speed, knots")
    ice_speed_cap: Optional[float] = Field(
        None, gt=0, description="Ice-induced speed cap, knots; None if not constrained"
    )
    specific_fuel_consumption: float = Field(
        180.0,
        gt=0,
        description="Main-engine specific fuel consumption c_f, g of fuel per kWh",
    )
    propulsive_efficiency: float = Field(
        0.70,
        gt=0,
        le=1,
        description="Propulsive efficiency eta_D converting effective power to "
        "shaft power",
    )
    frictional_coef: float = Field(
        1.40e-3,
        gt=0,
        description="Frictional resistance coefficient C_f; used only to split "
        "the total resistance into its frictional and residual components",
    )
    residual_coef: float = Field(
        0.40e-3,
        gt=0,
        description="Residual resistance coefficient C_r covering wave-making "
        "and eddy resistance; used only to split the total resistance",
    )

    @field_validator("v_max")
    @classmethod
    def _check_speed_order(cls, value: float, info) -> float:
        v_min = info.data.get("v_min")
        if v_min is not None and value < v_min:
            raise ValueError("v_max must be greater than or equal to v_min")
        return value

    def effective_v_max(self) -> float:
        """Upper speed bound after applying the ice cap, if any."""
        if self.ice_speed_cap is None:
            return self.v_max
        return min(self.v_max, self.ice_speed_cap)


class VoyageParams(BaseModel):
    """Parameters describing one voyage."""

    distance_nm: float = Field(..., gt=0, description="Sailing distance in nautical miles")
    port_days: float = Field(0.0, ge=0, description="Days spent in port")
    port_canal_fee: float = Field(
        0.0, ge=0, description="Port and canal charges for the voyage, USD"
    )
    freight_revenue: float = Field(
        ..., gt=0, description="Lump-sum freight revenue for the voyage, USD"
    )


class MarketParams(BaseModel):
    """Market prices used by the solver."""

    fuel_price: float = Field(..., gt=0, description="Main bunker price, USD/tonne")
    daily_charter_rate: Optional[float] = Field(
        None,
        ge=0,
        description="Daily time-charter equivalent / time value r used by the "
        "Ronen analytic speed check, USD/day",
    )


class FuelOption(BaseModel):
    """A candidate fuel and its compliance status under the current policy.

    Compliance is supplied by the caller (driven by policy RAG and rules); the
    solver never interprets policy text itself.
    """

    fuel: FuelType = Field(..., description="Fuel type")
    price: float = Field(..., gt=0, description="Delivered bunker price, USD/tonne")
    requires_scrubber: bool = Field(
        False, description="Whether this option relies on an installed scrubber"
    )
    scrubber_day_cost: float = Field(
        0.0, ge=0, description="Amortised scrubber cost per day, USD/day"
    )
    compliant: bool = Field(
        ..., description="Whether the option satisfies the active policy constraints"
    )


class TCEBreakdown(BaseModel):
    """Full accounting decomposition at one speed."""

    speed: float = Field(..., description="Sailing speed, knots")
    sea_days: float = Field(..., description="Days at sea")
    total_days: float = Field(..., description="Sea days plus port days")
    main_fuel_tonnes: float = Field(..., description="Main-engine fuel, tonnes")
    aux_fuel_tonnes: float = Field(..., description="Auxiliary fuel, tonnes")
    fuel_cost: float = Field(..., description="Total fuel cost, USD")
    port_canal_fee: float = Field(..., description="Port and canal charges, USD")
    total_cost: float = Field(..., description="Fuel cost plus port/canal charges, USD")
    freight_revenue: float = Field(..., description="Freight revenue, USD")
    tce_per_day: float = Field(
        ..., description="Time charter equivalent per day, USD/day"
    )


class SpeedOptimizationResult(BaseModel):
    """Result of speed optimization with analytic cross-checks."""

    optimal_speed: float = Field(..., description="Numerically optimal speed, knots")
    optimal_tce_per_day: float = Field(..., description="TCE at the optimum, USD/day")
    analytic_ronen_speed: Optional[float] = Field(
        None, description="Ronen (1982) closed-form speed, knots"
    )
    analytic_simple_speed: Optional[float] = Field(
        None,
        description="No-port/no-aux closed-form speed sqrt(A/3k) used for unit "
        "cross-checking, knots",
    )
    bound_hit: bool = Field(
        ..., description="Whether the optimum sits on a speed bound"
    )
    sea_days: float = Field(..., description="Days at sea at the optimum")
    total_days: float = Field(..., description="Total voyage days at the optimum")
    breakdown: TCEBreakdown = Field(..., description="Accounting at the optimum")
    method: str = Field(..., description="Numerical method used")
    notes: list[str] = Field(default_factory=list, description="Assumptions and caveats")


class FuelOptionCost(BaseModel):
    """Cost evaluation of one fuel option at a given speed."""

    fuel: FuelType
    price: float
    compliant: bool
    fuel_cost: float = Field(..., description="Fuel cost for the voyage, USD")
    scrubber_cost: float = Field(..., description="Scrubber cost for the voyage, USD")
    total_cost: float = Field(..., description="All-in cost, USD")


class FuelChoiceResult(BaseModel):
    """Result of the fuel comparison."""

    speed: float = Field(..., description="Speed at which options are compared, knots")
    options: list[FuelOptionCost] = Field(..., description="Evaluated options")
    recommended_fuel: FuelType = Field(..., description="Cheapest compliant fuel")
    recommended_total_cost: float = Field(
        ..., description="Total cost of the recommended option, USD"
    )
    reason: str = Field(..., description="Why this option was selected")


class ResistancePowerResult(BaseModel):
    """Hull resistance and the power required to overcome it at one speed."""

    speed_knots: float = Field(..., description="Sailing speed, knots")
    speed_mps: float = Field(..., description="Sailing speed, metres per second")
    frictional_resistance_n: float = Field(
        ..., description="Frictional resistance R_f, Newtons"
    )
    residual_resistance_n: float = Field(
        ..., description="Residual resistance R_r, Newtons"
    )
    total_resistance_n: float = Field(..., description="Total resistance R, Newtons")
    effective_power_kw: float = Field(
        ..., description="Effective power P_E = R v, kilowatts"
    )
    shaft_power_kw: float = Field(
        ..., description="Shaft power P_S = P_E / eta_D, kilowatts"
    )
    design_shaft_power_kw: float = Field(
        ..., description="Design-point shaft power used to calibrate the model, kW"
    )
