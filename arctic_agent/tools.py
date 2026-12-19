"""DeepSeek/OpenAI-compatible tool schemas for the deterministic solver.

The LLM never computes TCE or the optimal speed itself. It calls one of the
three tools defined here; the agent runtime executes the matching function in
``solver.py`` and returns the validated result. The schemas are generated from
the same Pydantic models, so the contract exposed to the LLM cannot drift from
the implementation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .schemas import (
    FuelOption,
    FuelType,
    MarketParams,
    VesselParams,
    VoyageParams,
)


class OptimizeSpeedToolInput(BaseModel):
    vessel: VesselParams = Field(..., description="Static vessel parameters")
    voyage: VoyageParams = Field(..., description="Voyage parameters")
    market: MarketParams = Field(..., description="Market prices and time value")


class CalculateTCEToolInput(BaseModel):
    vessel: VesselParams = Field(..., description="Static vessel parameters")
    voyage: VoyageParams = Field(..., description="Voyage parameters")
    fuel_price: float = Field(..., gt=0, description="Bunker price, USD/tonne")
    speed: float = Field(..., gt=0, description="Speed to evaluate, knots")


class CompareFuelsToolInput(BaseModel):
    vessel: VesselParams = Field(..., description="Static vessel parameters")
    voyage: VoyageParams = Field(..., description="Voyage parameters")
    speed: float = Field(..., gt=0, description="Speed at which to compare, knots")
    options: list[FuelOption] = Field(
        ..., min_length=1, description="Candidate fuel options with compliance flags"
    )


class BlackCarbonToolInput(BaseModel):
    vessel: VesselParams = Field(..., description="Static vessel parameters")
    voyage: VoyageParams = Field(..., description="Voyage parameters")
    fuel: FuelType = Field(..., description="Fuel burned for the candidate option")
    speed: float = Field(..., gt=0, description="Sailing speed, knots")
    scrubber_fitted: bool = Field(
        False, description="Whether an exhaust-gas cleaning system is fitted"
    )


class ResistancePowerToolInput(BaseModel):
    vessel: VesselParams = Field(..., description="Static vessel parameters")
    speed: float = Field(..., gt=0, description="Sailing speed, knots")


def _function_tool(name: str, description: str, model: type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": model.model_json_schema(),
        },
    }


def all_tool_schemas() -> list[dict]:
    """Return the full set of solver tool definitions for tool calling."""
    return [
        _function_tool(
            "optimize_speed",
            "Find the TCE-maximizing sailing speed using a deterministic, "
            "bounded numerical optimizer, and return the optimum with analytic "
            "cross-checks and the full TCE breakdown. Use this whenever a "
            "vessel's optimal speed or daily earnings are needed.",
            OptimizeSpeedToolInput,
        ),
        _function_tool(
            "calculate_tce",
            "Compute the deterministic time charter equivalent per day and its "
            "full accounting decomposition at a specified speed.",
            CalculateTCEToolInput,
        ),
        _function_tool(
            "compare_fuels",
            "Compare candidate bunker fuel options at a given speed and return "
            "the cheapest policy-compliant option; non-compliant options are "
            "excluded regardless of price.",
            CompareFuelsToolInput,
        ),
        _function_tool(
            "black_carbon",
            "Compute deterministic black-carbon mass for the main and auxiliary "
            "engines and report the reduction against an unscrubbed HFO baseline "
            "at the same speed. Use this whenever black-carbon emissions or a "
            "reduction percentage are needed.",
            BlackCarbonToolInput,
        ),
        _function_tool(
            "resistance_power",
            "Compute deterministic hull resistance split into frictional and "
            "residual components, and report the effective and shaft power "
            "required at the given speed. Use this whenever resistance or "
            "required power is needed.",
            ResistancePowerToolInput,
        ),
    ]
