"""Tool execution runtime for the agent.

The runtime is the only place where the model's tool calls meet executable
code. It registers each tool's schema together with a handler; when the model
requests a call, the JSON arguments are validated through the same Pydantic
contract that generated the schema, and the matching deterministic function is
invoked. Results are plain JSON-ready dictionaries.

Solver tools are always registered. The RAG policy-search tool is registered
when a retriever is supplied, and its handler hard-codes the event's cutoff
year so the model cannot widen the information boundary.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, Field

from ..emissions import black_carbon_reduction
from ..solver import (
    compare_fuels,
    optimize_speed,
    resistance_and_power,
    tce_breakdown,
)
from ..tools import (
    BlackCarbonToolInput,
    CalculateTCEToolInput,
    CompareFuelsToolInput,
    OptimizeSpeedToolInput,
    ResistancePowerToolInput,
    all_tool_schemas,
)


class PolicySearchToolInput(BaseModel):
    """Input contract for the policy retrieval tool."""

    query: str = Field(..., min_length=1, description="Natural-language policy question")


@dataclass
class RegisteredTool:
    schema: dict
    handler: Callable[[dict], dict]


def _handle_optimize_speed(args: dict) -> dict:
    parsed = OptimizeSpeedToolInput.model_validate(args)
    result = optimize_speed(parsed.vessel, parsed.voyage, parsed.market)
    return result.model_dump(mode="json")


def _handle_calculate_tce(args: dict) -> dict:
    parsed = CalculateTCEToolInput.model_validate(args)
    result = tce_breakdown(
        parsed.vessel, parsed.voyage, parsed.fuel_price, parsed.speed
    )
    return result.model_dump(mode="json")


def _handle_compare_fuels(args: dict) -> dict:
    parsed = CompareFuelsToolInput.model_validate(args)
    result = compare_fuels(
        parsed.vessel, parsed.voyage, parsed.options, parsed.speed
    )
    return result.model_dump(mode="json")


def _handle_black_carbon(args: dict) -> dict:
    parsed = BlackCarbonToolInput.model_validate(args)
    result = black_carbon_reduction(
        parsed.vessel,
        parsed.voyage,
        parsed.fuel,
        parsed.speed,
        scrubber_fitted=parsed.scrubber_fitted,
    )
    return result.model_dump(mode="json")


def _handle_resistance_power(args: dict) -> dict:
    parsed = ResistancePowerToolInput.model_validate(args)
    result = resistance_and_power(parsed.vessel, parsed.speed)
    return result.model_dump(mode="json")


class ToolRuntime:
    """Registry and dispatcher for every tool exposed to the model."""

    def __init__(self, retriever=None, cutoff_year: int | None = None):
        schemas = {tool["function"]["name"]: tool for tool in all_tool_schemas()}
        self._tools: dict[str, RegisteredTool] = {
            "optimize_speed": RegisteredTool(
                schemas["optimize_speed"], _handle_optimize_speed
            ),
            "calculate_tce": RegisteredTool(
                schemas["calculate_tce"], _handle_calculate_tce
            ),
            "compare_fuels": RegisteredTool(
                schemas["compare_fuels"], _handle_compare_fuels
            ),
            "black_carbon": RegisteredTool(
                schemas["black_carbon"], _handle_black_carbon
            ),
            "resistance_power": RegisteredTool(
                schemas["resistance_power"], _handle_resistance_power
            ),
        }
        if retriever is not None:
            self._register_policy_search(retriever, cutoff_year)

    def _register_policy_search(self, retriever, cutoff_year: int) -> None:
        def handle(args: dict) -> dict:
            parsed = PolicySearchToolInput.model_validate(args)
            result = retriever.retrieve(
                parsed.query, as_of_year=cutoff_year, limit=8
            )
            return {
                "query": parsed.query,
                "cutoff_year": cutoff_year,
                "evidence": [
                    {
                        "doc_id": hit.doc_id,
                        "section_path": hit.section_path,
                        "text": hit.text,
                        "score": round(hit.score, 4),
                    }
                    for hit in result.hits
                ],
            }

        schema = {
            "type": "function",
            "function": {
                "name": "policy_search",
                "description": (
                    "Retrieve regulatory policy text that was publicly knowable "
                    "within the current information cutoff. Use this to ground "
                    "compliance rules and exemptions before choosing a fuel or "
                    "speed. The cutoff is enforced externally and cannot be "
                    "changed by the caller."
                ),
                "parameters": PolicySearchToolInput.model_json_schema(),
            },
        }
        self._tools["policy_search"] = RegisteredTool(schema, handle)

    def schemas(self) -> list[dict]:
        return [tool.schema for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def execute(self, name: str, arguments: dict) -> dict:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name].handler(arguments)
