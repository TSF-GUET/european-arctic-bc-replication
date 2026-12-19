"""End-to-end demonstration of the unified decision agent.

The demo runs fully offline with a deterministic ``ScriptedLLM`` and a small
in-memory retriever, so no API key is required. It shows the intended workflow
for both events: the agent grounds the rule with policy_search, obtains the
optimal speed from the deterministic solver, and returns a single auditable
decision. The event-1 configuration is then frozen before the event-2
zero-shot run, mirroring the W9 calibration discipline.

For a real run, replace ``ScriptedLLM`` with ``LLMClient(config.llm)`` and
supply a real ``PolicyRetriever``; nothing else changes.

Run:
    python agent_demo.py
"""

from __future__ import annotations

import json
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from arctic_agent.agent import (  # noqa: E402
    AgentConfig,
    AgentMessage,
    DecisionAgent,
    Role,
    ScriptedLLM,
    ToolCall,
    ToolRuntime,
)
from arctic_agent.rag import (  # noqa: E402
    DocType,
    Region,
    RetrievalResult,
    RetrievedChunk,
)


class DemoRetriever:
    """In-memory retriever returning a fixed policy evidence record."""

    def __init__(self):
        self.calls = []

    def retrieve(self, query, as_of_year, regions=None, doc_types=None,
                 limit=5):
        self.calls.append(as_of_year)
        return RetrievalResult(
            query=query,
            as_of_year=as_of_year,
            regions=regions,
            doc_types=doc_types,
            limit=limit,
            hits=[
                RetrievedChunk(
                    point_id=1,
                    doc_id="mepc280",
                    text="The 0.50% global sulfur limit requires compliant fuel.",
                    score=0.64,
                    doc_title="MEPC.280",
                    source="mepc280.md",
                    section_path="Scope / The 0.50% global limit",
                    doc_type=DocType.REGULATION,
                    region=Region.GLOBAL,
                    effective_year=2020,
                    effective_date=None,
                )
            ],
        )


def _tool_call(call_id, name, arguments):
    return AgentMessage(
        role=Role.ASSISTANT,
        content=None,
        tool_calls=[ToolCall(call_id, name, json.dumps(arguments))],
    )


def _scripted_llm():
    vessel = {
        "name": "Demo Handymax",
        "v_design": 14.5,
        "f_design": 30.0,
        "f_aux": 1.2,
        "dwt": 60000.0,
        "v_min": 8.0,
        "v_max": 15.0,
        "ice_speed_cap": None,
    }
    voyage = {
        "distance_nm": 8000.0,
        "port_days": 4.0,
        "port_canal_fee": 150000.0,
        "freight_revenue": 1200000.0,
    }
    market = {"fuel_price": 600.0, "daily_charter_rate": 18000.0}
    return ScriptedLLM(
        [
            _tool_call("c1", "policy_search", {"query": "What fuel is allowed?"}),
            _tool_call(
                "c2",
                "optimize_speed",
                {"vessel": vessel, "voyage": voyage, "market": market},
            ),
            AgentMessage(
                role=Role.ASSISTANT,
                content=(
                    "Decision: use a compliant low-sulfur fuel and sail at the "
                    "TCE-maximizing speed reported by the solver."
                ),
            ),
        ]
    )


def _print_run(title, result):
    print("=" * 70)
    print(title)
    print("=" * 70)
    print(f"Information cutoff : {result.cutoff_year}")
    print(f"Tools called       : {' -> '.join(result.tool_names)}")
    print(f"Iterations         : {result.iterations}")
    print(f"All tools succeeded: {result.all_tools_succeeded}")
    print(f"Final decision     : {result.final_answer}")
    print()


def main():
    retriever = DemoRetriever()

    # Event 1: calibration run.
    config1 = AgentConfig.for_event1()
    runtime1 = ToolRuntime(retriever, cutoff_year=config1.cutoff_year)
    agent1 = DecisionAgent(config1, _scripted_llm(), runtime1)
    result1 = agent1.run("Advise the vessel on fuel compliance and speed.")
    _print_run("EVENT 1 - IMO 2020 calibration (cutoff 2019)", result1)

    # Freeze after calibration; the event-2 run must not mutate this setup.
    config1.freeze()
    print("Event-1 configuration frozen (W9).")
    print()

    # Event 2: zero-shot run with its own information boundary.
    config2 = AgentConfig.for_event2()
    runtime2 = ToolRuntime(retriever, cutoff_year=config2.cutoff_year)
    agent2 = DecisionAgent(config2, _scripted_llm(), runtime2)
    result2 = agent2.run("Advise the vessel under the HFO ban.")
    _print_run("EVENT 2 - HFO 2024 zero-shot validation (cutoff 2023)", result2)

    print("Retriever cutoffs observed:", retriever.calls)


if __name__ == "__main__":
    main()
