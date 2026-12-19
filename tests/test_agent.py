"""Unit tests for the unified decision agent (standard-library unittest)."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.agent import (  # noqa: E402
    AgentConfig,
    DecisionAgent,
    FrozenError,
    LLMConfig,
    Role,
    ScriptedLLM,
    ToolCall,
    ToolRuntime,
)
from arctic_agent.agent.models import AgentMessage  # noqa: E402
from arctic_agent.rag import (  # noqa: E402
    DocType,
    Region,
    RetrievalResult,
    RetrievedChunk,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _vessel_args():
    return {
        "name": "Test Handymax",
        "v_design": 14.5,
        "f_design": 30.0,
        "f_aux": 1.2,
        "dwt": 60000.0,
        "v_min": 8.0,
        "v_max": 15.0,
        "ice_speed_cap": None,
    }


def _voyage_args():
    return {
        "distance_nm": 8000.0,
        "port_days": 4.0,
        "port_canal_fee": 150000.0,
        "freight_revenue": 1200000.0,
    }


def _market_args():
    return {"fuel_price": 600.0, "daily_charter_rate": 18000.0}


def _tool_message(call_id, name, arguments):
    return AgentMessage(
        role=Role.ASSISTANT,
        content=None,
        tool_calls=[ToolCall(call_id, name, json.dumps(arguments))],
    )


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, as_of_year, regions=None, doc_types=None,
                 limit=5):
        self.calls.append({"query": query, "as_of_year": as_of_year})
        chunk = RetrievedChunk(
            point_id=1,
            doc_id="mepc329",
            text="Use and carriage of HFO is prohibited with exemptions.",
            score=0.748,
            doc_title="MEPC.329",
            source="mepc329_hfo_ban.md",
            section_path="Core prohibition / Use and carriage of HFO",
            doc_type=DocType.REGULATION,
            region=Region.ARCTIC,
            effective_year=2024,
            effective_date=None,
        )
        return RetrievalResult(
            query=query,
            as_of_year=as_of_year,
            regions=regions,
            doc_types=doc_types,
            limit=limit,
            hits=[chunk],
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ConfigTests(unittest.TestCase):
    def test_event_presets(self):
        self.assertEqual(AgentConfig.for_event1().cutoff_year, 2019)
        self.assertEqual(AgentConfig.for_event2().cutoff_year, 2023)

    def test_freeze_blocks_mutation(self):
        config = AgentConfig.for_event1()
        config.freeze()
        with self.assertRaises(FrozenError):
            config.cutoff_year = 2030

    def test_freeze_propagates_to_llm(self):
        config = AgentConfig.for_event1()
        config.freeze()
        with self.assertRaises(FrozenError):
            config.llm.temperature = 0.9


# ---------------------------------------------------------------------------
# Tool runtime
# ---------------------------------------------------------------------------

class ToolRuntimeTests(unittest.TestCase):
    def test_solver_tools_registered(self):
        runtime = ToolRuntime()
        self.assertEqual(
            set(runtime.names()),
            {
                "optimize_speed",
                "calculate_tce",
                "compare_fuels",
                "black_carbon",
                "resistance_power",
            },
        )

    def test_rag_tool_registered_with_retriever(self):
        runtime = ToolRuntime(FakeRetriever(), cutoff_year=2023)
        self.assertIn("policy_search", runtime.names())

    def test_unknown_tool_raises(self):
        with self.assertRaises(KeyError):
            ToolRuntime().execute("does_not_exist", {})

    def test_optimize_speed_executes(self):
        runtime = ToolRuntime()
        result = runtime.execute(
            "optimize_speed",
            {
                "vessel": _vessel_args(),
                "voyage": _voyage_args(),
                "market": _market_args(),
            },
        )
        self.assertIn("optimal_speed", result)
        self.assertTrue(8.0 <= result["optimal_speed"] <= 15.0)

    def test_policy_search_forces_cutoff(self):
        retriever = FakeRetriever()
        runtime = ToolRuntime(retriever, cutoff_year=2023)
        result = runtime.execute("policy_search", {"query": "HFO ban?"})
        self.assertEqual(result["cutoff_year"], 2023)
        self.assertEqual(retriever.calls[0]["as_of_year"], 2023)
        self.assertEqual(result["evidence"][0]["doc_id"], "mepc329")


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

class AgentLoopTests(unittest.TestCase):
    def _runtime(self):
        return ToolRuntime(FakeRetriever(), cutoff_year=2019)

    def test_immediate_final_answer(self):
        llm = ScriptedLLM(
            [AgentMessage(role=Role.ASSISTANT, content="No action needed.")]
        )
        agent = DecisionAgent(AgentConfig.for_event1(), llm, self._runtime())
        result = agent.run("A simple question.")
        self.assertEqual(result.final_answer, "No action needed.")
        self.assertEqual(result.iterations, 1)
        self.assertEqual(len(result.executions), 0)

    def test_multi_tool_loop(self):
        responses = [
            _tool_message("c1", "policy_search", {"query": "HFO ban?"}),
            _tool_message(
                "c2",
                "optimize_speed",
                {
                    "vessel": _vessel_args(),
                    "voyage": _voyage_args(),
                    "market": _market_args(),
                },
            ),
            AgentMessage(
                role=Role.ASSISTANT,
                content="Choose VLSFO and sail at the optimal speed.",
            ),
        ]
        llm = ScriptedLLM(responses)
        agent = DecisionAgent(AgentConfig.for_event1(), llm, self._runtime())
        result = agent.run("Advise on compliance.")
        self.assertEqual(result.iterations, 3)
        self.assertEqual(result.tool_names, ["policy_search", "optimize_speed"])
        self.assertTrue(result.all_tools_succeeded)
        self.assertIn("VLSFO", result.final_answer)

    def test_tool_validation_error_is_captured(self):
        responses = [
            _tool_message("c1", "optimize_speed", {"vessel": {}}),
            AgentMessage(role=Role.ASSISTANT, content="I will reconsider."),
        ]
        llm = ScriptedLLM(responses)
        agent = DecisionAgent(AgentConfig.for_event1(), llm, self._runtime())
        result = agent.run("Advise.")
        self.assertFalse(result.all_tools_succeeded)
        self.assertIsNotNone(result.executions[0].error)

    def test_non_convergence_raises(self):
        config = AgentConfig.for_event1()
        config.max_iterations = 2
        looping = _tool_message("c1", "policy_search", {"query": "x"})
        llm = ScriptedLLM([looping, looping, looping])
        agent = DecisionAgent(config, llm, self._runtime())
        with self.assertRaises(RuntimeError):
            agent.run("Looping task.")


if __name__ == "__main__":
    unittest.main()
