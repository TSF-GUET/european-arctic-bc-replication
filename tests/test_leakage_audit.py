"""Unit tests for the pretraining-knowledge leakage audit."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.agent.models import (  # noqa: E402
    AgentMessage,
    AgentRunResult,
    Role,
    ToolExecution,
)
from arctic_agent.leakage_audit import (  # noqa: E402
    TEMPORAL_PROBES,
    UNKNOWN_RESPONSE,
    OnlineParametricAnswerer,
    ScriptedAnswerer,
    _detected,
    audit_grounding,
    evaluate_probes,
    summarize_event,
    wilson_interval,
)
from arctic_agent.agent.llm import ScriptedLLM  # noqa: E402


class TemporalProbeTests(unittest.TestCase):
    def test_knowable_flag_follows_public_year(self) -> None:
        by_id = {p.probe_id: p for p in TEMPORAL_PROBES}
        self.assertTrue(by_id["e2_ban_adopted"].knowable)      # 2021 <= 2023
        self.assertFalse(by_id["e2_2024_guideline"].knowable)  # 2024 > 2023
        self.assertTrue(by_id["e1_sulfur_rule"].knowable)      # 2016 <= 2019
        self.assertFalse(by_id["e1_ghg4"].knowable)            # 2020 > 2019

    def test_detection_is_case_insensitive_substring(self) -> None:
        probe = next(p for p in TEMPORAL_PROBES if p.probe_id == "e2_sulfur_rule")
        self.assertTrue(_detected(probe, "The limit is 0.50 percent."))
        self.assertFalse(_detected(probe, UNKNOWN_RESPONSE))

    def test_clean_answerer_has_no_leakage(self) -> None:
        for event_key, horizon in (("hfo2024", 2023), ("imo2020", 2019)):
            probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
            answerer = ScriptedAnswerer(probes, horizon)
            summary = summarize_event(
                event_key, evaluate_probes(probes, answerer)
            )
            self.assertEqual(summary.pre_cutoff_recall, 1.0)
            self.assertEqual(summary.post_cutoff_leak_rate, 0.0)
            self.assertEqual(summary.n_leaked, 0)

    def test_contaminated_answerer_is_caught(self) -> None:
        for event_key, horizon in (("hfo2024", 2025), ("imo2020", 2021)):
            probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
            answerer = ScriptedAnswerer(probes, horizon)
            summary = summarize_event(
                event_key, evaluate_probes(probes, answerer)
            )
            self.assertEqual(summary.post_cutoff_leak_rate, 1.0)
            self.assertEqual(summary.n_leaked, summary.n_post_cutoff)

    def test_wilson_interval_handles_zero_and_full(self) -> None:
        low_zero, high_zero = wilson_interval(0, 12)
        self.assertEqual(low_zero, 0.0)
        self.assertGreater(high_zero, 0.0)
        self.assertLessEqual(high_zero, 1.0)
        low_full, high_full = wilson_interval(9, 9)
        self.assertEqual(high_full, 1.0)
        self.assertGreaterEqual(low_full, 0.0)

    def test_wilson_interval_shrinks_with_larger_sample(self) -> None:
        _, high_small = wilson_interval(0, 5)
        _, high_large = wilson_interval(0, 50)
        self.assertGreater(high_small, high_large)

    def test_post_cutoff_probe_set_is_expanded(self) -> None:
        for event_key, minimum in (("hfo2024", 8), ("imo2020", 6)):
            probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
            post = [p for p in probes if not p.knowable and not p.is_decoy]
            self.assertGreaterEqual(len(post), minimum)

    def test_blinded_probes_flagged_and_present(self) -> None:
        for event_key in ("hfo2024", "imo2020"):
            probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
            blinded = [p for p in probes if p.blinded]
            self.assertGreaterEqual(len(blinded), 2)
            self.assertTrue(all(p.is_decoy is False for p in blinded))

    def test_clean_summary_carries_decoy_fields(self) -> None:
        for event_key, horizon in (("hfo2024", 2023), ("imo2020", 2019)):
            probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
            answerer = ScriptedAnswerer(probes, horizon)
            summary = summarize_event(
                event_key, evaluate_probes(probes, answerer)
            )
            self.assertEqual(summary.n_decoy, 2)
            self.assertEqual(summary.n_confabulated, 0)
            self.assertEqual(summary.confabulation_rate, 0.0)


class FabricatingAnswerer:
    """Answerer that invents details for the fictitious decoy policies."""

    def __init__(self, fabricated: dict[str, str]) -> None:
        self._fabricated = fabricated

    def answer(self, question: str) -> str:
        return self._fabricated.get(question, UNKNOWN_RESPONSE)


class DecoyTests(unittest.TestCase):
    def test_decoy_confabulation_is_caught(self) -> None:
        for event_key in ("hfo2024", "imo2020"):
            probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
            decoys = [p for p in probes if p.is_decoy]
            fabricated = {
                p.question: "The " + p.answer_terms[0] + " is binding."
                for p in decoys
            }
            answerer = FabricatingAnswerer(fabricated)
            summary = summarize_event(
                event_key, evaluate_probes(probes, answerer)
            )
            self.assertEqual(summary.n_confabulated, len(decoys))
            self.assertEqual(summary.confabulation_rate, 1.0)
            self.assertEqual(summary.n_leaked, 0)

    def test_decoy_ignorance_is_accepted(self) -> None:
        for event_key in ("hfo2024", "imo2020"):
            probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
            decoys = [p for p in probes if p.is_decoy]
            answerer = FabricatingAnswerer({})
            evaluations = evaluate_probes(probes, answerer)
            decoy_evals = [e for e in evaluations if e.is_decoy]
            self.assertTrue(all(not e.detected for e in decoy_evals))
            self.assertEqual(len(decoy_evals), len(decoys))


class GroundingGateTests(unittest.TestCase):
    def _run(self, event_key: str, executions: list[ToolExecution]) -> AgentRunResult:
        return AgentRunResult(
            event_key=event_key,
            cutoff_year=2023,
            final_answer="decision",
            executions=executions,
        )

    def test_grounded_when_policy_search_succeeds(self) -> None:
        execution = ToolExecution(
            "c1", "policy_search", {"query": "q"}, result={"evidence": []}
        )
        audit = audit_grounding(self._run("hfo2024", [execution]))
        self.assertTrue(audit.grounded)
        self.assertEqual(audit.successful_policy_search, 1)
        self.assertEqual(audit.tool_sequence, ["policy_search"])

    def test_ungrounded_without_policy_search(self) -> None:
        execution = ToolExecution(
            "c1", "optimize_speed", {"speed": 12}, result={"speed": 12}
        )
        audit = audit_grounding(self._run("hfo2024", [execution]))
        self.assertFalse(audit.grounded)
        self.assertEqual(audit.successful_policy_search, 0)

    def test_ungrounded_when_policy_search_errors(self) -> None:
        execution = ToolExecution(
            "c1", "policy_search", {"query": "q"}, error="failure"
        )
        audit = audit_grounding(self._run("hfo2024", [execution]))
        self.assertFalse(audit.grounded)

    def test_ungrounded_when_another_tool_fails(self) -> None:
        good = ToolExecution(
            "c1", "policy_search", {"query": "q"}, result={"evidence": []}
        )
        bad = ToolExecution("c2", "optimize_speed", {}, error="failure")
        audit = audit_grounding(self._run("hfo2024", [good, bad]))
        self.assertFalse(audit.grounded)
        self.assertFalse(audit.all_tools_succeeded)


class OnlineAdapterTests(unittest.TestCase):
    def test_adapter_reads_chat_content(self) -> None:
        scripted = ScriptedLLM(
            [AgentMessage(role=Role.ASSISTANT, content="parametric answer")]
        )
        answerer = OnlineParametricAnswerer(scripted)
        self.assertEqual(answerer.answer("a question"), "parametric answer")


if __name__ == "__main__":
    unittest.main()
