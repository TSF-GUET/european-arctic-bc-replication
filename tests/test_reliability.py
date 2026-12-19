"""Tests for the repeated-run reliability audit."""

from __future__ import annotations

import unittest

from arctic_agent.agent.models import AgentRunResult, ToolExecution
from arctic_agent.reliability import (
    OfflineChoiceRunner,
    is_constant,
    outcome_from_result,
    reference_options,
    run_reliability,
    wilson_interval,
)


class WilsonIntervalTests(unittest.TestCase):
    def test_all_successes(self):
        low, high = wilson_interval(10, 10)
        self.assertAlmostEqual(low, 0.7224, places=3)
        self.assertEqual(high, 1.0)

    def test_partial(self):
        low, high = wilson_interval(8, 10)
        self.assertTrue(0.0 < low < high < 1.0)
        self.assertAlmostEqual((low + high) / 2, 0.717, places=2)

    def test_zero_sample(self):
        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))


class IsConstantTests(unittest.TestCase):
    def test_constant(self):
        self.assertTrue(is_constant([12.7, 12.7, 12.7]))

    def test_varying(self):
        self.assertFalse(is_constant([12.7, 13.1, 12.2]))


class OfflineRunnerTests(unittest.TestCase):
    def test_invalid_flip_prob(self):
        with self.assertRaises(ValueError):
            OfflineChoiceRunner(flip_prob=1.2)

    def test_greedy_is_fully_deterministic(self):
        report = run_reliability(
            OfflineChoiceRunner(flip_prob=0.0, seed=7), "event1", 10, 0.0
        )
        self.assertEqual(report.agreement_rate, 1.0)
        self.assertEqual(report.modal_fuel, "HSFO")
        self.assertTrue(report.deterministic)
        self.assertEqual(report.speed.std, 0.0)
        self.assertEqual(report.bc_kg.std, 0.0)

    def test_stochastic_event1_varies(self):
        report = run_reliability(
            OfflineChoiceRunner(flip_prob=1.0, seed=7), "event1", 12, 1.0
        )
        self.assertFalse(report.deterministic)
        self.assertTrue(report.agreement_rate < 1.0)
        self.assertTrue(report.total_cost.std > 0.0)

    def test_event2_recommends_vlsfo(self):
        report = run_reliability(
            OfflineChoiceRunner(flip_prob=0.0), "event2", 6, 0.0
        )
        self.assertEqual(report.modal_fuel, "VLSFO")
        self.assertTrue(report.deterministic)

    def test_options_compliance_flags(self):
        e1 = {o["fuel"]: o["compliant"] for o in reference_options("event1")}
        e2 = {o["fuel"]: o["compliant"] for o in reference_options("event2")}
        self.assertTrue(e1["HSFO"])
        self.assertFalse(e2["HSFO"])
        self.assertTrue(e1["VLSFO"] and e2["MGO"])


class OutcomeExtractionTests(unittest.TestCase):
    def _result(self) -> AgentRunResult:
        return AgentRunResult(
            event_key="imo2020",
            cutoff_year=2019,
            final_answer="decision",
            iterations=4,
            executions=[
                ToolExecution("c1", "policy_search", {}, result={"evidence": []}),
                ToolExecution(
                    "c2",
                    "optimize_speed",
                    {},
                    result={
                        "optimal_speed": 12.7,
                        "optimal_tce_per_day": 23499.0,
                    },
                ),
                ToolExecution(
                    "c3",
                    "compare_fuels",
                    {},
                    result={
                        "recommended_fuel": "HSFO",
                        "recommended_total_cost": 330196.0,
                    },
                ),
                ToolExecution(
                    "c4",
                    "black_carbon",
                    {},
                    result={"candidate": {"total_bc_kg": 73.8}},
                ),
            ],
        )

    def test_outcome_from_result(self):
        outcome = outcome_from_result(self._result(), 2, "event1")
        self.assertEqual(outcome.event, "event1")
        self.assertEqual(outcome.run_id, 2)
        self.assertEqual(outcome.final_fuel, "HSFO")
        self.assertEqual(outcome.speed, 12.7)
        self.assertTrue(outcome.grounded)
        self.assertTrue(outcome.all_succeeded)


class RunReliabilityTests(unittest.TestCase):
    def test_run_ids_and_count(self):
        report = run_reliability(
            OfflineChoiceRunner(flip_prob=0.0), "event1", 5, 0.0
        )
        self.assertEqual(report.n_runs, 5)
        self.assertEqual(report.iteration_values, [4] * 5)
        self.assertEqual(report.tool_sequence_agreement, 1.0)

    def test_offline_is_not_grounded(self):
        report = run_reliability(
            OfflineChoiceRunner(flip_prob=0.0), "event2", 4, 0.0
        )
        self.assertEqual(report.grounding_rate, 0.0)
        self.assertEqual(report.all_succeeded_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
