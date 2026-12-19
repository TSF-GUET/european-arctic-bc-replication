"""Unit tests for the deterministic rule-substitution audit."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.multiagent import default_profiles  # noqa: E402
from arctic_agent.rule_substitution import (  # noqa: E402
    GroundedLLMPolicy,
    PureRulePolicy,
    build_contexts,
    default_prices,
    default_vessel,
    default_voyage,
    run_rule_substitution,
    wilson_interval,
)


class WilsonTests(unittest.TestCase):
    def test_empty_sample(self):
        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))

    def test_all_success_interval_contains_one(self):
        low, high = wilson_interval(60, 60)
        self.assertLess(low, 1.0)
        self.assertAlmostEqual(high, 1.0, places=6)
        self.assertAlmostEqual(low, 0.9398, places=3)

    def test_partial_interval_brackets_proportion(self):
        low, high = wilson_interval(5, 10)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.contexts = build_contexts(
            default_vessel(),
            default_voyage(),
            default_prices(),
            factors=__import__(
                "arctic_agent.emissions", fromlist=["BlackCarbonFactors"]
            ).BlackCarbonFactors(),
        )

    def test_grid_size_and_event_split(self):
        self.assertEqual(len(self.contexts), 12)
        events = {c.event_key for c in self.contexts}
        self.assertEqual(events, {"imo2020", "hfo2024"})

    def test_compliance_flags_follow_events(self):
        for context in self.contexts:
            expected = context.event_key == "imo2020"
            self.assertEqual(context.hfo_compliant, expected)
            self.assertGreater(len(context.evaluations), 0)

    def test_contexts_are_deterministic(self):
        again = build_contexts(
            default_vessel(),
            default_voyage(),
            default_prices(),
            factors=__import__(
                "arctic_agent.emissions", fromlist=["BlackCarbonFactors"]
            ).BlackCarbonFactors(),
        )
        self.assertEqual(
            [c.model_dump() for c in self.contexts],
            [c.model_dump() for c in again],
        )


class PolicyTests(unittest.TestCase):
    def setUp(self):
        from arctic_agent.emissions import BlackCarbonFactors

        self.context = build_contexts(
            default_vessel(),
            default_voyage(),
            default_prices(),
            BlackCarbonFactors(),
        )[0]
        self.profile = default_profiles()[0]
        self.llm = GroundedLLMPolicy()
        self.rule = PureRulePolicy()

    def test_llm_abstains_when_retrieval_fails(self):
        choice = self.llm.choose(
            self.context,
            self.profile,
            retrieval_succeeded=False,
            compliance_flag_known=False,
        )
        self.assertTrue(choice.abstained)
        self.assertIsNone(choice.selected_fuel)

    def test_llm_abstains_when_flag_unknown(self):
        choice = self.llm.choose(
            self.context,
            self.profile,
            retrieval_succeeded=True,
            compliance_flag_known=False,
        )
        self.assertTrue(choice.abstained)

    def test_llm_chooses_when_grounded(self):
        choice = self.llm.choose(
            self.context,
            self.profile,
            retrieval_succeeded=True,
            compliance_flag_known=True,
        )
        self.assertFalse(choice.abstained)
        self.assertIsNotNone(choice.selected_fuel)

    def test_rule_blocked_without_flag(self):
        choice = self.rule.choose(
            self.context, self.profile, compliance_flag_known=False
        )
        self.assertTrue(choice.blocked)
        self.assertIsNone(choice.selected_fuel)

    def test_rule_chooses_with_flag(self):
        choice = self.rule.choose(
            self.context, self.profile, compliance_flag_known=True
        )
        self.assertFalse(choice.blocked)
        self.assertIsNotNone(choice.selected_fuel)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.report = run_rule_substitution()

    def test_choice_agreement_and_interval(self):
        summary = self.report.agreement_summary
        self.assertEqual(summary.n_pairs, 60)
        self.assertEqual(summary.n_agree, 60)
        self.assertEqual(summary.agreement_rate, 1.0)
        self.assertAlmostEqual(summary.wilson_low, 0.9398, places=3)
        self.assertEqual(summary.wilson_high, 1.0)

    def test_grounding_dependence(self):
        dependence = self.report.grounding_dependence
        self.assertEqual(dependence.n_contexts, 12)
        self.assertEqual(dependence.n_rule_blocked, 12)
        self.assertEqual(dependence.dependence_rate, 1.0)

    def test_abstention_audit(self):
        audit = self.report.abstention_audit
        self.assertEqual(audit.n_retrieval_failed, 12)
        self.assertEqual(audit.n_llm_abstain, 12)
        self.assertEqual(audit.n_rule_blocked, 12)
        self.assertEqual(audit.n_force_fed_ungrounded, 12)

    def test_live_pairs_recorded_separately(self):
        self.assertEqual(self.report.live_llm_pairs, 2)
        self.assertEqual(self.report.live_llm_agreement, 1.0)


if __name__ == "__main__":
    unittest.main()
