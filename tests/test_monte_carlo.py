"""Unit tests for the Monte Carlo causal-pipeline validation module."""

from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.monte_carlo import (  # noqa: E402
    SCENARIOS,
    run_monte_carlo,
)

N_REP = 20
SEED = 20261202
_REPORT = None


def setUpModule() -> None:
    global _REPORT
    _REPORT = run_monte_carlo(n_replicates=N_REP, seed=SEED)


def _by_name() -> dict:
    return {s.scenario: s for s in _REPORT.scenarios}


class ReportStructureTests(unittest.TestCase):
    def test_metadata_and_scenario_count(self) -> None:
        self.assertEqual(_REPORT.seed, SEED)
        self.assertEqual(_REPORT.n_replicates, N_REP)
        self.assertEqual(len(_REPORT.scenarios), 5)
        self.assertEqual(len(_REPORT.scenarios), len(SCENARIOS))

    def test_every_scenario_present_with_replicates(self) -> None:
        table = _by_name()
        for name, *_ in SCENARIOS:
            self.assertIn(name, table)
            self.assertEqual(table[name].n_replicates, N_REP)
            self.assertTrue(table[name].description)

    def test_rmse_dominates_bias(self) -> None:
        for s in _REPORT.scenarios:
            self.assertGreaterEqual(s.rmse, abs(s.bias) - 1e-9)
            self.assertGreater(s.sd_estimate, 0.0)
            self.assertGreater(s.mean_se, 0.0)


class CorrectSpecificationTests(unittest.TestCase):
    def test_nonzero_effect_unbiased_and_powerful(self) -> None:
        s = _by_name()["correct_nonzero_effect"]
        self.assertEqual(s.true_att, 2.0)
        self.assertLess(abs(s.bias), 0.15)
        self.assertGreater(s.coverage_95, 0.75)
        self.assertGreater(s.rejection_rate, 0.75)
        self.assertIsNone(s.diagnostic_detection_rate)
        self.assertGreater(s.se_calibration_ratio, 0.5)

    def test_zero_effect_empirical_size_calibrated(self) -> None:
        s = _by_name()["zero_effect_test_size"]
        self.assertEqual(s.true_att, 0.0)
        self.assertLess(abs(s.bias), 0.15)
        self.assertLess(s.rejection_rate, 0.30)
        self.assertGreater(s.coverage_95, 0.75)


class MisspecificationTests(unittest.TestCase):
    def test_differential_trend_biased_and_detected(self) -> None:
        s = _by_name()["differential_trend_misspecification"]
        self.assertGreater(s.bias, 1.0)
        self.assertLess(s.coverage_95, 0.25)
        self.assertGreater(s.rejection_rate, 0.75)
        self.assertIsNotNone(s.diagnostic_detection_rate)
        self.assertGreater(s.diagnostic_detection_rate, 0.75)

    def test_wrong_policy_date_no_systematic_effect(self) -> None:
        s = _by_name()["wrong_policy_date"]
        self.assertEqual(s.true_att, 0.0)
        self.assertLess(abs(s.bias), 0.30)
        self.assertLess(s.rejection_rate, 0.35)

    def test_wrong_treated_group_no_systematic_effect(self) -> None:
        s = _by_name()["wrong_treated_group"]
        self.assertEqual(s.true_att, 0.0)
        self.assertLess(abs(s.bias), 0.30)
        self.assertLess(s.rejection_rate, 0.35)


class DeterminismTests(unittest.TestCase):
    def test_same_seed_reproduces_identical_report(self) -> None:
        first = run_monte_carlo(n_replicates=8, seed=555).model_dump()
        second = run_monte_carlo(n_replicates=8, seed=555).model_dump()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
