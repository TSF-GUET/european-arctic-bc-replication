"""Unit tests for the deterministic validation gate."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.gate import GateConfig, evaluate_gate  # noqa: E402


class GateTests(unittest.TestCase):
    def test_passes_within_tolerance(self):
        r = evaluate_gate(
            observed=1.0,
            observed_se=0.2,
            simulated=1.1,
            config=GateConfig(tolerance=1.0),
        )
        # A difference of 0.1 over a scale of 0.2 gives 0.5 standard errors.
        self.assertTrue(r.passed)
        self.assertAlmostEqual(r.standardized_discrepancy, 0.5)

    def test_blocks_beyond_tolerance(self):
        r = evaluate_gate(
            observed=1.0,
            observed_se=0.2,
            simulated=1.5,
            config=GateConfig(tolerance=1.0),
        )
        self.assertFalse(r.passed)
        self.assertAlmostEqual(r.standardized_discrepancy, 2.5)

    def test_missing_simulation_blocks(self):
        r = evaluate_gate(
            observed=1.0,
            observed_se=0.2,
            simulated=None,
            config=GateConfig(tolerance=1.0),
        )
        self.assertFalse(r.passed)
        self.assertIsNone(r.standardized_discrepancy)

    def test_invalid_standard_error_raises(self):
        with self.assertRaises(ValueError):
            evaluate_gate(
                observed=1.0,
                observed_se=0.0,
                simulated=1.1,
                config=GateConfig(),
            )

    def test_absolute_effect_scaling(self):
        r = evaluate_gate(
            observed=1.0,
            observed_se=None,
            simulated=1.2,
            config=GateConfig(
                tolerance=0.5, scale_with_standard_error=False
            ),
        )
        # A difference of 0.2 over a scale of 1.0 gives 0.2.
        self.assertTrue(r.passed)
        self.assertAlmostEqual(r.standardized_discrepancy, 0.2)


if __name__ == "__main__":
    unittest.main()
