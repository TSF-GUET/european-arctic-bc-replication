"""Unit tests for the joint emission-factor propagation."""

from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent import VesselParams, VoyageParams  # noqa: E402
from arctic_agent.ef_propagation import run_ef_propagation  # noqa: E402

FIXED_SPEED = 12.705


def reference_parts():
    vessel = VesselParams(
        name="Reference Handymax", v_design=14.5, f_design=30.0,
        f_aux=1.2, dwt=60000.0, v_min=8.0, v_max=15.0,
        ice_speed_cap=None,
    )
    voyage = VoyageParams(
        distance_nm=8000.0, port_days=4.0, port_canal_fee=150000.0,
        freight_revenue=1200000.0,
    )
    return vessel, voyage


class EFPropagationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        vessel, voyage = reference_parts()
        cls.result = run_ef_propagation(vessel, voyage, FIXED_SPEED)
        cls.freq = {
            d.decision: d.frequency for d in cls.result.decision_frequencies
        }

    def test_config_and_counts(self) -> None:
        self.assertEqual(self.result.seed, 20261202)
        self.assertEqual(self.result.n_draws, 2000)
        self.assertEqual(len(self.result.bc_quantiles), 3)
        self.assertEqual(len(self.result.reduction_quantiles), 2)
        self.assertEqual(len(self.result.decision_frequencies), 3)

    def test_decision_frequencies_match_quantiles(self) -> None:
        self.assertEqual(self.freq["scrubber_reduces_bc"], 1.0)
        self.assertGreaterEqual(self.freq["vlsfo_reduces_bc"], 0.9)
        self.assertLess(self.freq["vlsfo_reduces_bc"], 1.0)
        self.assertGreaterEqual(self.freq["scrubbed_below_vlsfo"], 0.9)
        self.assertLess(self.freq["scrubbed_below_vlsfo"], 1.0)
        for value in self.freq.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_quantile_ordering_and_positive_mass(self) -> None:
        for item in self.result.bc_quantiles:
            self.assertLessEqual(item.p5, item.p50)
            self.assertLessEqual(item.p50, item.p95)
            self.assertGreater(item.p5, 0.0)
        for item in self.result.reduction_quantiles:
            self.assertLessEqual(item.p5, item.p50)
            self.assertLessEqual(item.p50, item.p95)

    def test_deterministic_under_same_seed(self) -> None:
        vessel, voyage = reference_parts()
        first = run_ef_propagation(
            vessel, voyage, FIXED_SPEED, n_draws=200, seed=7
        ).model_dump()
        second = run_ef_propagation(
            vessel, voyage, FIXED_SPEED, n_draws=200, seed=7
        ).model_dump()
        self.assertEqual(first, second)

    def test_runs_with_alternate_seed(self) -> None:
        vessel, voyage = reference_parts()
        other = run_ef_propagation(
            vessel, voyage, FIXED_SPEED, n_draws=200, seed=11
        )
        self.assertEqual(other.n_draws, 200)


if __name__ == "__main__":
    unittest.main()
