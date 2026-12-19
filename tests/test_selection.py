"""Unit tests for the structural fleet selection model."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from arctic_agent.emissions import BlackCarbonFactors  # noqa: E402
from arctic_agent.policy import GroupKey  # noqa: E402
from arctic_agent.selection import (  # noqa: E402
    DEFAULT_TYPE_PROFILES,
    _build_record,
    _logit_shares,
    _type_scrubber_cost,
    simulate_selection,
)


def make_scenario(**overrides):
    from arctic_agent import ScenarioConfig

    defaults = dict(
        name="sulfur_cap",
        p_hsfo=450.0,
        p_vlsfo=600.0,
        p_mgo=700.0,
        scrubber_day_cost=2500.0,
        hfo_compliant=True,
        hfo_requires_scrubber=True,
    )
    defaults.update(overrides)
    return ScenarioConfig(**defaults)


class TypeProfileTests(unittest.TestCase):
    def test_default_pool_size(self):
        self.assertEqual(len(DEFAULT_TYPE_PROFILES), 4)

    def test_build_record_uses_group_voyage(self):
        profile = DEFAULT_TYPE_PROFILES[0]
        vessel, voyage = _build_record(profile, GroupKey.TREATED)
        self.assertEqual(vessel.v_design, profile.v_design)
        self.assertEqual(voyage.distance_nm, 2500.0)
        _, control_voyage = _build_record(profile, GroupKey.CONTROL)
        self.assertEqual(control_voyage.distance_nm, 8500.0)


class LogitShareTests(unittest.TestCase):
    def test_shares_sum_to_one(self):
        shares = _logit_shares(np.array([100.0, 200.0, 300.0]), 0.001)
        self.assertAlmostEqual(float(shares.sum()), 1.0)
        self.assertTrue(np.all(shares >= 0.0))

    def test_translation_invariance(self):
        base = _logit_shares(np.array([100.0, 200.0, 300.0]), 0.001)
        shifted = _logit_shares(np.array([350.0, 450.0, 550.0]), 0.001)
        np.testing.assert_allclose(base, shifted, atol=1e-12)

    def test_higher_profit_wins_larger_share(self):
        shares = _logit_shares(np.array([100.0, 500.0]), 0.002)
        self.assertGreater(shares[1], shares[0])


class ScrubberCostTests(unittest.TestCase):
    def test_scaling_around_reference(self):
        scenario = make_scenario()
        reference = next(
            p for p in DEFAULT_TYPE_PROFILES if p.f_design == 30.0
        )
        self.assertAlmostEqual(
            _type_scrubber_cost(scenario, reference), 2500.0
        )
        large = next(
            p for p in DEFAULT_TYPE_PROFILES if p.type_name == "fast_bulk"
        )
        self.assertGreater(_type_scrubber_cost(scenario, large), 2500.0)
        small = next(
            p for p in DEFAULT_TYPE_PROFILES if p.type_name == "slow_feeder"
        )
        self.assertLess(_type_scrubber_cost(scenario, small), 2500.0)


class SelectionSimulationTests(unittest.TestCase):
    def test_shares_normalized(self):
        result = simulate_selection(make_scenario())
        for decomposition in (result.treated, result.control):
            self.assertAlmostEqual(
                sum(decomposition.pre_shares), 1.0, places=10
            )
            self.assertAlmostEqual(
                sum(decomposition.post_shares), 1.0, places=10
            )

    def test_components_add_up(self):
        result = simulate_selection(make_scenario())
        for decomposition in (result.treated, result.control):
            reconstructed = (
                decomposition.within_effect
                + decomposition.composition_effect
                + decomposition.interaction_effect
            )
            self.assertAlmostEqual(
                reconstructed, decomposition.total_change, places=9
            )
        did_reconstructed = (
            result.delta_sim_within
            + result.delta_sim_composition
            + result.delta_sim_interaction
        )
        self.assertAlmostEqual(
            did_reconstructed, result.delta_sim_total, places=9
        )

    def test_deterministic_repeat(self):
        first = simulate_selection(make_scenario())
        second = simulate_selection(make_scenario())
        self.assertAlmostEqual(
            first.delta_sim_total, second.delta_sim_total, places=12
        )


if __name__ == "__main__":
    unittest.main()
