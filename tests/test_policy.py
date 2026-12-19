"""Unit tests for policy simulation over the heterogeneous fleet."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent import (  # noqa: E402
    ScenarioConfig,
    build_fleet,
    simulate_fleet,
    simulate_vessel,
)
from arctic_agent.emissions import BlackCarbonFactors  # noqa: E402
from arctic_agent.policy import (  # noqa: E402
    GroupKey,
    _effective_fuel_price,
    _scaled_voyage,
)


def make_scenario(**overrides):
    defaults = dict(
        name="test",
        p_hsfo=450.0,
        p_vlsfo=600.0,
        p_mgo=700.0,
        scrubber_day_cost=2500.0,
    )
    defaults.update(overrides)
    return ScenarioConfig(**defaults)


class FleetBuildTests(unittest.TestCase):
    def test_fleet_size_and_groups(self):
        fleet = build_fleet(n_per_group=5, base_seed=2026)
        self.assertEqual(len(fleet), 10)
        treated = [r for r in fleet if r.group == GroupKey.TREATED]
        control = [r for r in fleet if r.group == GroupKey.CONTROL]
        self.assertEqual(len(treated), 5)
        self.assertEqual(len(control), 5)

    def test_seed_reproducibility(self):
        first = build_fleet(n_per_group=4, base_seed=2026)
        second = build_fleet(n_per_group=4, base_seed=2026)
        for a, b in zip(first, second):
            self.assertEqual(
                a.vessel.v_design, b.vessel.v_design
            )
            self.assertEqual(
                a.voyage.distance_nm, b.voyage.distance_nm
            )

    def test_different_seeds_differ(self):
        first = build_fleet(n_per_group=4, base_seed=2026)
        second = build_fleet(n_per_group=4, base_seed=7777)
        designs_a = [r.vessel.v_design for r in first]
        designs_b = [r.vessel.v_design for r in second]
        self.assertNotEqual(designs_a, designs_b)

    def test_vessel_params_are_valid(self):
        fleet = build_fleet(n_per_group=5, base_seed=2026)
        for record in fleet:
            self.assertGreaterEqual(
                record.vessel.v_max, record.vessel.v_min
            )
            self.assertGreater(record.vessel.f_design, 0)


class MechanismTests(unittest.TestCase):
    def test_no_policy_gives_zero_effect(self):
        fleet = build_fleet(n_per_group=6, base_seed=2026)
        scenario = make_scenario(
            hfo_compliant=True,
            hfo_requires_scrubber=False,
        )
        effect = simulate_fleet(fleet, scenario)
        self.assertAlmostEqual(effect.delta_sim, 0.0, places=6)

    def test_vessel_speed_change_matches_paths(self):
        fleet = build_fleet(n_per_group=3, base_seed=2026)
        scenario = make_scenario()
        sim = simulate_vessel(fleet[0], scenario)
        self.assertAlmostEqual(
            sim.speed_change, sim.post.speed - sim.pre.speed
        )

    def test_hfo_ban_excludes_hfo(self):
        fleet = build_fleet(n_per_group=6, base_seed=2026)
        scenario = make_scenario(
            hfo_compliant=False,
            hfo_requires_scrubber=True,
        )
        effect = simulate_fleet(fleet, scenario)
        for key in effect.fuel_shares_post:
            self.assertFalse(key.startswith("HSFO"))

    def test_fuel_shares_sum_to_one(self):
        fleet = build_fleet(n_per_group=6, base_seed=2026)
        effect = simulate_fleet(fleet, make_scenario())
        self.assertAlmostEqual(
            sum(effect.fuel_shares_post.values()), 1.0, places=6
        )

    def test_bc_reduction_in_valid_range(self):
        fleet = build_fleet(n_per_group=6, base_seed=2026)
        effect = simulate_fleet(fleet, make_scenario())
        self.assertGreaterEqual(effect.fleet_bc_reduction_percent, 0.0)
        self.assertLessEqual(effect.fleet_bc_reduction_percent, 100.0)

    def test_treated_speeds_are_anchored(self):
        fleet = build_fleet(n_per_group=8, base_seed=2026)
        effect = simulate_fleet(fleet, make_scenario())
        treated_change = effect.treated_post_speed - effect.treated_pre_speed
        self.assertLess(abs(treated_change), 0.5)

    def test_did_aggregation_matches_formula(self):
        fleet = build_fleet(n_per_group=8, base_seed=2026)
        effect = simulate_fleet(fleet, make_scenario())
        manual = (
            (effect.treated_post_speed - effect.treated_pre_speed)
            - (effect.control_post_speed - effect.control_pre_speed)
        )
        self.assertAlmostEqual(effect.delta_sim, manual, places=9)


class HelperTests(unittest.TestCase):
    def test_effective_price_without_tax(self):
        factors = BlackCarbonFactors()
        price = _effective_fuel_price(
            __import__("arctic_agent").FuelType.HSFO,
            450.0,
            0.0,
            factors,
        )
        self.assertAlmostEqual(price, 450.0)

    def test_effective_price_with_tax(self):
        from arctic_agent import FuelType

        factors = BlackCarbonFactors()
        hsfo = _effective_fuel_price(
            FuelType.HSFO, 450.0, 10.0, factors
        )
        vlsfo = _effective_fuel_price(
            FuelType.VLSFO, 600.0, 10.0, factors
        )
        self.assertAlmostEqual(hsfo, 450.0 + 0.56 * 10.0)
        self.assertAlmostEqual(vlsfo, 600.0 + 0.30 * 10.0)

    def test_scaled_voyage(self):
        fleet = build_fleet(n_per_group=1, base_seed=2026)
        voyage = fleet[0].voyage
        same = _scaled_voyage(voyage, 1.0)
        self.assertIs(same, voyage)
        scaled = _scaled_voyage(voyage, 1.25)
        self.assertAlmostEqual(
            scaled.freight_revenue, voyage.freight_revenue * 1.25
        )


if __name__ == "__main__":
    unittest.main()
