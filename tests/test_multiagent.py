"""Unit tests for the heterogeneous multi-agent module."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.emissions import BlackCarbonFactors  # noqa: E402
from arctic_agent.multiagent import (  # noqa: E402
    AgentProfile,
    Archetype,
    FuelPriceSet,
    _perturb_context,
    _utility,
    decide,
    default_profiles,
    evaluate_options,
    run_multiagent,
    run_seed_study,
)
from arctic_agent.schemas import FuelType, VesselParams, VoyageParams  # noqa: E402


def make_vessel() -> VesselParams:
    return VesselParams(
        name="baseline",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        dwt=60000,
        v_min=8.0,
        v_max=15.5,
    )


def make_voyage() -> VoyageParams:
    return VoyageParams(
        distance_nm=8000,
        port_days=4,
        port_canal_fee=150000,
        freight_revenue=1200000,
    )


def make_prices() -> FuelPriceSet:
    return FuelPriceSet(hsfo=450.0, vlsfo=600.0, mgo=700.0)


class ProfileTests(unittest.TestCase):
    def test_default_profiles_count_and_ids(self):
        profiles = default_profiles()
        self.assertEqual(len(profiles), 5)
        ids = {p.agent_id for p in profiles}
        self.assertEqual(
            ids,
            {"agent_tce", "agent_risk", "agent_capital", "agent_env", "agent_bc"},
        )

    def test_hard_exclusion_flags(self):
        profiles = {p.agent_id: p for p in default_profiles()}
        self.assertTrue(profiles["agent_capital"].exclude_scrubber)
        self.assertTrue(profiles["agent_env"].exclude_scrubber)
        self.assertFalse(profiles["agent_tce"].exclude_scrubber)
        self.assertFalse(profiles["agent_risk"].exclude_scrubber)
        self.assertFalse(profiles["agent_bc"].exclude_scrubber)


class OptionEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.evaluations = evaluate_options(
            make_vessel(),
            make_voyage(),
            make_prices(),
            BlackCarbonFactors(),
        )

    def test_three_options_present(self):
        fuels = {option.fuel for option in self.evaluations}
        self.assertEqual(fuels, {FuelType.HSFO, FuelType.VLSFO, FuelType.MGO})

    def test_scrubber_only_on_hsfo(self):
        for option in self.evaluations:
            self.assertEqual(
                option.requires_scrubber, option.fuel == FuelType.HSFO
            )

    def test_values_are_positive_and_speeds_bounded(self):
        vessel = make_vessel()
        for option in self.evaluations:
            self.assertGreater(option.speed, 0)
            self.assertGreater(option.tce_per_day, 0)
            self.assertGreater(option.total_bc_kg, 0)
            self.assertGreaterEqual(option.speed, vessel.v_min - 1e-6)
            self.assertLessEqual(option.speed, vessel.v_max + 1e-6)

    def test_hsfo_has_lowest_black_carbon(self):
        bc = {option.fuel: option.total_bc_kg for option in self.evaluations}
        self.assertLess(bc[FuelType.HSFO], bc[FuelType.MGO])
        self.assertLess(bc[FuelType.MGO], bc[FuelType.VLSFO])


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.evaluations = evaluate_options(
            make_vessel(), make_voyage(), make_prices(), BlackCarbonFactors()
        )

    def test_choice_by_archetype(self):
        expected = {
            Archetype.TCE_MAXIMIZER: FuelType.HSFO,
            Archetype.RISK_AVERSE: FuelType.VLSFO,
            Archetype.CAPITAL_CONSTRAINED: FuelType.VLSFO,
            Archetype.ENVIRONMENTAL: FuelType.MGO,
            Archetype.BC_FOCUSED: FuelType.HSFO,
        }
        for profile in default_profiles():
            decision = decide(profile, self.evaluations)
            self.assertEqual(
                decision.chosen_fuel, expected[profile.archetype]
            )

    def test_hard_exclusion_removes_scrubber_evidence(self):
        profiles = {p.agent_id: p for p in default_profiles()}
        for agent_id in ("agent_capital", "agent_env"):
            decision = decide(profiles[agent_id], self.evaluations)
            self.assertNotEqual(decision.chosen_fuel, FuelType.HSFO)

    def test_utility_form(self):
        profile = next(p for p in default_profiles() if p.agent_id == "agent_tce")
        hsfo = next(o for o in self.evaluations if o.fuel == FuelType.HSFO)
        # TCE maximizer: utility equals TCE because both weights are zero.
        self.assertAlmostEqual(_utility(profile, hsfo), hsfo.tce_per_day)

    def test_decide_empty_raises(self):
        with self.assertRaises(ValueError):
            decide(default_profiles()[0], [])

    def test_no_feasible_option_raises(self):
        profile = AgentProfile(
            agent_id="x",
            name="x",
            archetype=Archetype.TCE_MAXIMIZER,
            bc_weight=0.0,
            scrubber_penalty=0.0,
            exclude_scrubber=True,
            rationale="x",
        )
        only_scrubber = [o for o in self.evaluations if o.requires_scrubber]
        with self.assertRaises(ValueError):
            decide(profile, only_scrubber)


class RunTests(unittest.TestCase):
    def test_run_multiagent_shares_sum_to_one(self):
        result = run_multiagent(
            default_profiles(),
            make_vessel(),
            make_voyage(),
            prices=make_prices(),
        )
        self.assertEqual(len(result.decisions), 5)
        shares = result.summary.fuel_shares
        self.assertAlmostEqual(sum(shares.values()), 1.0)
        self.assertEqual(result.summary.n_agents, 5)

    def test_hfo_noncompliant_removes_hsfo(self):
        result = run_multiagent(
            default_profiles(),
            make_vessel(),
            make_voyage(),
            prices=make_prices(),
            hfo_compliant=False,
        )
        for decision in result.decisions:
            self.assertNotEqual(decision.chosen_fuel, FuelType.HSFO)


class PerturbationTests(unittest.TestCase):
    def test_same_seed_reproducible(self):
        import numpy as np

        vessel, voyage, prices = make_vessel(), make_voyage(), make_prices()
        rng1 = np.random.default_rng(2026)
        rng2 = np.random.default_rng(2026)
        out1 = _perturb_context(vessel, voyage, prices, rng1)
        out2 = _perturb_context(vessel, voyage, prices, rng2)
        self.assertEqual(out1[0].v_design, out2[0].v_design)
        self.assertEqual(out1[2].vlsfo, out2[2].vlsfo)

    def test_perturbed_context_still_valid(self):
        import numpy as np

        out = _perturb_context(
            make_vessel(), make_voyage(), make_prices(), np.random.default_rng(7)
        )
        p_vessel, p_voyage, p_prices = out
        self.assertGreater(p_vessel.v_max, p_vessel.v_min)
        self.assertGreater(p_voyage.distance_nm, 0)
        self.assertGreater(p_prices.hsfo, 0)


class SeedStudyTests(unittest.TestCase):
    def setUp(self):
        self.study = run_seed_study(
            default_profiles(),
            make_vessel(),
            make_voyage(),
            [2026, 2031, 2036],
            prices=make_prices(),
        )

    def test_per_seed_count(self):
        self.assertEqual(len(self.study.per_seed), 3)
        self.assertEqual(self.study.seeds, [2026, 2031, 2036])

    def test_hard_constraint_agents_fully_robust(self):
        robust_agents = {"agent_capital", "agent_env", "agent_bc"}
        for item in self.study.stability:
            if item.agent_id in robust_agents:
                self.assertEqual(item.robustness, 1.0)
            self.assertGreaterEqual(item.robustness, 0.0)
            self.assertLessEqual(item.robustness, 1.0)

    def test_share_means_sum_to_one(self):
        means = self.study.population_fuel_share_mean
        self.assertAlmostEqual(sum(means.values()), 1.0, places=6)

    def test_cross_seed_summaries_present(self):
        for agent_id in ("agent_tce", "agent_env"):
            summary = self.study.cross_seed[agent_id]
            self.assertGreater(summary.speed_mean, 0)
            self.assertGreaterEqual(summary.speed_std, 0.0)


if __name__ == "__main__":
    unittest.main()
