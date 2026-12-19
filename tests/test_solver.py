"""Unit tests for the deterministic solver (standard-library unittest)."""

from __future__ import annotations

import pathlib
import sys
import unittest

# Make the package importable regardless of the working directory.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent import (  # noqa: E402
    FuelOption,
    FuelType,
    MarketParams,
    VesselParams,
    VoyageParams,
    compare_fuels,
    design_shaft_power,
    main_engine_daily_fuel,
    optimize_speed,
    resistance_and_power,
    ronen_speed,
    tce_breakdown,
)


def make_vessel(**overrides):
    defaults = dict(
        name="test-vessel",
        v_design=14.5,
        f_design=30.0,
        f_aux=0.0,
        dwt=60000.0,
        v_min=8.0,
        v_max=15.0,
    )
    defaults.update(overrides)
    return VesselParams(**defaults)


class FuelLawTests(unittest.TestCase):
    def test_cubic_law_at_design_speed(self):
        vessel = make_vessel(v_design=14.0, f_design=28.0)
        self.assertAlmostEqual(main_engine_daily_fuel(vessel, 14.0), 28.0)

    def test_cubic_law_halving_speed(self):
        vessel = make_vessel(v_design=14.0, f_design=28.0)
        # Half speed consumes one eighth of the design daily fuel.
        self.assertAlmostEqual(main_engine_daily_fuel(vessel, 7.0), 3.5)


class TCEAccountingTests(unittest.TestCase):
    def test_tce_breakdown_hand_calculation(self):
        vessel = make_vessel(
            v_design=10.0, f_design=10.0, f_aux=0.0, v_min=5.0, v_max=15.0
        )
        # 240 nm at 10 knots = exactly 1 sea day.
        voyage = VoyageParams(
            distance_nm=240.0,
            port_days=0.0,
            port_canal_fee=0.0,
            freight_revenue=10000.0,
        )
        result = tce_breakdown(vessel, voyage, fuel_price=100.0, speed=10.0)
        self.assertAlmostEqual(result.sea_days, 1.0)
        self.assertAlmostEqual(result.main_fuel_tonnes, 10.0)
        self.assertAlmostEqual(result.fuel_cost, 1000.0)
        self.assertAlmostEqual(result.tce_per_day, 9000.0)


class SpeedOptimizationTests(unittest.TestCase):
    def test_numerical_matches_simple_analytic_when_no_port_or_aux(self):
        vessel = make_vessel()
        voyage = VoyageParams(
            distance_nm=8000.0,
            port_days=0.0,
            port_canal_fee=100000.0,
            freight_revenue=1000000.0,
        )
        market = MarketParams(fuel_price=600.0, daily_charter_rate=18000.0)
        result = optimize_speed(vessel, voyage, market)

        self.assertIsNotNone(result.analytic_simple_speed)
        self.assertFalse(result.bound_hit)
        self.assertAlmostEqual(
            result.optimal_speed,
            result.analytic_simple_speed,
            places=3,
        )

    def test_ronen_closed_form(self):
        vessel = make_vessel(v_design=14.0, f_design=20.0)
        # r = 3 * p * F_design makes the ratio exactly 1, hence speed = v_design.
        market = MarketParams(fuel_price=500.0, daily_charter_rate=30000.0)
        self.assertAlmostEqual(ronen_speed(vessel, market), 14.0)

    def test_optimizer_hits_upper_bound_when_unconstrained_optimum_exceeds(self):
        vessel = make_vessel(v_max=15.0)
        voyage = VoyageParams(
            distance_nm=8000.0,
            port_days=0.0,
            port_canal_fee=100000.0,
            freight_revenue=1500000.0,
        )
        market = MarketParams(fuel_price=600.0)
        result = optimize_speed(vessel, voyage, market)
        self.assertTrue(result.bound_hit)
        self.assertAlmostEqual(result.optimal_speed, 15.0, places=3)

    def test_ice_cap_constrains_upper_bound(self):
        vessel = make_vessel(ice_speed_cap=11.0)
        voyage = VoyageParams(
            distance_nm=8000.0,
            port_days=0.0,
            port_canal_fee=100000.0,
            freight_revenue=1500000.0,
        )
        market = MarketParams(fuel_price=600.0)
        result = optimize_speed(vessel, voyage, market)
        self.assertTrue(result.bound_hit)
        self.assertAlmostEqual(result.optimal_speed, 11.0, places=3)


class FuelChoiceTests(unittest.TestCase):
    def test_cheapest_compliant_option_is_chosen(self):
        vessel = make_vessel()
        voyage = VoyageParams(
            distance_nm=8000.0,
            port_days=2.0,
            port_canal_fee=100000.0,
            freight_revenue=1000000.0,
        )
        options = [
            FuelOption(
                fuel=FuelType.HSFO,
                price=400.0,
                requires_scrubber=False,
                compliant=False,  # cheap but illegal under the sulfur cap
            ),
            FuelOption(
                fuel=FuelType.HSFO,
                price=450.0,
                requires_scrubber=True,
                scrubber_day_cost=2000.0,
                compliant=True,
            ),
            FuelOption(fuel=FuelType.VLSFO, price=600.0, compliant=True),
            FuelOption(fuel=FuelType.MGO, price=700.0, compliant=True),
        ]
        result = compare_fuels(vessel, voyage, options, speed=12.0)

        compliant_rows = [row for row in result.options if row.compliant]
        expected_min = min(row.total_cost for row in compliant_rows)
        self.assertAlmostEqual(result.recommended_total_cost, expected_min)

        # The recommendation must itself be a compliant option.
        recommended_row = next(
            row
            for row in result.options
            if row.total_cost == result.recommended_total_cost
        )
        self.assertTrue(recommended_row.compliant)

        # The cheap non-compliant HSFO is excluded: any option cheaper than the
        # recommendation is necessarily non-compliant.
        for row in result.options:
            if row.total_cost < result.recommended_total_cost:
                self.assertFalse(row.compliant)

    def test_no_compliant_option_raises(self):
        vessel = make_vessel()
        voyage = VoyageParams(
            distance_nm=8000.0,
            port_days=0.0,
            port_canal_fee=0.0,
            freight_revenue=1000000.0,
        )
        options = [
            FuelOption(fuel=FuelType.HSFO, price=400.0, compliant=False),
        ]
        with self.assertRaises(ValueError):
            compare_fuels(vessel, voyage, options, speed=12.0)


class ResistancePowerTests(unittest.TestCase):
    KNOT_TO_MPS = 0.514444

    def test_design_shaft_power_recovers_design_fuel(self):
        vessel = make_vessel(
            v_design=14.0, f_design=30.0, specific_fuel_consumption=180.0
        )
        p_design = design_shaft_power(vessel)
        # Inverting the conversion must reproduce the design fuel in t/day.
        recovered = p_design * 180.0 * 24.0 / 1_000_000.0
        self.assertAlmostEqual(recovered, 30.0, places=6)

    def test_shaft_power_at_design_equals_design_power(self):
        vessel = make_vessel(v_design=14.5, f_design=30.0)
        result = resistance_and_power(vessel, 14.5)
        self.assertAlmostEqual(
            result.shaft_power_kw, design_shaft_power(vessel), places=6
        )

    def test_resistance_components_sum_to_total(self):
        vessel = make_vessel()
        result = resistance_and_power(vessel, 12.0)
        self.assertAlmostEqual(
            result.frictional_resistance_n + result.residual_resistance_n,
            result.total_resistance_n,
            places=6,
        )

    def test_component_split_matches_coefficient_ratio(self):
        vessel = make_vessel(frictional_coef=1.4e-3, residual_coef=0.6e-3)
        result = resistance_and_power(vessel, 12.0)
        ratio = result.frictional_resistance_n / result.residual_resistance_n
        self.assertAlmostEqual(ratio, 1.4 / 0.6, places=6)

    def test_power_relations(self):
        vessel = make_vessel(propulsive_efficiency=0.72)
        result = resistance_and_power(vessel, 12.0)
        expected_pe = result.total_resistance_n * result.speed_mps / 1000.0
        self.assertAlmostEqual(result.effective_power_kw, expected_pe, places=6)
        expected_ps = expected_pe / 0.72
        self.assertAlmostEqual(result.shaft_power_kw, expected_ps, places=6)

    def test_shaft_power_follows_cubic_law(self):
        vessel = make_vessel(v_design=14.0, f_design=28.0)
        p_design = design_shaft_power(vessel)
        for speed in (9.0, 11.0, 13.0):
            result = resistance_and_power(vessel, speed)
            expected = p_design * (speed / 14.0) ** 3
            self.assertAlmostEqual(result.shaft_power_kw, expected, places=5)

    def test_resistance_scales_with_square(self):
        vessel = make_vessel(v_design=14.0)
        at_design = resistance_and_power(vessel, 14.0)
        result = resistance_and_power(vessel, 7.0)
        self.assertAlmostEqual(
            result.total_resistance_n,
            at_design.total_resistance_n * 0.25,
            places=5,
        )

    def test_nonpositive_speed_raises(self):
        vessel = make_vessel()
        with self.assertRaises(ValueError):
            resistance_and_power(vessel, 0.0)


class ResistanceToolRuntimeTests(unittest.TestCase):
    def test_runtime_executes_resistance_tool(self):
        from arctic_agent.agent.tools_runtime import ToolRuntime

        vessel = make_vessel()
        runtime = ToolRuntime()
        self.assertIn("resistance_power", runtime.names())
        payload = runtime.execute(
            "resistance_power",
            {"vessel": vessel.model_dump(mode="json"), "speed": 12.0},
        )
        self.assertAlmostEqual(payload["speed_knots"], 12.0)
        self.assertGreater(payload["total_resistance_n"], 0.0)
        self.assertGreater(payload["shaft_power_kw"], 0.0)


if __name__ == "__main__":
    unittest.main()
