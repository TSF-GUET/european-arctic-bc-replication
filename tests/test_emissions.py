"""Unit tests for deterministic black-carbon accounting."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent import (  # noqa: E402
    BlackCarbonFactors,
    FuelType,
    VesselParams,
    VoyageParams,
    black_carbon_breakdown,
    black_carbon_reduction,
)
from arctic_agent.agent import ToolRuntime  # noqa: E402


def make_vessel(**overrides):
    defaults = dict(
        name="test-vessel",
        v_design=10.0,
        f_design=10.0,
        f_aux=0.0,
        dwt=1000.0,
        v_min=1.0,
        v_max=20.0,
    )
    defaults.update(overrides)
    return VesselParams(**defaults)


def make_voyage(**overrides):
    defaults = dict(
        distance_nm=240.0,
        port_days=0.0,
        port_canal_fee=0.0,
        freight_revenue=100.0,
    )
    defaults.update(overrides)
    return VoyageParams(**defaults)


class BlackCarbonAccountingTests(unittest.TestCase):
    def test_residual_hand_calculation(self):
        # At the design speed over one sea day, main fuel is 10 tonnes and the
        # residual factor of 0.56 gives 5.6 kg of black carbon.
        r = black_carbon_breakdown(
            make_vessel(),
            make_voyage(),
            FuelType.HSFO,
            10.0,
            BlackCarbonFactors(),
        )
        self.assertAlmostEqual(r.main_fuel_tonnes, 10.0)
        self.assertAlmostEqual(r.total_bc_kg, 5.6)

    def test_distillate_uses_lower_factor(self):
        r = black_carbon_breakdown(
            make_vessel(),
            make_voyage(),
            FuelType.MGO,
            10.0,
            BlackCarbonFactors(),
        )
        self.assertAlmostEqual(r.total_bc_kg, 3.0)

    def test_scrubber_removes_main_bc(self):
        r = black_carbon_breakdown(
            make_vessel(),
            make_voyage(),
            FuelType.HSFO,
            10.0,
            BlackCarbonFactors(),
            scrubber_fitted=True,
        )
        # 5.6 times (1 - 0.8) equals 1.12.
        self.assertAlmostEqual(r.total_bc_kg, 1.12)

    def test_auxiliary_black_carbon(self):
        vessel = make_vessel(f_aux=2.0)
        r = black_carbon_breakdown(
            vessel,
            make_voyage(),
            FuelType.HSFO,
            10.0,
            BlackCarbonFactors(),
        )
        # One total day of auxiliary burn at 2 tonnes/day, factor 0.40.
        self.assertAlmostEqual(r.aux_bc_kg, 0.8)


class BlackCarbonReductionTests(unittest.TestCase):
    def test_reduction_against_hfo_baseline(self):
        r = black_carbon_reduction(
            make_vessel(),
            make_voyage(),
            FuelType.MGO,
            10.0,
            scrubber_fitted=False,
        )
        self.assertAlmostEqual(r.reduction_kg, 2.6)
        self.assertAlmostEqual(r.reduction_percent, 100.0 * 2.6 / 5.6)
        self.assertIn("comer2017", r.factor_sources)

    def test_runtime_registers_black_carbon(self):
        rt = ToolRuntime()
        self.assertIn("black_carbon", rt.names())


if __name__ == "__main__":
    unittest.main()
