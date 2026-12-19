"""Unit tests for the multi-agent weight-sensitivity module."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.multiagent import FuelPriceSet  # noqa: E402
from arctic_agent.schemas import VesselParams, VoyageParams  # noqa: E402
from arctic_agent.weight_sensitivity import (  # noqa: E402
    baseline_evaluations,
    build_joint_grid,
    run_share_sensitivity,
    run_weight_sensitivity,
    scan_bc_weight,
    scan_scrubber_penalty,
)


def make_vessel() -> VesselParams:
    return VesselParams(
        name="baseline", v_design=14.5, f_design=30.0, f_aux=1.2,
        dwt=60000, v_min=8.0, v_max=15.5,
    )


def make_voyage() -> VoyageParams:
    return VoyageParams(
        distance_nm=8000, port_days=4, port_canal_fee=150000,
        freight_revenue=1200000,
    )


def make_prices() -> FuelPriceSet:
    return FuelPriceSet(hsfo=450.0, vlsfo=600.0, mgo=700.0)


BC_GRID = [0.0, 100.0, 200.0, 400.0]
PENALTY_GRID = [0.0, 1000.0, 2000.0, 4000.0]


class OneDimensionalScanTests(unittest.TestCase):
    def setUp(self):
        self.evaluations = baseline_evaluations(
            make_vessel(), make_voyage(), make_prices()
        )

    def test_bc_scan_point_count(self):
        scan = scan_bc_weight(self.evaluations, BC_GRID)
        self.assertEqual(len(scan.points), len(BC_GRID))
        self.assertEqual(scan.axis, "bc_weight")

    def test_penalty_scan_flips_at_high_penalty(self):
        scan = scan_scrubber_penalty(self.evaluations, PENALTY_GRID)
        fuels = {p.chosen_fuel for p in scan.points}
        # The low-penalty choice is HSFO, while a high penalty removes it.
        self.assertEqual(scan.points[0].chosen_fuel, "HSFO")
        self.assertIn("VLSFO", fuels)


class JointGridTests(unittest.TestCase):
    def test_grid_dimensions(self):
        evaluations = baseline_evaluations(
            make_vessel(), make_voyage(), make_prices()
        )
        grid = build_joint_grid(evaluations, BC_GRID, PENALTY_GRID)
        self.assertEqual(
            len(grid.points), len(BC_GRID) * len(PENALTY_GRID)
        )


class ShareSensitivityTests(unittest.TestCase):
    def test_shares_sum_to_one_at_each_factor(self):
        evaluations = baseline_evaluations(
            make_vessel(), make_voyage(), make_prices()
        )
        result = run_share_sensitivity(evaluations)
        for point in result.points:
            self.assertAlmostEqual(
                sum(point.fuel_shares.values()), 1.0
            )


class RunWeightSensitivityTests(unittest.TestCase):
    def test_end_to_end_structure(self):
        result = run_weight_sensitivity(
            make_vessel(), make_voyage(), make_prices(),
            BC_GRID, PENALTY_GRID,
        )
        self.assertIsNotNone(result.joint_grid)
        self.assertTrue(result.share_sensitivity.share_ranges)


if __name__ == "__main__":
    unittest.main()
