"""Unit tests for the emission-factor sensitivity analysis."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent import (  # noqa: E402
    VesselParams,
    VoyageParams,
    run_factor_sensitivity,
)
from arctic_agent.factor_sensitivity import (  # noqa: E402
    GRIDS,
)


def make_parts():
    vessel = VesselParams(
        name="ref",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        dwt=60000.0,
        v_min=8.0,
        v_max=15.0,
        ice_speed_cap=None,
    )
    voyage = VoyageParams(
        distance_nm=8000.0,
        port_days=4.0,
        port_canal_fee=150000.0,
        freight_revenue=1200000.0,
    )
    return vessel, voyage


class FactorSensitivityTests(unittest.TestCase):
    def setUp(self):
        vessel, voyage = make_parts()
        self.result = run_factor_sensitivity(vessel, voyage, 12.705)

    def test_row_count_matches_grids(self):
        expected = sum(len(grid) for grid in GRIDS.values())
        self.assertEqual(len(self.result.one_axis_rows), expected)

    def test_default_lies_in_envelope(self):
        for envelope in self.result.scenario_envelopes:
            self.assertLessEqual(
                envelope.bc_low, envelope.default_bc
            )
            self.assertLessEqual(
                envelope.default_bc, envelope.bc_high
            )

    def test_reduction_never_reverses(self):
        for reduction in self.result.reduction_ranges:
            self.assertGreater(reduction.percent_low, 0.0)
            self.assertLessEqual(reduction.percent_high, 100.0)

    def test_scrubber_monotonic(self):
        scrubber_rows = [
            row for row in self.result.one_axis_rows
            if row.parameter == "scrubber_removal"
        ]
        values = [row.scrubbed_hfo for row in scrubber_rows]
        for earlier, later in zip(values, values[1:]):
            self.assertGreater(earlier, later)


if __name__ == "__main__":
    unittest.main()
