"""Unit tests for the alternative-control and placebo module."""

from __future__ import annotations

import pathlib
import sys
import unittest
from datetime import date

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from arctic_agent.robustness import (  # noqa: E402
    add_region,
    assign_region,
    att_two_by_two,
    run_control_specs,
    run_placebo_timings,
)

REGION_POINTS = {
    "longyear": (78.0, 15.0, True),
    "north_cape": (71.5, 24.0, True),
    "norwegian_sea": (66.0, 7.0, False),
    "lofoten_west": (66.5, 10.5, False),
}


def make_panel() -> pd.DataFrame:
    rows = []
    for region, (lat, lon, treated) in REGION_POINTS.items():
        for unit_index in range(2):
            unit_id = f"{region}{unit_index}"
            for post, day in ((False, "2018-01-31"), (True, "2020-01-31")):
                y = 10.0 + (1.0 if treated and post else 0.0)
                rows.append(
                    {
                        "unit_id": unit_id,
                        "date": pd.Timestamp(day),
                        "latitude": lat,
                        "longitude": lon,
                        "treated": treated,
                        "post": post,
                        "y": y,
                    }
                )
    return pd.DataFrame(rows)


def make_pre_panel() -> pd.DataFrame:
    rows = []
    for region, (lat, lon, treated) in REGION_POINTS.items():
        for unit_index, day in enumerate(
            ("2015-01-31", "2016-01-31", "2017-01-31", "2018-01-31")
        ):
            rows.append(
                {
                    "unit_id": f"{region}{unit_index}",
                    "date": pd.Timestamp(day),
                    "latitude": lat,
                    "longitude": lon,
                    "treated": treated,
                    "post": False,
                    "y": 10.0,
                }
            )
    return pd.DataFrame(rows)


class AssignRegionTests(unittest.TestCase):
    def test_known_coordinates(self):
        self.assertEqual(assign_region(78.0, 15.0), "longyear")
        self.assertEqual(assign_region(71.5, 24.0), "north_cape")
        self.assertEqual(assign_region(66.0, 7.0), "norwegian_sea")
        self.assertEqual(assign_region(66.5, 10.5), "lofoten_west")

    def test_outside_all_raises(self):
        with self.assertRaises(ValueError):
            assign_region(0.0, 0.0)


class AddRegionTests(unittest.TestCase):
    def test_region_column_assigned(self):
        result = add_region(make_panel())
        self.assertIn("region", result.columns)
        self.assertEqual(
            set(result["region"]), set(REGION_POINTS)
        )


class AttTwoByTwoTests(unittest.TestCase):
    def test_recovers_known_effect(self):
        att, means = att_two_by_two(make_panel())
        self.assertAlmostEqual(att, 1.0)
        self.assertAlmostEqual(means.treated_post - means.treated_pre, 1.0)
        self.assertAlmostEqual(means.control_post - means.control_pre, 0.0)


class ControlSpecTests(unittest.TestCase):
    def test_five_specs_and_baseline_effect(self):
        panel = add_region(make_panel())
        results = run_control_specs(panel)
        self.assertEqual(len(results), 5)
        baseline = next(
            r for r in results
            if r.specification == "baseline_both_controls"
        )
        self.assertAlmostEqual(baseline.att, 1.0)


class PlaceboTests(unittest.TestCase):
    def test_placebo_runs_inside_pre_window(self):
        panel = add_region(make_pre_panel())
        results = run_placebo_timings(
            panel, [date(2016, 1, 1), date(2017, 1, 1)]
        )
        self.assertEqual(len(results), 2)
        # Flat pre panel with no differential change gives a zero placebo.
        for result in results:
            self.assertAlmostEqual(result.att, 0.0)


if __name__ == "__main__":
    unittest.main()
