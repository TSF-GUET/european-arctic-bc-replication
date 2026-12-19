"""Unit tests for the continuous port-exposure analysis."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.exposure import (  # noqa: E402
    build_cell_exposure,
    haversine_km,
    run_exposure_analysis,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


class HaversineTests(unittest.TestCase):
    def test_zero_and_symmetry(self) -> None:
        self.assertAlmostEqual(
            float(haversine_km(60.0, 10.0, 60.0, 10.0)), 0.0, places=6
        )
        forward = float(haversine_km(60.0, 10.0, 70.0, 20.0))
        backward = float(haversine_km(70.0, 20.0, 60.0, 10.0))
        self.assertAlmostEqual(forward, backward, places=8)

    def test_one_degree_at_equator(self) -> None:
        expected = 6371.0088 * np.pi / 180.0
        self.assertAlmostEqual(
            float(haversine_km(0.0, 0.0, 0.0, 1.0)), expected, places=3
        )

    def test_latitude_degree(self) -> None:
        expected = 6371.0088 * np.pi / 180.0
        self.assertAlmostEqual(
            float(haversine_km(0.0, 0.0, 1.0, 0.0)), expected, places=3
        )


class CellExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.panel = pd.read_parquet(PANEL_PATH)
        cls.cells = build_cell_exposure(cls.panel)

    def test_one_row_per_cell(self) -> None:
        self.assertEqual(len(self.cells), 267)
        self.assertEqual(len(self.cells), self.panel.unit_id.nunique())

    def test_proximity_standardized(self) -> None:
        self.assertAlmostEqual(float(self.cells.proximity_z.mean()), 0.0, places=8)
        self.assertAlmostEqual(
            float(self.cells.proximity_z.std(ddof=1)), 1.0, places=8
        )

    def test_within_score_present(self) -> None:
        self.assertFalse(self.cells.prox_within.isna().any())

    def test_treated_cells_closer_than_controls(self) -> None:
        treated = self.cells[self.cells.treated.astype(bool)]
        control = self.cells[~self.cells.treated.astype(bool)]
        self.assertLess(
            treated.port_distance_km.median(), control.port_distance_km.median()
        )


class ExposureReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = run_exposure_analysis(pd.read_parquet(PANEL_PATH))
        cls.by_key = {e.event_key: e for e in cls.report.events}

    def test_two_events(self) -> None:
        self.assertEqual(len(self.report.events), 2)

    def test_event2_gradient_clean(self) -> None:
        event = self.by_key["hfo2024"]
        self.assertGreater(event.within_treated_gradient.coefficient, 0.0)
        self.assertLess(event.within_treated_gradient.p_value, 0.05)
        for placebo in event.placebos:
            self.assertGreater(placebo.p_value, 0.05)

    def test_event1_placebo_reveals_trend(self) -> None:
        event = self.by_key["imo2020"]
        # The latest placebo is significant, which documents the pre-trend.
        self.assertLess(event.placebos[-1].p_value, 0.05)
        self.assertGreater(event.within_treated_gradient.p_value, 0.05)

    def test_near_far_counts_and_sign(self) -> None:
        for event in self.report.events:
            self.assertEqual(event.n_near + event.n_far, 167)
            self.assertEqual(event.n_near, 84)
            self.assertEqual(event.n_far, 83)
            self.assertGreater(event.near_far_contrast.coefficient, 0.0)

    def test_distance_summary_covers_four_regions(self) -> None:
        self.assertEqual(
            set(self.report.distance_by_region_km),
            {"longyear", "north_cape", "norwegian_sea", "lofoten_west"},
        )

    def test_deterministic_across_runs(self) -> None:
        first = run_exposure_analysis(pd.read_parquet(PANEL_PATH)).model_dump()
        second = run_exposure_analysis(pd.read_parquet(PANEL_PATH)).model_dump()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
