"""Unit tests for the Conley spatial HAC standard errors."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.spatial_hac import (  # noqa: E402
    pairwise_distance_km,
    run_spatial_hac,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


class PairwiseDistanceTests(unittest.TestCase):
    def test_diagonal_zero_and_symmetric(self) -> None:
        lat = np.array([65.5, 70.0, 75.0])
        lon = np.array([6.0, 15.0, 22.0])
        D = pairwise_distance_km(lat, lon)
        np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-10)
        np.testing.assert_allclose(D, D.T, atol=1e-10)

    def test_known_one_degree(self) -> None:
        D = pairwise_distance_km(np.array([0.0, 0.0]), np.array([0.0, 1.0]))
        expected = 6371.0088 * np.pi / 180.0
        self.assertAlmostEqual(D[0, 1], expected, places=3)


class SpatialHACReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = run_spatial_hac(pd.read_parquet(PANEL_PATH))

    def test_two_events_three_bandwidths(self) -> None:
        self.assertEqual(len(self.report.events), 2)
        for event in self.report.events:
            self.assertEqual(len(event.bandwidths), 3)

    def test_conley_close_to_unit_cluster(self) -> None:
        for event in self.report.events:
            for bw in event.bandwidths:
                # Spatial HAC stays within a reasonable factor of the
                # unit-clustered standard error.
                self.assertGreater(bw.spatial_se, 0.5 * event.unit_cluster_se)
                self.assertLess(bw.spatial_se, 2.0 * event.unit_cluster_se)

    def test_se_increases_with_bandwidth(self) -> None:
        for event in self.report.events:
            ses = [bw.spatial_se for bw in event.bandwidths]
            self.assertTrue(np.all(np.diff(ses) >= -1e-9))

    def test_event1_authoritative_values(self) -> None:
        event = self.report.events[0]
        self.assertAlmostEqual(event.coefficient, 0.5784, places=4)
        self.assertAlmostEqual(event.bandwidths[1].spatial_se, 0.1153, places=4)

    def test_deterministic_across_runs(self) -> None:
        first = run_spatial_hac(pd.read_parquet(PANEL_PATH)).model_dump()
        second = run_spatial_hac(pd.read_parquet(PANEL_PATH)).model_dump()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
