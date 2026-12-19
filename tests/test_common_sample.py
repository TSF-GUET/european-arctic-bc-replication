"""Unit tests for the common-sample control-set comparison."""

from __future__ import annotations

import pathlib
import sys
import unittest

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.common_sample import run_common_sample  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


class CommonSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = run_common_sample(pd.read_parquet(PANEL_PATH))
        cls.by_key = {d.event_key: d for d in cls.report.events}

    def test_two_events_with_three_specs(self) -> None:
        self.assertEqual(len(self.report.events), 2)
        for d in self.report.events:
            self.assertIsNotNone(d.full_wind)
            self.assertIsNotNone(d.common_wind)
            self.assertIsNotNone(d.common_all)

    def test_sample_sizes_and_common_sample_equality(self) -> None:
        for d in self.report.events:
            self.assertEqual(d.full_wind.n_obs, 35_980)
            self.assertEqual(d.common_wind.n_obs, 29_000)
            self.assertEqual(d.common_all.n_obs, 29_000)
            self.assertEqual(d.common_wind.n_obs, d.common_all.n_obs)

    def test_effect_identity_and_shares(self) -> None:
        for d in self.report.events:
            self.assertAlmostEqual(
                d.sample_composition_effect + d.control_effect,
                d.total_change,
                places=3,
            )
            self.assertAlmostEqual(
                d.sample_composition_share + d.control_share,
                1.0,
                places=3,
            )

    def test_sample_effect_dominates(self) -> None:
        for d in self.report.events:
            self.assertGreater(d.sample_composition_share, 0.7)
            self.assertLess(d.control_share, 0.3)

    def test_controls_reduce_point_estimate(self) -> None:
        for d in self.report.events:
            self.assertLess(d.common_all.att, d.common_wind.att)

    def test_event1_headline_value_matches(self) -> None:
        d = self.by_key["imo2020"]
        self.assertAlmostEqual(d.full_wind.att, 0.6009, places=4)
        self.assertAlmostEqual(d.common_all.att, 0.3732, places=4)

    def test_deterministic_across_runs(self) -> None:
        first = run_common_sample(pd.read_parquet(PANEL_PATH)).model_dump()
        second = run_common_sample(pd.read_parquet(PANEL_PATH)).model_dump()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
