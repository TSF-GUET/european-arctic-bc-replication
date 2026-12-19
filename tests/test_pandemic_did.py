"""Unit tests for the pandemic-stratified difference-in-differences module."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.pandemic_did import (  # noqa: E402
    PANDEMIC_END,
    PANDEMIC_START,
    SULFUR_DATE,
    exclude_pandemic_did,
    interaction_did,
    pre_pandemic_did,
    run_pandemic_study,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


def make_panel() -> pd.DataFrame:
    """Small constant-outcome panel spanning the baseline and pandemic windows."""
    dates = [
        "2017-01-31", "2018-01-31", "2019-01-31", "2020-01-31",
        "2020-03-31", "2020-09-30", "2021-06-30", "2022-01-31",
    ]
    units = [("t1", True), ("t2", True), ("c1", False), ("c2", False)]
    rows = []
    for unit_id, treated in units:
        for day in dates:
            rows.append(
                {
                    "unit_id": unit_id,
                    "date": pd.Timestamp(day),
                    "treated": treated,
                    "y": 10.0,
                }
            )
    return pd.DataFrame(rows)


class SyntheticPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.panel = make_panel()

    def test_pre_pandemic_estimate_is_near_zero(self) -> None:
        estimate = pre_pandemic_did(
            self.panel, (2017, 2018, 2019), "synthetic"
        )
        self.assertTrue(np.isclose(estimate.att, 0.0, atol=1e-8))
        self.assertTrue(0.0 <= estimate.p_value <= 1.0)

    def test_exclude_pandemic_estimate_is_near_zero(self) -> None:
        estimate = exclude_pandemic_did(self.panel)
        self.assertTrue(np.isclose(estimate.att, 0.0, atol=1e-8))

    def test_interaction_separates_two_coefficients(self) -> None:
        sulfur, pandemic = interaction_did(self.panel)
        self.assertEqual(sulfur.coefficient, "sulfur")
        self.assertEqual(pandemic.coefficient, "pandemic")
        self.assertTrue(np.isclose(sulfur.att, 0.0, atol=1e-8))
        self.assertTrue(np.isclose(pandemic.att, 0.0, atol=1e-8))

    def test_full_report_has_all_specifications(self) -> None:
        report = run_pandemic_study(self.panel)
        self.assertEqual(report.sulfur_date, SULFUR_DATE.date().isoformat())
        self.assertEqual(
            report.pandemic_window,
            (
                PANDEMIC_START.date().isoformat(),
                PANDEMIC_END.date().isoformat(),
            ),
        )
        self.assertIsNotNone(report.pre_pandemic_multi_baseline)
        self.assertIsNotNone(report.interaction_pandemic)


class RealPanelTests(unittest.TestCase):
    def test_real_panel_estimates(self) -> None:
        report = run_pandemic_study(pd.read_parquet(PANEL_PATH))
        # No positive immediate effect in the pre-pandemic window.
        self.assertTrue(
            np.isclose(report.pre_pandemic_multi_baseline.att, -0.1198, atol=1e-3)
        )
        self.assertTrue(
            np.isclose(report.pre_pandemic_2019_only.att, -1.044, atol=1e-3)
        )
        # Pooled association survives pandemic exclusion.
        self.assertTrue(
            np.isclose(report.exclude_pandemic_window.att, 0.5382, atol=1e-3)
        )
        # Pandemic differential is not significant.
        self.assertTrue(
            np.isclose(report.interaction_pandemic.p_value, 0.2484, atol=1e-3)
        )


if __name__ == "__main__":
    unittest.main()
