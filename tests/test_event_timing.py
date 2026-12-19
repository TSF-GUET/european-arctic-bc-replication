"""Unit tests for the 2020 event-timing diagnostics."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arctic_agent.event_timing import (  # noqa: E402
    narrow_window_did,
    run_event_timing,
    structural_break_search,
    within_treated_shift,
)


def make_monthly_panel() -> pd.DataFrame:
    """Deterministic monthly panel with seasonality but no 2020 level break."""
    dates = pd.date_range("2013-01-31", "2026-11-30", freq="ME")
    # Summer highs and winter lows, shared by every unit.
    seasonal = {
        1: -1.5, 2: -1.3, 3: -0.8, 4: 0.0, 5: 0.5, 6: 1.2,
        7: 1.6, 8: 1.5, 9: 1.0, 10: 0.3, 11: -0.5, 12: -1.1,
    }
    units = [
        ("t1", True, 8.0), ("t2", True, 8.2),
        ("c1", False, 9.8), ("c2", False, 10.0),
    ]
    rng = np.random.default_rng(42)
    rows = []
    for t_index, day in enumerate(dates):
        month = day.month
        for unit_id, treated, base in units:
            # A mild deterministic wiggle and small unit-level noise keep the
            # clustered covariance nonsingular without any 2020 jump.
            wiggle = 0.03 * np.sin(t_index * 0.7)
            noise = rng.normal(0.0, 0.05)
            y = base + seasonal[month] + wiggle + noise
            rows.append(
                {
                    "unit_id": unit_id,
                    "date": day,
                    "latitude": 78.0 if treated else 66.0,
                    "longitude": 15.0,
                    "treated": treated,
                    "post": day >= pd.Timestamp("2020-01-01"),
                    "y": y,
                }
            )
    return pd.DataFrame(rows)


class NarrowWindowTests(unittest.TestCase):
    def test_runs_and_shapes(self):
        result = narrow_window_did(make_monthly_panel())
        self.assertEqual(result.n_units, 4)
        self.assertEqual(result.n_periods, 48)
        self.assertEqual(result.window_start, "2018-01-01")
        self.assertTrue(np.isfinite(result.twfe_att))


class WithinTreatedTests(unittest.TestCase):
    def test_no_2020_jump(self):
        result = within_treated_shift(make_monthly_panel())
        self.assertAlmostEqual(result.level_shift_2020, 0.0, delta=0.15)
        self.assertGreater(result.p_value, 0.05)
        self.assertEqual(result.n_months, 167)


class StructuralBreakTests(unittest.TestCase):
    def test_search_and_ranking(self):
        result = structural_break_search(make_monthly_panel())
        self.assertGreater(result.n_candidates, 50)
        self.assertEqual(len(result.profile), result.n_candidates)
        self.assertGreaterEqual(result.rank_of_2020, 1)
        self.assertLessEqual(result.rank_of_2020, result.n_candidates)
        self.assertTrue(np.isfinite(result.chow_f_at_2020))


class FullReportTests(unittest.TestCase):
    def test_run_event_timing(self):
        report = run_event_timing(make_monthly_panel())
        self.assertIsNotNone(report.narrow_window)
        self.assertIsNotNone(report.within_treated)
        self.assertIsNotNone(report.structural_break)


if __name__ == "__main__":
    unittest.main()
