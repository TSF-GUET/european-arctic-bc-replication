"""Unit tests for the Frisch-Waugh-Lovell calendar-month bootstrap module."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.did.events import EVENT2  # noqa: E402
from arctic_agent.fwl_bootstrap import (  # noqa: E402
    _Arr,
    _absorb,
    _adjusted_att,
    _first_stage_theta,
    _sub_arr,
    _twfe_att,
    run_fwl_bootstrap,
)
from arctic_agent.region_inference import build_event_frame  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"

# Treated seasonal pattern by calendar month; December is the zero baseline.
SEASONAL = np.array([
    -1.2, -0.8, -1.0, -0.4, -0.4, 0.0,
    0.9, 0.5, 0.3, -0.1, -0.3, 0.0,
])
BETA_TRUE = 0.8


def make_synthetic_panel(noise_sd: float = 0.05) -> pd.DataFrame:
    """Panel with a treated seasonal pattern, a known post effect, and noise."""
    units = [
        ("t1", 78.0, 15.0, True, 0.0),
        ("t2", 71.5, 24.0, True, 1.0),
        ("c1", 66.0, 7.0, False, 2.0),
        ("c2", 66.5, 11.0, False, 3.0),
    ]
    dates = pd.date_range("2022-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(20240701)
    rows = []
    for unit_id, lat, lon, treated, unit_effect in units:
        for day in dates:
            month = day.month
            is_post = day >= pd.Timestamp("2024-07-01")
            treat = int(treated and is_post)
            season = SEASONAL[month - 1] if treated else 0.0
            y = (
                10.0 + unit_effect + season + BETA_TRUE * treat
                + rng.normal(0.0, noise_sd)
            )
            rows.append(
                {
                    "unit_id": unit_id,
                    "date": day,
                    "time": day,
                    "latitude": lat,
                    "longitude": lon,
                    "treated": treated,
                    "post": is_post,
                    "y": y,
                }
            )
    return pd.DataFrame(rows)


class SyntheticPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = build_event_frame(make_synthetic_panel(), EVENT2).frame
        cls.a = _Arr(cls.frame)
        cls.pre_a = _sub_arr(cls.a, ~cls.a.post)

    def test_absorb_removes_fixed_effects(self) -> None:
        signal = self.a.u_idx.astype(float) + self.a.t_idx.astype(float)
        residual = _absorb(self.a, signal)
        self.assertTrue(np.allclose(residual, 0.0, atol=1e-8))

    def test_first_stage_recovers_seasonal_pattern(self) -> None:
        theta = _first_stage_theta(self.pre_a)
        # December baseline is zero, so the effects equal the seasonal terms.
        # The short pre window and the outcome noise justify a loose tolerance.
        self.assertTrue(np.allclose(theta, SEASONAL, atol=0.08))

    def test_adjusted_att_recovers_known_effect(self) -> None:
        theta = _first_stage_theta(self.pre_a)
        att = _adjusted_att(self.a, theta)
        self.assertTrue(np.isclose(att, BETA_TRUE, atol=0.05))

    def test_constant_outcome_gives_zero(self) -> None:
        constant = self.frame.copy()
        constant["y"] = 10.0
        c_arr = _Arr(constant)
        c_pre = _sub_arr(c_arr, ~c_arr.post)
        theta = _first_stage_theta(c_pre)
        self.assertTrue(np.isclose(_adjusted_att(c_arr, theta), 0.0, atol=1e-8))
        self.assertTrue(np.isclose(_twfe_att(c_arr), 0.0, atol=1e-8))

    def test_full_report_shape(self) -> None:
        report = run_fwl_bootstrap(make_synthetic_panel(), n_replicates=49)
        event = report.events[1]  # EVENT2 is the second event.
        self.assertEqual(event.event_key, "hfo2024")
        self.assertEqual(event.n_replicates, 49)
        self.assertGreater(event.fixed_first_stage.std_error, 0.0)
        self.assertGreater(event.propagated_first_stage.std_error, 0.0)
        self.assertLess(
            event.propagated_first_stage.ci_low,
            event.propagated_first_stage.ci_high,
        )
        self.assertGreater(event.propagated_fixed_se_ratio, 0.0)


class RealPanelTests(unittest.TestCase):
    def test_real_panel_estimates(self) -> None:
        report = run_fwl_bootstrap(
            pd.read_parquet(PANEL_PATH), n_replicates=49
        )
        by_key = {e.event_key: e for e in report.events}
        e1 = by_key["imo2020"]
        e2 = by_key["hfo2024"]
        self.assertTrue(np.isclose(e1.unadjusted_att, 0.5784, atol=1e-3))
        self.assertTrue(np.isclose(e1.adjusted_att, 0.5840, atol=1e-3))
        self.assertTrue(np.isclose(e2.unadjusted_att, 1.0164, atol=1e-3))
        self.assertTrue(np.isclose(e2.adjusted_att, 0.8981, atol=1e-3))
        for event in report.events:
            ratio = event.propagated_fixed_se_ratio
            self.assertTrue(0.7 < ratio < 1.3)


if __name__ == "__main__":
    unittest.main()
