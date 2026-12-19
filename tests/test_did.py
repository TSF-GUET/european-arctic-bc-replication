"""Unit tests for the DiD baseline (standard-library unittest)."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402

from arctic_agent.did import (  # noqa: E402
    EVENT1,
    EVENT2,
    PanelData,
    attach_environment_controls,
    build_cell_environment,
    estimate_event_study,
    estimate_twfe,
    load_environment_controls,
    load_panel,
    load_panel_with_environment,
    make_cell_panel,
    make_synthetic_panel,
    placebo_lead_time,
    run_diagnostics,
    test_parallel_trends,
)


def _small_panel(**kwargs):
    defaults = dict(
        n_treated=20,
        n_control=20,
        n_pre=8,
        n_post=8,
        true_att=2.0,
        noise_scale=1.0,
        seed=42,
    )
    defaults.update(kwargs)
    return make_synthetic_panel(**defaults)


class PanelStructureTests(unittest.TestCase):
    def test_dimensions_and_groups(self):
        panel = _small_panel()
        self.assertEqual(panel.n_units, 40)
        self.assertEqual(panel.n_periods, 16)
        self.assertEqual(panel.n_obs, 40 * 16)
        self.assertEqual(len(panel.treated_units), 20)
        self.assertEqual(len(panel.control_units), 20)

    def test_treatment_is_treated_and_post(self):
        panel = _small_panel()
        df = panel.frame
        active = df[df["treatment"] == 1]
        self.assertTrue((active["treated"] & active["post"]).all())
        # No treatment before the event.
        self.assertEqual(df.loc[~df["post"], "treatment"].sum(), 0)

    def test_missing_column_raises(self):
        frame = pd.DataFrame(
            {"unit_id": [1], "time": [0], "y": [0.0], "treated": [True]}
        )
        with self.assertRaises(ValueError):
            PanelData(frame, event_time=4)

    def test_load_panel_roundtrip_csv(self):
        panel = _small_panel()
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "panel.csv"
            cols = ["unit_id", "time", "y", "treated", "post"]
            panel.frame[cols].to_csv(path, index=False)
            loaded = load_panel(path, event_time=panel.event_time)
            self.assertEqual(loaded.n_obs, panel.n_obs)


class EstimatorTests(unittest.TestCase):
    def test_twfe_recovers_known_effect(self):
        panel = _small_panel(true_att=2.0)
        result = estimate_twfe(panel)
        self.assertAlmostEqual(result.att, 2.0, delta=0.35)
        self.assertTrue(result.ci_low <= 2.0 <= result.ci_high)
        self.assertTrue(result.significant)

    def test_event_study_dynamics(self):
        # Use the larger default panel: event-study dynamics are sensitive to
        # noise and reference-period normalization in very small samples.
        panel = make_synthetic_panel(true_att=2.0)
        es = estimate_event_study(panel)
        # Reference period is normalized to zero.
        self.assertEqual(es.at(-1), 0.0)
        # Post effects center on the known effect; pre effects near zero.
        post_avg = sum(es.at(k) for k in es.post_times) / len(es.post_times)
        self.assertAlmostEqual(post_avg, 2.0, delta=0.4)
        pre_avg = abs(sum(es.pre_coefficients()) / len(es.pre_coefficients()))
        self.assertLess(pre_avg, 0.4)

    def test_invalid_baseline_raises(self):
        panel = _small_panel()
        with self.assertRaises(ValueError):
            estimate_event_study(panel, baseline_time=99)

    def test_calendar_month_fe_removes_seasonal_pattern(self):
        rng = np.random.default_rng(5)
        # Three pre years plus one post year of monthly observations, so every
        # calendar month repeats across the pre window.
        dates = pd.date_range("2017-01-31", periods=48, freq="ME")
        n_treated, n_control = 20, 20
        units = [f"T{i:02d}" for i in range(n_treated)] + [
            f"C{i:02d}" for i in range(n_control)
        ]
        event_time = 36
        time_shocks = rng.normal(0, 1, len(dates))
        unit_effects = {u: rng.normal(0, 1) for u in units}
        rows = []
        for unit in units:
            treated = unit.startswith("T")
            for t, d in enumerate(dates):
                post = t >= event_time
                # A recurring treated summer bump present in every year.
                seasonal = 1.5 if treated and d.month in (6, 7, 8) else 0.0
                att = 1.0 if treated and post else 0.0
                y = (
                    unit_effects[unit] + time_shocks[t] + seasonal + att
                    + rng.normal(0, 0.4)
                )
                rows.append({
                    "unit_id": unit, "time": t, "date": d, "y": y,
                    "treated": treated, "post": post,
                })
        panel = PanelData(pd.DataFrame(rows), event_time=event_time)

        adjusted = estimate_event_study(panel, calendar_month_fe=True)
        self.assertIsNotNone(adjusted.month_effects)
        # Post coefficients recover the constant ATT after de-seasoning.
        post_coeffs = [adjusted.at(k) for k in adjusted.post_times]
        self.assertAlmostEqual(np.mean(post_coeffs), 1.0, delta=0.35)
        # Summer months are no longer inflated by the seasonal bump.
        summer = [
            adjusted.at(k) for k in adjusted.post_times
            if dates[event_time + k].month in (6, 7, 8)
        ]
        self.assertLess(abs(np.mean(summer) - 1.0), 0.5)

    def test_event_study_without_month_fe_has_no_effects(self):
        panel = _small_panel()
        result = estimate_event_study(panel)
        self.assertIsNone(result.month_effects)


class DiagnosticTests(unittest.TestCase):
    def test_healthy_panel_passes(self):
        panel = _small_panel()
        report = run_diagnostics(panel, n_perm=20)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.results), 3)

    def test_broken_trends_fail(self):
        panel = _small_panel(differential_trend=0.4, seed=7)
        report = run_diagnostics(panel, n_perm=20)
        self.assertFalse(report.passed)
        self.assertFalse(test_parallel_trends(panel).passed)

    def test_placebo_lead_time_healthy(self):
        panel = _small_panel()
        self.assertTrue(placebo_lead_time(panel).passed)


class EventConfigTests(unittest.TestCase):
    def test_event_metadata(self):
        self.assertEqual(EVENT1.event_year, 2020)
        self.assertEqual(EVENT1.cutoff_year, 2019)
        self.assertFalse(EVENT1.is_regional)
        self.assertEqual(EVENT2.event_year, 2024)
        self.assertTrue(EVENT2.has_exemptions)


class EnvironmentControlTests(unittest.TestCase):
    def _write_env_csv(self, directory, days):
        rng = np.random.default_rng(7)
        rows = []
        for d in days:
            rows.append({
                "time": d,
                "u10": rng.normal(0, 1),
                "v10": rng.normal(0, 1),
                "swh": rng.random(),
                "sic": rng.random(),
            })
        csv_path = pathlib.Path(directory) / "aligned_environment.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return csv_path

    def test_load_environment_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            days = pd.date_range("2019-01-01", periods=4).strftime("%Y-%m-%d")
            controls = load_environment_controls(self._write_env_csv(tmp, days))
            self.assertEqual(
                list(controls.columns), ["date", "u10", "v10", "swh", "sic"]
            )
            self.assertEqual(len(controls), 4)
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(controls["date"]))

    def test_attach_joins_covariates_by_date(self):
        panel = _small_panel()
        periods = sorted(panel.frame["time"].unique())
        dates = pd.date_range("2019-01-01", periods=len(periods))
        with tempfile.TemporaryDirectory() as tmp:
            controls = load_environment_controls(
                self._write_env_csv(tmp, dates.strftime("%Y-%m-%d"))
            )
            enriched = attach_environment_controls(
                panel, controls, dict(zip(periods, dates))
            )
            frame = enriched.frame
            for col in ("u10", "v10", "swh", "sic"):
                self.assertIn(col, frame.columns)
            self.assertEqual(len(frame), len(panel.frame))
            self.assertFalse(frame["u10"].isna().any())
            # Values follow the period -> date mapping exactly for one unit.
            unit_id = frame["unit_id"].iloc[0]
            one = frame[frame["unit_id"] == unit_id].sort_values("time")
            np.testing.assert_allclose(
                one["u10"].values, controls.sort_values("date")["u10"].values
            )

    def test_twfe_accepts_unit_varying_controls(self):
        panel = _small_panel()
        periods = sorted(panel.frame["time"].unique())
        dates = pd.date_range("2019-01-01", periods=len(periods))
        with tempfile.TemporaryDirectory() as tmp:
            controls = load_environment_controls(
                self._write_env_csv(tmp, dates.strftime("%Y-%m-%d"))
            )
            enriched = attach_environment_controls(
                panel, controls, dict(zip(periods, dates))
            )
            # Covariates vary across units within each period, as cell- or
            # vessel-level environmental data would.
            rng = np.random.default_rng(11)
            frame = enriched.frame
            frame["wind_local"] = rng.normal(0, 1, len(frame))
            frame["ice_local"] = rng.random(len(frame))
            hetero = PanelData(frame, enriched.event_time)
            result = estimate_twfe(
                hetero, control_columns=["wind_local", "ice_local"]
            )
            self.assertEqual(result.n_obs, panel.n_obs)
            self.assertAlmostEqual(result.att, 2.0, delta=0.5)

    def test_regional_controls_rejected_as_collinear(self):
        panel = _small_panel()
        periods = sorted(panel.frame["time"].unique())
        dates = pd.date_range("2019-01-01", periods=len(periods))
        with tempfile.TemporaryDirectory() as tmp:
            controls = load_environment_controls(
                self._write_env_csv(tmp, dates.strftime("%Y-%m-%d"))
            )
            enriched = attach_environment_controls(
                panel, controls, dict(zip(periods, dates))
            )
            with self.assertRaisesRegex(ValueError, "collinear"):
                estimate_twfe(
                    enriched, control_columns=["u10", "v10", "swh", "sic"]
                )

    def test_nan_controls_drop_rows_and_still_fit(self):
        panel = _small_panel()
        frame = panel.frame.copy()
        rng = np.random.default_rng(3)
        frame["wind_local"] = rng.normal(0, 1, len(frame))
        # Blank one whole period; those rows are dropped before the fit.
        first_period = frame["time"].min()
        n_blank = int((frame["time"] == first_period).sum())
        frame.loc[frame["time"] == first_period, "wind_local"] = np.nan
        result = estimate_twfe(
            PanelData(frame, panel.event_time),
            control_columns=["wind_local"],
        )
        self.assertEqual(result.n_obs, panel.n_obs - n_blank)
        self.assertAlmostEqual(result.att, 2.0, delta=0.5)

    def test_unmatched_dates_keep_nan(self):
        panel = _small_panel()
        periods = sorted(panel.frame["time"].unique())
        panel_dates = pd.date_range("2019-01-01", periods=len(periods))
        env_dates = pd.date_range("2030-01-01", periods=len(periods))
        with tempfile.TemporaryDirectory() as tmp:
            controls = load_environment_controls(
                self._write_env_csv(tmp, env_dates.strftime("%Y-%m-%d"))
            )
            enriched = attach_environment_controls(
                panel, controls, dict(zip(periods, panel_dates))
            )
            self.assertTrue(enriched.frame["u10"].isna().all())
            self.assertEqual(len(enriched.frame), len(panel.frame))

    def test_invalid_inputs_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "bad.csv"
            pd.DataFrame({"time": ["2019-01-01"], "u10": [1.0]}).to_csv(
                bad, index=False
            )
            with self.assertRaises(ValueError):
                load_environment_controls(bad)

            panel = _small_panel()
            controls = pd.DataFrame({
                "date": pd.to_datetime(["2019-01-01"]),
                "u10": [1.0], "v10": [1.0], "swh": [1.0], "sic": [0.1],
            })
            with self.assertRaises(ValueError):
                attach_environment_controls(
                    panel, controls,
                    pd.date_range("2019-01-01", periods=3),
                )

    def test_load_panel_with_environment_roundtrip(self):
        panel = _small_panel()
        periods = sorted(panel.frame["time"].unique())
        dates = pd.date_range("2019-01-01", periods=len(periods))
        with tempfile.TemporaryDirectory() as tmp:
            panel_csv = pathlib.Path(tmp) / "panel.csv"
            panel.frame.to_csv(panel_csv, index=False)
            env_csv = self._write_env_csv(
                tmp, dates.strftime("%Y-%m-%d")
            )
            enriched = load_panel_with_environment(
                panel_csv, panel.event_time, env_csv,
                dict(zip(periods, dates)),
            )
            self.assertIn("sic", enriched.frame.columns)
            self.assertEqual(enriched.n_obs, panel.n_obs)


class CellPanelTests(unittest.TestCase):
    def _write_grid(self, directory):
        import xarray as xr

        times = np.array(
            np.datetime64("2019-11-20") + np.arange(20), dtype="datetime64[ns]"
        )
        lat = np.arange(66.0, 70.1, 1.0)    # 5
        lon = np.arange(-95.0, -89.9, 1.0)  # 6
        rng = np.random.default_rng(2)
        shape = (20, len(lat), len(lon))
        ds = xr.Dataset(
            {
                "u10": (("time", "latitude", "longitude"), rng.normal(0, 1, shape)),
                "v10": (("time", "latitude", "longitude"), rng.normal(0, 1, shape)),
                "swh": (("time", "latitude", "longitude"), rng.random(shape)),
                "sic": (("time", "latitude", "longitude"), rng.random(shape)),
            },
            coords={"time": times, "latitude": lat, "longitude": lon},
        )
        # One land cell: swh/sic missing for the whole window.
        ds["swh"].values[:, 0, 0] = np.nan
        ds["sic"].values[:, 0, 0] = np.nan
        path = pathlib.Path(directory) / "aligned_environment.nc"
        ds.to_netcdf(path)
        return path

    def test_build_cell_environment_filters_land(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = build_cell_environment(self._write_grid(tmp))
            self.assertEqual(env.unit_id.nunique(), 29)  # 30 cells minus land
            self.assertEqual(env.date.nunique(), 20)
            for col in ("u10", "v10", "swh", "sic"):
                self.assertIn(col, env.columns)

    def test_monthly_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            monthly = build_cell_environment(self._write_grid(tmp), freq="ME")
            self.assertEqual(monthly.date.nunique(), 2)  # Nov and Dec

    def test_monthly_aggregation_drops_empty_gap_bins(self):
        import xarray as xr

        with tempfile.TemporaryDirectory() as tmp:
            # Two daily blocks separated by a multi-year calendar gap.
            block1 = np.array(
                np.datetime64("2013-01-01") + np.arange(10),
                dtype="datetime64[ns]",
            )
            block2 = np.array(
                np.datetime64("2020-01-01") + np.arange(10),
                dtype="datetime64[ns]",
            )
            times = np.concatenate([block1, block2])
            lat = np.arange(66.0, 68.1, 1.0)
            lon = np.arange(10.0, 12.1, 1.0)
            shape = (len(times), len(lat), len(lon))
            ds = xr.Dataset(
                {
                    "u10": (("time", "latitude", "longitude"),
                            np.ones(shape)),
                    "v10": (("time", "latitude", "longitude"),
                            np.ones(shape)),
                    "swh": (("time", "latitude", "longitude"),
                            np.ones(shape)),
                    "sic": (("time", "latitude", "longitude"),
                            np.ones(shape)),
                },
                coords={"time": times, "latitude": lat, "longitude": lon},
            )
            path = pathlib.Path(tmp) / "gapped_grid.nc"
            ds.to_netcdf(path)

            monthly = build_cell_environment(
                path, freq="ME", active_only=False
            )
            # Only the two populated months survive; the gap months are dropped.
            self.assertEqual(monthly.date.nunique(), 2)
            labels = sorted(
                pd.to_datetime(monthly.date).dt.to_period("M").unique()
            )
            self.assertEqual([str(p) for p in labels],
                             ["2013-01", "2020-01"])

    def test_make_cell_panel_post_and_treated(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = build_cell_environment(self._write_grid(tmp))
            cells = sorted(env.unit_id.unique())
            panel = make_cell_panel(env, EVENT1, treated_cells=set(cells[:10]))
            # EVENT1 (2020-01-01) is after this window, so no post periods.
            self.assertEqual(panel.frame.post.sum(), 0)
            self.assertEqual(len(panel.treated_units), 10)
            self.assertTrue(panel.frame.y.isna().all())

    def test_outcome_merges_and_twfe_identifies_effect(self):
        @dataclass(frozen=True)
        class LocalEvent:
            event_date: str = "2019-11-25"

        with tempfile.TemporaryDirectory() as tmp:
            env = build_cell_environment(self._write_grid(tmp))
            cells = sorted(env.unit_id.unique())
            treated = set(cells[:12])
            event_date = pd.Timestamp("2019-11-25")
            rng = np.random.default_rng(8)
            outcome = env[["unit_id", "date"]].copy()
            active = outcome.unit_id.isin(treated) & (outcome.date >= event_date)
            outcome["y"] = rng.normal(0, 1, len(outcome)) + 2.0 * active
            panel = make_cell_panel(
                env, LocalEvent(), outcome=outcome, treated_cells=treated
            )
            self.assertFalse(panel.frame.y.isna().any())
            result = estimate_twfe(
                panel, control_columns=["u10", "v10", "swh", "sic"]
            )
            self.assertAlmostEqual(result.att, 2.0, delta=0.4)


if __name__ == "__main__":
    unittest.main()
