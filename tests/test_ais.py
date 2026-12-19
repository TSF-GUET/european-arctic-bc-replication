"""Offline unit tests for AIS ingestion and grid aggregation (standard unittest).

The tests exercise the real Parquet read and write path with temporary files,
so they validate the same code used on the HAIS extract without any network
access. Synthetic points are generated with the HAIS schema and snapped onto a
small cell environment whose identifiers match the DiD cell convention.
"""

from __future__ import annotations

import io
import pathlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.data import (  # noqa: E402
    HAISLoader,
    HAIS_REQUIRED_COLUMNS,
    OUTCOME_METRICS,
    aggregate_outcome,
    assign_grid_cells,
    build_ais_outcome,
    clean_ais_points,
    count_ais_entries,
    iter_ais_entries,
    stream_ais_outcome,
    load_ais_points,
    make_sample_hais_points,
)
from arctic_agent.data.ais import (  # noqa: E402
    HAIS_SPEED_COLUMN,
    _entry_logical_date,
)
from arctic_agent.did.data import _cell_id  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _raw_frame() -> pd.DataFrame:
    """A small raw frame with the HAIS schema, including bad rows."""
    return pd.DataFrame({
        "date_time_utc": [
            "2020-01-05 10:00:00", "2020-01-05 12:00:00",
            "2020-01-06 10:00:00", "2020-01-06 10:00:00",
            "2020-02-05 10:00:00", "2020-02-05 11:00:00",
        ],
        "mmsi": [257111111, 257111111, 257222222, 257222222,
                 257111111, 257111111],
        "longitude": [10.0, 10.02, 10.5, 10.5, 10.0, 181.0],
        "latitude": [75.0, 75.01, 75.5, 75.5, 75.0, 91.0],
        "speed_over_ground": [12.0, 12.5, 14.0, 14.0, 102.3, 11.0],
        "status": [0, 0, 0, 0, 0, 0],
        "msg_type": [1, 1, 1, 1, 1, 1],
    })


def _cell_env() -> pd.DataFrame:
    """A small monthly cell environment matching the DiD column convention."""
    rows = []
    for lat in [75.0, 75.5, 76.0]:
        for lon in [10.0, 10.5, 11.0]:
            for day in pd.date_range("2020-01-31", "2020-02-29", freq="ME"):
                rows.append({
                    "unit_id": _cell_id(
                        pd.Series([lat]), pd.Series([lon])
                    ).iloc[0],
                    "date": day,
                    "latitude": lat,
                    "longitude": lon,
                    "u10": 1.0,
                    "v10": 2.0,
                    "swh": 1.5,
                    "sic": 0.3,
                })
    return pd.DataFrame(rows)


def _write_parquet(directory: Path, frame: pd.DataFrame, name: str) -> Path:
    path = Path(directory) / name
    frame.to_parquet(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Loading and file discovery
# ---------------------------------------------------------------------------
class LoadTests(unittest.TestCase):
    def test_load_single_parquet(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_parquet(Path(tmp), _raw_frame(), "one.parquet")
            loaded = load_ais_points(path)
            self.assertEqual(len(loaded), len(_raw_frame()))
            for column in HAIS_REQUIRED_COLUMNS:
                self.assertIn(column, loaded.columns)

    def test_load_directory_concatenates_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            position = Path(tmp) / "position"
            position.mkdir()
            frame = _raw_frame()
            _write_parquet(position, frame.iloc[:3], "a.parquet")
            _write_parquet(position, frame.iloc[3:], "b.parquet")
            loaded = load_ais_points(position)
            self.assertEqual(len(loaded), len(frame))

    def test_load_glob(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_parquet(Path(tmp), _raw_frame(), "hais_2020.parquet")
            pattern = str(Path(tmp) / "hais_*.parquet")
            loaded = load_ais_points(pattern)
            self.assertEqual(len(loaded), len(_raw_frame()))

    def test_missing_source_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_ais_points(Path(tmp) / "missing")

    def test_missing_schema_column_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = _raw_frame().drop(columns=["mmsi"])
            path = _write_parquet(Path(tmp), bad, "bad.parquet")
            with self.assertRaises(ValueError):
                load_ais_points(path)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
class CleanTests(unittest.TestCase):
    def setUp(self):
        self.cleaned = clean_ais_points(_raw_frame())

    def test_date_column_added(self):
        self.assertIn("date", self.cleaned.columns)
        self.assertTrue(
            pd.api.types.is_datetime64_any_dtype(self.cleaned["date"])
        )

    def test_sentinel_coordinates_removed(self):
        # The 91/181 sentinel row is dropped.
        self.assertFalse(
            (self.cleaned["longitude"] >= 180).any()
        )
        self.assertFalse(
            (self.cleaned["latitude"] >= 90).any()
        )
        # One sentinel row and one exact duplicate are removed.
        self.assertEqual(len(self.cleaned), len(_raw_frame()) - 2)

    def test_unavailable_speed_is_missing(self):
        # 102.3 encodes "not available", not a real speed.
        sog = self.cleaned[HAIS_SPEED_COLUMN]
        physical = sog.dropna()
        self.assertTrue((physical <= 60).all())
        self.assertTrue(sog.isna().any())

    def test_bbox_filter(self):
        bbox = {"lon_min": 10.4, "lon_max": 11.0,
                "lat_min": 75.4, "lat_max": 76.0}
        clipped = clean_ais_points(_raw_frame(), bbox=bbox)
        self.assertTrue((clipped["longitude"] >= 10.4).all())
        self.assertTrue((clipped["latitude"] >= 75.4).all())


# ---------------------------------------------------------------------------
# Snapping and aggregation
# ---------------------------------------------------------------------------
class SnapAggregateTests(unittest.TestCase):
    def test_snap_returns_grid_coordinates(self):
        points = clean_ais_points(_raw_frame())
        grid_lat = [75.0, 75.5, 76.0]
        grid_lon = [10.0, 10.5, 11.0]
        cell_lat, cell_lon = assign_grid_cells(
            points, grid_lat, grid_lon
        )
        self.assertEqual(len(cell_lat), len(points))
        self.assertTrue(set(np.unique(cell_lat)).issubset(set(grid_lat)))
        self.assertTrue(set(np.unique(cell_lon)).issubset(set(grid_lon)))

    def test_daily_aggregation_metrics(self):
        points = clean_ais_points(_raw_frame())
        cell_lat, cell_lon = assign_grid_cells(
            points, [75.0, 75.5, 76.0], [10.0, 10.5, 11.0]
        )
        snapped = points.copy()
        snapped["unit_id"] = [
            _cell_id(pd.Series([la]), pd.Series([lo])).iloc[0]
            for la, lo in zip(cell_lat, cell_lon)
        ]
        daily = aggregate_outcome(snapped)
        for metric in ("n_messages", "n_vessels", "mean_sog", "median_sog"):
            self.assertIn(metric, daily.columns)
        self.assertEqual(daily["n_messages"].sum(), len(snapped))

    def test_monthly_vessel_count_is_not_summed(self):
        # One vessel reported on two days in the same month must count once.
        frame = pd.DataFrame({
            "date_time_utc": ["2020-01-05 10:00", "2020-01-20 10:00"],
            "mmsi": [257111111, 257111111],
            "longitude": [10.0, 10.0],
            "latitude": [75.0, 75.0],
            "speed_over_ground": [12.0, 13.0],
        })
        cleaned = clean_ais_points(frame)
        cleaned["unit_id"] = _cell_id(
            cleaned["latitude"], cleaned["longitude"]
        )
        monthly = aggregate_outcome(cleaned, freq="ME")
        self.assertEqual(len(monthly), 1)
        self.assertEqual(monthly["n_vessels"].iloc[0], 1)
        self.assertEqual(monthly["n_messages"].iloc[0], 2)
        # Monthly label is a clean month-end midnight.
        self.assertEqual(
            monthly["date"].iloc[0], pd.Timestamp("2020-01-31")
        )


# ---------------------------------------------------------------------------
# Full workflow and loader object
# ---------------------------------------------------------------------------
class OutcomeWorkflowTests(unittest.TestCase):
    def test_build_outcome_columns_and_alignment(self):
        cell_env = _cell_env()
        with tempfile.TemporaryDirectory() as tmp:
            position = Path(tmp) / "position"
            position.mkdir()
            _write_parquet(position, _raw_frame(), "hais_2020.parquet")
            outcome, daily = build_ais_outcome(
                position, cell_env, metric="mean_sog", freq="ME"
            )
        self.assertEqual(list(outcome.columns), ["unit_id", "date", "y"])
        # Every outcome date is a cell-environment date after alignment.
        self.assertTrue(
            set(outcome["date"]).issubset(set(cell_env["date"]))
        )
        self.assertIn("n_vessels", daily.columns)

    def test_unknown_metric_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            position = Path(tmp) / "position"
            position.mkdir()
            _write_parquet(position, _raw_frame(), "hais_2020.parquet")
            with self.assertRaises(ValueError):
                build_ais_outcome(
                    position, _cell_env(), metric="not_a_metric"
                )

    def test_hais_loader_build_outcome(self):
        cell_env = _cell_env()
        with tempfile.TemporaryDirectory() as tmp:
            position = Path(tmp) / "position"
            position.mkdir()
            _write_parquet(position, _raw_frame(), "hais_2020.parquet")
            loader = HAISLoader(position)
            # The sample points are near Svalbard, outside the default NWP box,
            # so an explicit matching bbox is supplied.
            bbox = {"lon_min": 9.0, "lon_max": 12.0,
                    "lat_min": 74.0, "lat_max": 77.0}
            outcome, daily = loader.build_outcome(
                cell_env, metric="n_vessels", freq="ME", bbox=bbox
            )
        self.assertEqual(list(outcome.columns), ["unit_id", "date", "y"])
        self.assertGreater(len(outcome), 0)


# ---------------------------------------------------------------------------
# Synthetic sample
# ---------------------------------------------------------------------------
class SampleTests(unittest.TestCase):
    def test_sample_schema_and_size(self):
        sample = make_sample_hais_points(
            n_vessels=10, start="2019-01-01", end="2019-02-28",
            reports_per_day=2,
        )
        for column in HAIS_REQUIRED_COLUMNS:
            self.assertIn(column, sample.columns)
        self.assertGreater(len(sample), 0)
        self.assertCountEqual(OUTCOME_METRICS, OUTCOME_METRICS)

    def test_sample_only_treated_region_slows_after_event(self):
        sample = make_sample_hais_points(
            n_vessels=20, start="2019-01-01", end="2020-12-31",
            treat_lon_threshold=13.0,
        )
        sample["ts"] = pd.to_datetime(sample["date_time_utc"])
        pre = sample[sample["ts"] < "2020-01-01"]
        post = sample[sample["ts"] >= "2020-01-01"]
        treated_pre = pre[pre["longitude"] >= 13.0][HAIS_SPEED_COLUMN].mean()
        treated_post = post[post["longitude"] >= 13.0][HAIS_SPEED_COLUMN].mean()
        control_pre = pre[pre["longitude"] < 13.0][HAIS_SPEED_COLUMN].mean()
        control_post = post[post["longitude"] < 13.0][HAIS_SPEED_COLUMN].mean()
        # Treated vessels slow down, control vessels stay at a similar level.
        self.assertLess(treated_post, treated_pre - 1.5)
        self.assertAlmostEqual(control_pre, control_post, delta=1.0)


# ---------------------------------------------------------------------------
# Streaming ingestion
# ---------------------------------------------------------------------------
class StreamingTests(unittest.TestCase):
    def _write_split_directory(self, tmp) -> Path:
        """Write the raw frame split by date across two parquet files.

        Real HAIS extracts use one file per day, so the January points and the
        February points are written separately rather than splitting a single day.
        """
        position = Path(tmp) / "position"
        position.mkdir()
        frame = _raw_frame()
        _write_parquet(position, frame.iloc[:4], "a.parquet")
        _write_parquet(position, frame.iloc[4:], "b.parquet")
        return position

    def test_iter_entries_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            position = self._write_split_directory(tmp)
            labels = [label for label, _ in iter_ais_entries(position)]
            self.assertEqual(len(labels), 2)
            self.assertEqual(count_ais_entries(position), 2)

    def test_stream_monthly_matches_build(self) -> None:
        cell_env = _cell_env()
        with tempfile.TemporaryDirectory() as tmp:
            position = self._write_split_directory(tmp)
            s_out, _ = stream_ais_outcome(
                position, cell_env, metric="n_vessels", freq="ME"
            )
            b_out, _ = build_ais_outcome(
                position, cell_env, metric="n_vessels", freq="ME"
            )
        self.assertEqual(len(s_out), len(b_out))
        merged = s_out.merge(
            b_out, on=["unit_id", "date"], suffixes=("_s", "_b")
        )
        self.assertEqual(len(merged), len(s_out))
        self.assertTrue((merged.y_s == merged.y_b).all())

    def test_stream_reduced_counts_and_mean_speed(self) -> None:
        cell_env = _cell_env()
        with tempfile.TemporaryDirectory() as tmp:
            position = self._write_split_directory(tmp)
            _, reduced = stream_ais_outcome(
                position, cell_env, metric="n_vessels", freq="ME"
            )
        u_a = _cell_id(pd.Series([75.0]), pd.Series([10.0])).iloc[0]
        u_b = _cell_id(pd.Series([75.5]), pd.Series([10.5])).iloc[0]
        by_key = reduced.set_index(["unit_id", "date"])

        # January, cell A: two reports from one vessel, mean of the two valid speeds.
        jan = pd.Timestamp("2020-01-31")
        self.assertEqual(by_key.loc[(u_a, jan), "n_messages"], 2)
        self.assertEqual(by_key.loc[(u_a, jan), "n_vessels"], 1)
        self.assertAlmostEqual(by_key.loc[(u_a, jan), "mean_sog"], 12.25)

        # February, cell A: one report whose speed is unavailable, so mean is NaN.
        feb = pd.Timestamp("2020-02-29")
        self.assertEqual(by_key.loc[(u_a, feb), "n_messages"], 1)
        self.assertEqual(by_key.loc[(u_a, feb), "n_vessels"], 1)
        self.assertTrue(pd.isna(by_key.loc[(u_a, feb), "mean_sog"]))

        # January, cell B: one report from a different vessel.
        self.assertEqual(by_key.loc[(u_b, jan), "n_messages"], 1)
        self.assertEqual(by_key.loc[(u_b, jan), "n_vessels"], 1)
        self.assertAlmostEqual(by_key.loc[(u_b, jan), "mean_sog"], 14.0)

    def test_stream_reads_from_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "mini.zip"
            frame = _raw_frame()
            with zipfile.ZipFile(zip_path, "w") as archive:
                for i, sub in enumerate(
                    [frame.iloc[:3], frame.iloc[3:]]
                ):
                    buffer = io.BytesIO()
                    sub.to_parquet(buffer)
                    archive.writestr(
                        f"position/h{i}.parquet", buffer.getvalue()
                    )
            self.assertEqual(count_ais_entries(zip_path), 2)
            outcome, reduced = stream_ais_outcome(
                zip_path, _cell_env(), metric="n_vessels", freq="ME"
            )
        self.assertEqual(list(outcome.columns), ["unit_id", "date", "y"])
        self.assertGreater(len(outcome), 0)

    def test_stream_rejects_median_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            position = self._write_split_directory(tmp)
            with self.assertRaises(ValueError):
                stream_ais_outcome(
                    position, _cell_env(), metric="median_sog", freq="ME"
                )

    def test_entry_logical_date_parsing(self) -> None:
        self.assertEqual(
            str(_entry_logical_date(
                "position/hais_2021-01-01.snappy.parquet"
            )),
            "2021-01-01",
        )
        self.assertIsNone(_entry_logical_date("position/no_date.parquet"))

    def test_dedupe_skips_duplicate_day_across_zips(self) -> None:
        dup = pd.DataFrame({
            "date_time_utc": ["2020-01-05 10:00:00",
                              "2020-01-05 11:00:00"],
            "mmsi": [257111111, 257111111],
            "longitude": [10.0, 10.0],
            "latitude": [75.0, 75.0],
            "speed_over_ground": [12.0, 14.0],
        })
        with tempfile.TemporaryDirectory() as tmp:
            zips = []
            for suffix in ("a", "b"):
                zip_path = Path(tmp) / f"{suffix}.zip"
                buffer = io.BytesIO()
                dup.to_parquet(buffer)
                with zipfile.ZipFile(zip_path, "w") as archive:
                    archive.writestr(
                        "position/hais_2020-01-05.snappy.parquet",
                        buffer.getvalue(),
                    )
                zips.append(zip_path)

            _, deduped = stream_ais_outcome(
                zips, _cell_env(), metric="n_vessels", freq="ME",
                dedupe_entries=True,
            )
            _, counted = stream_ais_outcome(
                zips, _cell_env(), metric="n_vessels", freq="ME",
                dedupe_entries=False,
            )

        u_a = _cell_id(pd.Series([75.0]), pd.Series([10.0])).iloc[0]
        jan = pd.Timestamp("2020-01-31")
        d_row = deduped.set_index(["unit_id", "date"]).loc[(u_a, jan)]
        c_row = counted.set_index(["unit_id", "date"]).loc[(u_a, jan)]

        # Deduplication keeps the single day's two reports and one vessel.
        self.assertEqual(d_row["n_messages"], 2)
        self.assertEqual(d_row["n_vessels"], 1)
        self.assertEqual(d_row["speed_count"], 2)
        self.assertAlmostEqual(d_row["mean_sog"], 13.0)

        # Without dedupe the identical day is counted twice.
        self.assertEqual(c_row["n_messages"], 4)
        self.assertEqual(c_row["speed_count"], 4)
        self.assertAlmostEqual(c_row["mean_sog"], 13.0)


if __name__ == "__main__":
    unittest.main()
