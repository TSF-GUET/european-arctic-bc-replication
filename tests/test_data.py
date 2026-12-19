"""Offline unit tests for the real-data ingestion layer (standard-library unittest)."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.data import (  # noqa: E402
    BunkerPriceLoader,
    DataConfig,
    Downloader,
    ERA5Loader,
    NSIDCLoader,
    ProgressReporter,
    align_to_daily_index,
    assess_concentration,
    assess_panel,
    build_aligned_environment,
    build_era5_request,
    build_environment_frame,
    check_time_continuity,
    concentration_filename,
    daily_mean,
    daterange,
    load_era5_dataset,
    load_nsidc_dataset,
    missing_fraction,
    WIND_VARIABLES,
    ARCOERA5Loader,
    convert_longitude_360_to_180,
    regrid_nsidc_to_era5,
    regional_daily_summary,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeDownloader:
    def __init__(self):
        self.calls = []

    def download(self, url, dest, force=False):
        self.calls.append((url, Path(dest), force))
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        return Path(dest)


class FakeCDS:
    def __init__(self):
        self.calls = []

    def retrieve(self, dataset, request, target):
        self.calls.append((dataset, request, target))
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        # Write a valid HDF5/NetCDF4 header so the loader's check passes.
        Path(target).write_bytes(b"\x89HDF\r\n\x1a\n")


def _config(root: str) -> DataConfig:
    return DataConfig(data_root=Path(root), start_year=2018, end_year=2019)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ConfigTests(unittest.TestCase):
    def test_nwp_bbox(self):
        region = DataConfig().region
        self.assertEqual(region.lat_min, 65.0)
        self.assertEqual(region.lon_max, -60.0)

    def test_earthdata_flag(self):
        config = DataConfig(
            data_root=Path(tempfile.mkdtemp()),
            earthdata_username="",
            earthdata_password="",
        )
        self.assertFalse(config.has_earthdata())


# ---------------------------------------------------------------------------
# NSIDC
# ---------------------------------------------------------------------------

class NSIDCTests(unittest.TestCase):
    def test_filename_and_url(self):
        with tempfile.TemporaryDirectory() as root:
            loader = NSIDCLoader(_config(root), FakeDownloader())
            day = date(2019, 3, 15)
            self.assertEqual(
                concentration_filename(day),
                "sic_psn25_20190315_F17_v06r00.nc",
            )
            self.assertTrue(loader.concentration_url(day).endswith(
                "/2019/sic_psn25_20190315_F17_v06r00.nc"
            ))

    def test_satellite_token_changes_in_2025(self):
        self.assertEqual(
            concentration_filename(date(2025, 1, 1)),
            "sic_psn25_20250101_am2_v06r00.nc",
        )

    def test_daterange_count(self):
        days = list(daterange(date(2019, 1, 1), date(2019, 1, 10)))
        self.assertEqual(len(days), 10)

    def test_download_range_dispatches_per_day(self):
        with tempfile.TemporaryDirectory() as root:
            fake = FakeDownloader()
            loader = NSIDCLoader(_config(root), fake)
            paths = loader.download_concentration_range(
                date(2019, 1, 1), date(2019, 1, 5)
            )
            self.assertEqual(len(fake.calls), 5)
            self.assertEqual(len(paths), 5)


# ---------------------------------------------------------------------------
# Downloader with mocked transport
# ---------------------------------------------------------------------------

class DownloaderTests(unittest.TestCase):
    def test_download_writes_and_caches(self):
        with tempfile.TemporaryDirectory() as root:
            config = _config(root)
            transport = httpx.MockTransport(
                lambda request: httpx.Response(200, content=b"netcdf-bytes")
            )
            client = httpx.Client(transport=transport)
            dest = Path(root) / "f.nc"
            with Downloader(config, client=client) as dl:
                self.assertEqual(dl.download("http://x/f.nc", dest), dest)
                self.assertEqual(dest.read_bytes(), b"netcdf-bytes")
                # Second call is served from cache without a new request.
                self.assertEqual(dl.download("http://x/f.nc", dest), dest)

    def test_401_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as root:
            config = _config(root)
            transport = httpx.MockTransport(
                lambda request: httpx.Response(401)
            )
            client = httpx.Client(transport=transport)
            dl = Downloader(config, client=client, retries=1)
            with self.assertRaises(RuntimeError):
                dl.download("http://x/f.nc", Path(root) / "f.nc")


# ---------------------------------------------------------------------------
# ERA5
# ---------------------------------------------------------------------------

class ERA5Tests(unittest.TestCase):
    def test_request_structure(self):
        config = _config(tempfile.mkdtemp())
        request = build_era5_request(2019, config, WIND_VARIABLES)
        self.assertEqual(request["year"], "2019")
        self.assertEqual(request["area"][0], config.region.lat_max)
        self.assertEqual(request["data_format"], "netcdf")
        self.assertEqual(request["download_format"], "unarchived")
        self.assertEqual(len(request["variable"]), 2)

    def test_download_year_uses_client(self):
        with tempfile.TemporaryDirectory() as root:
            cds = FakeCDS()
            loader = ERA5Loader(_config(root), client=cds)
            targets = loader.download_year(2019)
            # One retrieval each for wind and wave, each a single NetCDF.
            self.assertEqual(len(cds.calls), 2)
            self.assertEqual(len(targets), 2)
            self.assertTrue(all(target.exists() for target in targets))
            # Cached on the second call.
            loader.download_year(2019)
            self.assertEqual(len(cds.calls), 2)

    def test_concurrent_submits_all_jobs_and_caches(self):
        with tempfile.TemporaryDirectory() as root:
            cds = FakeCDS()
            loader = ERA5Loader(_config(root), client=cds)
            # Two years x two groups = four requests in one concurrent pass.
            paths, failures = loader.download_concurrent(
                max_workers=4, years=[2018, 2019]
            )
            self.assertEqual(failures, [])
            self.assertEqual(len(cds.calls), 4)
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(target.exists() for target in paths))
            # Re-running hits the cache, so no new requests are submitted.
            paths, failures = loader.download_concurrent(
                max_workers=4, years=[2018, 2019]
            )
            self.assertEqual(len(cds.calls), 4)
            self.assertEqual(failures, [])

    def test_sequential_processes_all_jobs_and_caches(self):
        with tempfile.TemporaryDirectory() as root:
            cds = FakeCDS()
            loader = ERA5Loader(_config(root), client=cds)
            paths, failures = loader.download_sequential(
                years=[2018, 2019], wait_seconds=0
            )
            self.assertEqual(failures, [])
            self.assertEqual(len(cds.calls), 4)
            self.assertEqual(len(paths), 4)
            # A cached rerun submits no new requests.
            paths, failures = loader.download_sequential(
                years=[2018, 2019], wait_seconds=0
            )
            self.assertEqual(len(cds.calls), 4)
            self.assertEqual(failures, [])

    def test_sequential_retries_transient_failure(self):
        class FlakyCDS:
            def __init__(self):
                self.calls = 0

            def retrieve(self, dataset, request, target):
                self.calls += 1
                if self.calls < 3:
                    raise ConnectionError("10054 reset")
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                Path(target).write_bytes(b"\x89HDF\r\n\x1a\n")

        with tempfile.TemporaryDirectory() as root:
            flaky = FlakyCDS()
            loader = ERA5Loader(_config(root), client=flaky)
            # Two jobs for 2018 (wind, wave); the first fails twice then wins.
            paths, failures = loader.download_sequential(
                years=[2018], wait_seconds=0, max_attempts=4
            )
            self.assertEqual(failures, [])
            self.assertEqual(len(paths), 2)
            self.assertEqual(flaky.calls, 4)

    def test_cancel_orphan_jobs_deletes_only_non_terminal(self):
        import http.server
        import json
        import threading

        deleted = []
        payload = {
            "jobs": [
                {"jobID": "a1", "status": "accepted"},
                {"jobID": "b2", "status": "running"},
                {"jobID": "c3", "status": "successful"},
            ]
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_DELETE(self):
                deleted.append(self.path)
                self.send_response(200)
                self.end_headers()

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as root:
                config = _config(root)
                config.cds_url = f"http://127.0.0.1:{port}"
                loader = ERA5Loader(config, client=FakeCDS())
                cancelled = loader._cancel_orphan_jobs()
                self.assertEqual(cancelled, 2)
                self.assertTrue(any(p.endswith("/a1") for p in deleted))
                self.assertTrue(any(p.endswith("/b2") for p in deleted))
                self.assertFalse(any(p.endswith("/c3") for p in deleted))
        finally:
            server.shutdown()
            server.server_close()


# ---------------------------------------------------------------------------
# ARCO (Google Cloud, anonymous Zarr)
# ---------------------------------------------------------------------------

def _fake_arco_group():
    import numpy as np
    import pandas as pd
    import zarr

    root = zarr.group()
    # Time is encoded as integer hours since the 1900 origin.
    origin = pd.Timestamp("1900-01-01")
    times = pd.date_range("2019-01-01", "2019-01-10 23:00", freq="h")
    hour_codes = ((times - origin) // pd.Timedelta(hours=1)).to_numpy()
    root.create_dataset("time", data=hour_codes)
    # The archive uses a decreasing latitude axis and 0..360 longitudes.
    root.create_dataset("latitude", data=np.linspace(80, 65, 61))
    root.create_dataset("longitude", data=np.linspace(230, 300, 281))
    rng = np.random.default_rng(0)
    shape = (times.size, 61, 281)
    root.create_dataset(
        "10m_u_component_of_wind", data=rng.normal(size=shape)
    )
    root.create_dataset(
        "10m_v_component_of_wind", data=rng.normal(size=shape)
    )
    root.create_dataset(
        "significant_height_of_combined_wind_waves_and_swell",
        data=rng.uniform(0.0, 5.0, size=shape),
    )
    return root


class ARCOTests(unittest.TestCase):
    def test_download_year_subsets_and_renames(self):
        from netCDF4 import Dataset

        with tempfile.TemporaryDirectory() as root:
            loader = ARCOERA5Loader(
                _config(root), group=_fake_arco_group()
            )
            wind_target, wave_target = loader.download_year(2019)
            self.assertTrue(wind_target.exists())
            self.assertTrue(wave_target.exists())
            with Dataset(wind_target) as wind:
                self.assertIn("u10", wind.variables)
                self.assertIn("v10", wind.variables)
            with Dataset(wave_target) as wave:
                self.assertIn("swh", wave.variables)

    def test_cached_year_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as root:
            loader = ARCOERA5Loader(
                _config(root), group=_fake_arco_group()
            )
            wind_target, _ = loader.download_year(2019)
            mtime = wind_target.stat().st_mtime_ns
            loader.download_year(2019)
            self.assertEqual(wind_target.stat().st_mtime_ns, mtime)

    def test_daily_sampling_selects_one_or_two_hours(self):
        from netCDF4 import Dataset

        with tempfile.TemporaryDirectory() as root:
            # Default: a single 12:00 sample per day over the 10 fake days.
            loader = ARCOERA5Loader(_config(root), group=_fake_arco_group())
            wind_target, _ = loader.download_year(2019)
            with Dataset(wind_target) as wind:
                self.assertEqual(wind.variables["u10"].shape[0], 10)

        with tempfile.TemporaryDirectory() as root:
            # Twice-daily sampling doubles the time points.
            loader = ARCOERA5Loader(
                _config(root), group=_fake_arco_group(),
                sample_hours=(0, 12),
            )
            wind_target, _ = loader.download_year(2019)
            with Dataset(wind_target) as wind:
                self.assertEqual(wind.variables["u10"].shape[0], 20)

    def test_fetch_slice_retries_429_then_succeeds(self):
        import time as time_mod

        from arctic_agent.data.arco import _fetch_slice

        class FlakyArray:
            def __init__(self):
                self.calls = 0

            def __getitem__(self, index):
                self.calls += 1
                if self.calls <= 3:
                    raise Exception("429 Too Many Requests")
                return np.zeros((1, 5, 5))

        flaky = FlakyArray()
        original_sleep = time_mod.sleep
        time_mod.sleep = lambda seconds: None
        try:
            result = _fetch_slice(
                flaky, 0, 0, 5, 0, 5, max_retries=6
            )
        finally:
            time_mod.sleep = original_sleep
        self.assertEqual(flaky.calls, 4)
        self.assertEqual(result.shape, (1, 5, 5))

    def test_fetch_slice_does_not_retry_other_errors(self):
        from arctic_agent.data.arco import _fetch_slice

        class BadArray:
            def __getitem__(self, index):
                raise ValueError("bad key")

        with self.assertRaises(ValueError):
            _fetch_slice(BadArray(), 0, 0, 1, 0, 1)


# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------

class QualityTests(unittest.TestCase):
    def test_missing_fraction(self):
        arr = np.array([0.1, 0.2, 255, 254])
        self.assertAlmostEqual(missing_fraction(arr), 0.5)

    def test_healthy_concentration_passes(self):
        arr = np.array([[0.1, 0.9], [0.5, 0.2]])
        self.assertTrue(assess_concentration(arr).passed)

    def test_time_continuity_detects_gap(self):
        dates = pd.to_datetime(["2019-01-01", "2019-01-03"])
        self.assertFalse(check_time_continuity(dates).passed)

    def test_panel_assessment(self):
        frame = pd.DataFrame({
            "unit_id": [1, 2], "time": [0, 1], "y": [1.0, 2.0],
            "treated": [True, False], "post": [False, True],
        })
        report = assess_panel(
            frame, {"unit_id", "time", "y", "treated", "post"}
        )
        self.assertTrue(report.passed)


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

class AlignmentTests(unittest.TestCase):
    def test_daily_index_alignment_with_gap(self):
        s1 = pd.Series(
            [0.5, 0.6],
            index=pd.to_datetime(["2019-01-01", "2019-01-02"]),
        )
        frame = align_to_daily_index(
            {"ice": s1}, date(2019, 1, 1), date(2019, 1, 3)
        )
        self.assertEqual(len(frame), 3)
        self.assertTrue(pd.isna(frame.iloc[2]["ice"]))

    def test_daily_mean_resample(self):
        frame = pd.DataFrame({
            "date": ["2019-01-01 00:00", "2019-01-01 12:00",
                     "2019-01-02 00:00"],
            "wind": [4.0, 6.0, 8.0],
        })
        result = daily_mean(frame, ["wind"])
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result.iloc[0]["wind"], 5.0)

    def test_environment_frame_merge(self):
        ice = pd.DataFrame({
            "date": pd.to_datetime(["2019-01-01", "2019-01-02"]),
            "conc": [0.4, 0.5],
        })
        frame = build_environment_frame(
            {"ice": ice}, date(2019, 1, 1), date(2019, 1, 2)
        )
        self.assertIn("ice_conc", frame.columns)
        self.assertEqual(len(frame), 2)


# ---------------------------------------------------------------------------
# Bunker prices
# ---------------------------------------------------------------------------

class BunkerTests(unittest.TestCase):
    def test_load_and_lookup(self):
        with tempfile.TemporaryDirectory() as root:
            csv_path = Path(root) / "bunker.csv"
            csv_path.write_text(
                "date,port,fuel,price\n"
                "2019-01-01,Rotterdam,VLSFO,600\n"
                "2019-02-01,Rotterdam,VLSFO,620\n",
                encoding="utf-8",
            )
            loader = BunkerPriceLoader(csv_path)
            self.assertEqual(loader.fuels(), ["VLSFO"])
            self.assertEqual(
                loader.price_on("2019-01-20", "VLSFO", "Rotterdam"), 600.0
            )

    def test_missing_column_raises(self):
        with tempfile.TemporaryDirectory() as root:
            csv_path = Path(root) / "bad.csv"
            csv_path.write_text("date,fuel,price\n2019-01-01,VLSFO,600\n",
                                encoding="utf-8")
            with self.assertRaises(ValueError):
                BunkerPriceLoader(csv_path)


# ---------------------------------------------------------------------------
# Grid alignment (xarray): longitude conversion and nearest-neighbour regrid
# ---------------------------------------------------------------------------
class GridAlignmentTests(unittest.TestCase):
    def setUp(self):
        import xarray as xr
        self.xr = xr

    def test_longitude_360_to_180(self):
        xr = self.xr
        lon360 = np.arange(230.0, 301.0, 10.0)
        values = np.arange(len(lon360), dtype=float)
        dataset = xr.Dataset(
            {"u10": (("longitude",), values)},
            coords={"longitude": lon360},
        )
        out = convert_longitude_360_to_180(dataset)
        result_lon = out["longitude"].values
        self.assertTrue(np.all(np.diff(result_lon) > 0))
        self.assertGreaterEqual(result_lon.min(), -180.0)
        self.assertLessEqual(result_lon.max(), 180.0)
        # The cell originally at 230 (value 0) is now located at -130.
        self.assertAlmostEqual(
            float(out["u10"].sel(longitude=-130.0).values), 0.0
        )

    def test_longitude_180_is_left_unchanged(self):
        xr = self.xr
        lon = np.arange(-130.0, -59.0, 10.0)
        dataset = xr.Dataset(
            {"u10": (("longitude",), np.ones(len(lon)))},
            coords={"longitude": lon},
        )
        out = convert_longitude_360_to_180(dataset)
        np.testing.assert_allclose(out["longitude"].values, lon)

    def test_regrid_uses_nearest_neighbour(self):
        xr = self.xr
        src_lat = np.arange(65.0, 80.1, 2.5)
        src_lon = np.arange(-130.0, -59.9, 2.5)
        lon2d, lat2d = np.meshgrid(src_lon, src_lat)
        rng = np.random.default_rng(0)
        concentration = rng.random((2, len(src_lat), len(src_lon)))
        nsidc = xr.Dataset(
            {"cdr_seaice_conc": (("time", "y", "x"), concentration)},
            coords={
                "nsidc_lat": (("y", "x"), lat2d),
                "nsidc_lon": (("y", "x"), lon2d),
                "time": np.array(
                    ["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"
                ),
            },
        )
        target_lat = np.arange(66.0, 79.1, 1.0)
        target_lon = np.arange(-128.0, -61.9, 2.0)
        era5 = xr.Dataset(coords={
            "latitude": target_lat, "longitude": target_lon
        })
        out = regrid_nsidc_to_era5(nsidc, era5)
        self.assertEqual(out.shape, (2, len(target_lat), len(target_lon)))
        self.assertEqual(out.name, "sic")
        self.assertEqual(out.dtype, np.float32)
        # Nearest neighbour copies source values without inventing new ones.
        # Use tolerance because the remapped result is stored as float32.
        source_flat = concentration.ravel()
        for value in np.unique(out.values.ravel()):
            self.assertTrue(
                np.any(np.isclose(source_flat, value, atol=1e-6)),
                f"remapped value {value} has no nearest source cell",
            )

    def test_regional_daily_summary(self):
        xr = self.xr
        dataset = xr.Dataset(
            {
                "u10": (("time", "latitude", "longitude"),
                        np.full((2, 3, 4), 2.0)),
                "sic": (("time", "latitude", "longitude"),
                        np.full((2, 3, 4), 0.5)),
            },
            coords={
                "time": np.array(
                    ["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"
                ),
                "latitude": [66.0, 67.0, 68.0],
                "longitude": [-100.0, -99.0, -98.0, -97.0],
            },
        )
        frame = regional_daily_summary(dataset)
        self.assertEqual(len(frame), 2)
        np.testing.assert_allclose(frame["u10"], [2.0, 2.0])
        np.testing.assert_allclose(frame["sic"], [0.5, 0.5])

    def test_progress_reporter_renders_and_closes(self):
        import io

        buf = io.StringIO()
        reporter = ProgressReporter(
            total=4, label="files", stream=buf, min_interval=0.0
        )
        for _ in range(4):
            reporter.update(1)
        reporter.close()
        output = buf.getvalue()
        self.assertIn("4/4", output)
        self.assertIn("100.0%", output)
        self.assertTrue(output.endswith("\n"))

    def test_load_era5_drives_progress_reporter(self):
        import io
        import xarray as xr

        with tempfile.TemporaryDirectory() as tmp:
            era_dir = Path(tmp)
            times = np.array(
                ["2020-01-01T12", "2020-01-02T12"], dtype="datetime64[ns]"
            )
            lat = np.arange(66.0, 70.1, 2.0)
            lon = np.arange(232.0, 236.1, 2.0)
            shape = (2, len(lat), len(lon))
            coords = {"time": times, "latitude": lat, "longitude": lon}
            xr.Dataset(
                {
                    "u10": (("time", "latitude", "longitude"), np.ones(shape)),
                    "v10": (("time", "latitude", "longitude"), np.ones(shape)),
                },
                coords=coords,
            ).to_netcdf(era_dir / "era5_nwp_wind_2020.nc")
            xr.Dataset(
                {"swh": (("time", "latitude", "longitude"), np.ones(shape))},
                coords=coords,
            ).to_netcdf(era_dir / "era5_nwp_wave_2020.nc")

            reporters = []

            def factory(label, total):
                reporter = ProgressReporter(
                    total, label=label, stream=io.StringIO(), min_interval=0.0
                )
                reporters.append((label, total, reporter))
                return reporter

            load_era5_dataset(era_dir, progress=factory)
            self.assertEqual(len(reporters), 1)
            label, total, reporter = reporters[0]
            self.assertEqual(total, 2)
            self.assertEqual(reporter.current, 2)
            self.assertTrue(reporter._closed)

    def test_load_era5_selects_prefix_and_keeps_east_longitude(self):
        import xarray as xr

        with tempfile.TemporaryDirectory() as tmp:
            era_dir = Path(tmp)
            times = np.array(["2013-01-01T12"], dtype="datetime64[ns]")
            eu_lat = np.arange(66.0, 68.1, 2.0)
            eu_lon = np.arange(6.0, 10.1, 2.0)
            eu_shape = (1, len(eu_lat), len(eu_lon))
            eu_coords = {"time": times, "latitude": eu_lat,
                         "longitude": eu_lon}
            xr.Dataset(
                {"u10": (("time", "latitude", "longitude"),
                         np.ones(eu_shape))},
                coords=eu_coords,
            ).to_netcdf(era_dir / "era5_euarc_wind_2013.nc")

            # Decoy NWP file on the 0..360 axis, which the euarc read must skip.
            nwp_lon = np.arange(230.0, 234.1, 2.0)
            nwp_shape = (1, len(eu_lat), len(nwp_lon))
            xr.Dataset(
                {"u10": (("time", "latitude", "longitude"),
                         np.zeros(nwp_shape))},
                coords={"time": times, "latitude": eu_lat,
                        "longitude": nwp_lon},
            ).to_netcdf(era_dir / "era5_nwp_wind_2013.nc")

            out = load_era5_dataset(era_dir, prefix="euarc")
            self.assertEqual(out.sizes["longitude"], len(eu_lon))
            # Positive east longitudes are preserved rather than rewritten.
            np.testing.assert_allclose(out["longitude"].values, eu_lon)
            np.testing.assert_allclose(out["u10"].values, np.ones(eu_shape))

    def test_load_nsidc_filters_by_year(self):
        import xarray as xr

        with tempfile.TemporaryDirectory() as tmp:
            ns_dir = Path(tmp)
            x = np.array([-100_000.0, 0.0])
            y = np.array([-100_000.0, 0.0])
            for year in (2013, 2014):
                t = np.array([f"{year}-01-01"], dtype="datetime64[ns]")
                data = np.full((1, len(y), len(x)), 0.5)
                xr.Dataset(
                    {"cdr_seaice_conc": (("time", "y", "x"), data)},
                    coords={"time": t, "x": x, "y": y},
                ).to_netcdf(
                    ns_dir / f"sic_psn25_{year}0101_F17_v06r00.nc"
                )

            out = load_nsidc_dataset(ns_dir, years=[2013])
            self.assertEqual(out.sizes["time"], 1)
            self.assertEqual(
                pd.Timestamp(out["time"].values[0]).year, 2013
            )
            self.assertIn("nsidc_lat", out.coords)
            np.testing.assert_allclose(out["cdr_seaice_conc"].values, 0.5)


if __name__ == "__main__":
    unittest.main()
