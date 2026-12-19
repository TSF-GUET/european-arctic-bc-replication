"""Fast ERA5 access via the public Google Cloud ARCO-ERA5 Zarr archive.

This loader is a queue-free alternative to the Copernicus CDS API. The public
bucket is read anonymously over HTTPS, and only the NWP bounding box and the
three required variables are requested.

The archive is opened with Zarr's native consolidated reader rather than
``xarray.open_zarr``. This deliberately avoids a fragile coupling between the
xarray and zarr release lines, because recent xarray versions pass a
``zarr_format`` argument that older zarr releases do not accept. Xarray is
then used only for the stable ``Dataset`` construction and NetCDF writing
steps. The consolidated metadata lists every array, so no GCS directory
listing is required; this matters because a generic HTTPS mapper cannot list
GCS prefixes.

Sampling strategy. Each Zarr chunk is a whole global grid for one time step,
so a regional subset still transfers the globe and hourly sampling would be
wasteful for a daily-scale study. The loader therefore takes one (or a few)
fixed hours per day through a discrete integer index rather than every hour,
which keeps the queue-free transfer bounded. Pass ``sample_hours=(0, 12)`` to
match the twice-daily CDS sampling; the default is the single 12:00 analysis.

The selected time steps are fetched over several parallel connections rather
than one sequential stream, because a single HTTPS connection does not
saturate the available bandwidth. This applies the multi-connection idea of
a download manager while keeping the output as a ready-to-use NetCDF subset.

The output files use the same names and short variable names as
:class:`~arctic_agent.data.era5.ERA5Loader` (u10/v10 and swh), so downstream
alignment and verification code can consume either backend unchanged.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig

ARCO_URL = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/"
    "ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)
# The archive encodes time as integer hours relative to this origin.
TIME_ORIGIN = pd.Timestamp("1900-01-01")

# Long names in the Zarr store mapped to the short names saved in NetCDF.
WIND_STORE_VARS = {
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
}
WAVE_STORE_VARS = {
    "significant_height_of_combined_wind_waves_and_swell": "swh",
}


def _is_valid_netcdf(target: Path) -> bool:
    if not target.exists() or target.stat().st_size == 0:
        return False
    with open(target, "rb") as handle:
        header = handle.read(4)
    return header.startswith(b"\x89HDF") or header.startswith(b"CDF")


# Representative compressed size of one whole-globe time chunk for each
# variable. The exact bytes vary slightly per chunk, so these are display
# estimates used for the live rate and ETA rather than an exact byte count.
_EST_CHUNK_BYTES = {
    "10m_u_component_of_wind": 3_330_534,
    "10m_v_component_of_wind": 3_345_731,
    "significant_height_of_combined_wind_waves_and_swell": 1_737_462,
}


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


# Status/network conditions that are safe to retry after a short backoff.
_RETRYABLE_MARKERS = (
    "429", "too many requests", "timeout", "timed out", "connection reset",
    "connection aborted", "connection broken", "server disconnected",
    "reset by peer", "502", "503", "504", "temporarily",
)


def _is_retryable(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _RETRYABLE_MARKERS)


def _fetch_slice(array, t, la0, la1, lo0, lo1, max_retries: int = 6):
    """Read one time slice, backing off and retrying transient HTTP failures.

    GCS returns 429 when anonymous requests arrive too quickly, and long
    transfers occasionally hit a reset or a timeout. Such a condition affects
    only one chunk, so it is retried here with exponential backoff rather
    than cancelling the whole variable.
    """
    for attempt in range(max_retries):
        try:
            return array[t:t + 1, la0:la1, lo0:lo1]
        except Exception as exc:
            if attempt == max_retries - 1 or not _is_retryable(exc):
                raise
            delay = min(30.0, 2.0 ** attempt) + random.uniform(0.0, 1.0)
            print(
                f"      chunk {t}: rate/network limit, retry "
                f"{attempt + 1}/{max_retries} in {delay:.0f}s ({exc})",
                flush=True,
            )
            time.sleep(delay)


class _Progress:
    """Single-line, carriage-return progress bar with transfer rate and ETA."""

    def __init__(self, label, total, chunk_bytes):
        self.label = label
        self.total = max(1, total)
        self.chunk_bytes = chunk_bytes
        self.done = 0
        self.start = time.time()
        self._last_print = self.start
        self._last_done = 0
        self._last_time = self.start

    def tick(self):
        self.done += 1
        now = time.time()
        if self.done >= self.total or now - self._last_print >= 0.5:
            self._render(now)
            self._last_print = now

    def _render(self, now):
        elapsed = now - self.start
        received = self.done * self.chunk_bytes
        avg_mbps = received / elapsed / 1e6 if elapsed > 0 else 0.0
        window = now - self._last_time
        inst_mbps = (
            (self.done - self._last_done) * self.chunk_bytes / window / 1e6
            if window > 0 else 0.0
        )
        fraction = self.done / self.total
        eta = (
            (self.total - self.done) * self.chunk_bytes
            / (received / elapsed)
            if received > 0 and elapsed > 0 else 0.0
        )
        width = 24
        filled = int(round(width * fraction))
        bar = ("=" * max(0, filled - 1) + ">") if filled > 0 else ""
        bar = (bar + " " * width)[:width]
        line = (
            f"\r{self.label} [{bar}] {self.done}/{self.total} "
            f"{fraction * 100:5.1f}% | {inst_mbps:6.2f} MB/s now "
            f"(avg {avg_mbps:6.2f}) | ETA {_fmt_duration(eta)}"
        )
        print(line, end="", flush=True)
        self._last_time = now
        self._last_done = self.done
        if self.done >= self.total:
            print(flush=True)


class ARCOERA5Loader:
    """Read ERA5 subsets from the anonymous Google Cloud ARCO archive."""

    def __init__(self, config: DataConfig, group=None, sample_hours=(12,),
                 max_workers: int = 8, region=None, name_prefix: str = "nwp"):
        self._config = config
        self._group = group
        self._sample_hours = tuple(sample_hours)
        self._max_workers = max_workers
        # A caller may supply a different bounding box; the default keeps the
        # original Northwest Passage region and file names.
        self._region = region if region is not None else config.region
        self._prefix = name_prefix
        self._dir = config.subdir("era5")

    def wind_path(self, year: int) -> Path:
        return self._dir / f"era5_{self._prefix}_wind_{year}.nc"

    def wave_path(self, year: int) -> Path:
        return self._dir / f"era5_{self._prefix}_wave_{year}.nc"

    def _open(self):
        if self._group is not None:
            return self._group
        try:
            import fsspec
            import zarr
        except ImportError as exc:
            raise RuntimeError(
                "Fast ARCO ERA5 access requires the optional 'zarr' and "
                "'fsspec' packages (pip install 'zarr>=2.18,<3' fsspec)."
            ) from exc
        mapper = fsspec.get_mapper(ARCO_URL)
        return zarr.open_consolidated(mapper, mode="r")

    def _index_box(self, group, year: int):
        region = self._region
        # Integer-hour time axis decoded against the fixed origin.
        times = TIME_ORIGIN + pd.to_timedelta(group["time"][:], unit="h")

        # One (or a few) fixed analysis hour per day, selected discretely.
        days = pd.date_range(
            pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31), freq="D"
        )
        wanted = pd.DatetimeIndex(
            day + pd.Timedelta(hours=hour)
            for day in days
            for hour in self._sample_hours
        )
        t_index = np.where(times.isin(wanted))[0]

        lat_all = group["latitude"][:]
        lon_all = group["longitude"][:]
        # Latitude is decreasing (90 -> -90); longitude is 0..360 increasing.
        lat_index = np.where(
            (lat_all >= region.lat_min) & (lat_all <= region.lat_max)
        )[0]
        lon_min = region.lon_min % 360
        lon_max = region.lon_max % 360
        lon_index = np.where((lon_all >= lon_min) & (lon_all <= lon_max))[0]
        return times, t_index, lat_all, lat_index, lon_all, lon_index

    def _read_concurrent(self, group, store_name: str, short_name: str,
                         year: int, t_index,
                         la0: int, la1: int, lo0: int, lo1: int):
        """Fetch the discrete time slices in parallel and stack them.

        A single HTTPS connection does not saturate the available bandwidth,
        so each selected time step is read in its own worker thread. A progress
        bar is updated as chunks complete, so the current variable, transfer
        rate and remaining time are always visible.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        array = group[store_name]
        chunk_bytes = _EST_CHUNK_BYTES.get(store_name, 3_300_000)
        progress = _Progress(
            f"      {year} {short_name}", len(t_index), chunk_bytes
        )
        workers = max(1, min(self._max_workers, len(t_index)))
        rows = [None] * len(t_index)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_fetch_slice, array, t, la0, la1, lo0, lo1): i
                for i, t in enumerate(t_index)
            }
            for future in as_completed(futures):
                rows[futures[future]] = future.result()
                progress.tick()
        return np.concatenate(rows, axis=0)

    def _build_frame(self, group, rename: dict, year: int):
        import xarray as xr

        times, t_index, lat_all, lat_index, lon_all, lon_index = (
            self._index_box(group, year)
        )
        la0, la1 = lat_index[0], lat_index[-1] + 1
        lo0, lo1 = lon_index[0], lon_index[-1] + 1

        variables = {}
        for store_name, short_name in rename.items():
            # Discrete time points fetched concurrently plus continuous spatial
            # slices; only the chunks for the selected hours are transferred.
            array = self._read_concurrent(
                group, store_name, short_name, year, t_index,
                la0, la1, lo0, lo1,
            )
            # Reverse the decreasing latitude axis to an increasing 65 -> 80.
            variables[short_name] = (
                ("time", "latitude", "longitude"), array[:, ::-1, :]
            )
        return xr.Dataset(
            variables,
            coords={
                "time": times[t_index].values,
                "latitude": lat_all[lat_index][::-1],
                "longitude": lon_all[lon_index],
            },
        )

    def _save_group(self, group, rename: dict, year: int, target: Path,
                    force: bool) -> Path:
        if target.exists() and not force:
            if _is_valid_netcdf(target):
                return target
            target.unlink()
        frame = self._build_frame(group, rename, year)
        frame.to_netcdf(target)
        if not _is_valid_netcdf(target):
            target.unlink(missing_ok=True)
            raise RuntimeError(
                f"ARCO ERA5 write for {target.name} did not produce a valid "
                "NetCDF file; rerun to retry."
            )
        return target

    def download_year(self, year: int, force: bool = False) -> list[Path]:
        group = self._open()
        wind = self._save_group(
            group, WIND_STORE_VARS, year, self.wind_path(year), force
        )
        wave = self._save_group(
            group, WAVE_STORE_VARS, year, self.wave_path(year), force
        )
        return [wind, wave]

    def download_study_window(self, force: bool = False) -> list[Path]:
        group = self._open()
        paths = []
        years = list(range(self._config.start_year,
                           self._config.end_year + 1))
        for year_index, year in enumerate(years, start=1):
            print(f"   --- Year {year} ({year_index}/{len(years)}) ---")
            paths.append(
                self._save_group(
                    group, WIND_STORE_VARS, year,
                    self.wind_path(year), force,
                )
            )
            paths.append(
                self._save_group(
                    group, WAVE_STORE_VARS, year,
                    self.wave_path(year), force,
                )
            )
        return paths
