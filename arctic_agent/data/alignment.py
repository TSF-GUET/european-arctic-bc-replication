"""Time and grid alignment of heterogeneous environmental observations.

Different sources arrive on different grids and cadences. The pandas helpers
resample irregular observations onto a single daily index. The xarray helpers
then reconcile the two spatial grids: ERA5 is a regular lat/lon grid whose
longitude is stored on a 0..360 axis, whereas NSIDC sea-ice concentration is
on the 25 km polar-stereographic grid (EPSG:3411) with x/y projection
coordinates. The NSIDC grid is geolocated with pyproj and remapped onto the
ERA5 grid with a nearest-neighbour tree, so the final environment frame has
one consistent daily time axis and one regular lat/lon grid.
"""

from __future__ import annotations

import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# Standard EPSG code for the NSIDC 25 km polar-stereographic north grid.
NSIDC_POLAR_STEREO_NORTH_EPSG = 3411
# Regular latitude/longitude coordinate reference system.
WGS84_EPSG = 4326
# Physical concentration range; values outside are land/missing flags.
CONCENTRATION_MIN = 0.0
CONCENTRATION_MAX = 1.0


# ---------------------------------------------------------------------------
# Pandas helpers: daily time alignment (kept for the existing pipeline)
# ---------------------------------------------------------------------------
def daily_mean(frame: pd.DataFrame, value_cols: list[str],
               time_col: str = "date") -> pd.DataFrame:
    """Resample an hourly/irregular frame to calendar-day means."""
    data = frame.copy()
    data[time_col] = pd.to_datetime(data[time_col])
    return (
        data.set_index(time_col)[value_cols]
        .resample("D")
        .mean()
        .reset_index()
    )


def align_to_daily_index(
    series_map: dict[str, pd.Series],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Join named series onto one continuous daily index.

    Each input series is indexed by timestamp. The output reindexes every
    series to the same daily range and keeps NaN where a source has no
    observation, rather than silently dropping those days.
    """
    index = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    joined = pd.DataFrame(index=index)
    for name, series in series_map.items():
        ready = series.copy()
        ready.index = pd.to_datetime(ready.index)
        joined[name] = ready.reindex(index)
    return joined.reset_index().rename(columns={"index": "date"})


def build_environment_frame(
    daily_frames: dict[str, pd.DataFrame],
    start: date,
    end: date,
    date_col: str = "date",
) -> pd.DataFrame:
    """Merge several daily frames on the date column over the study window."""
    index = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    result = pd.DataFrame({date_col: index})
    for label, frame in daily_frames.items():
        data = frame.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data = data.set_index(date_col).add_prefix(f"{label}_").reset_index()
        result = result.merge(data, on=date_col, how="left")
    return result


# ---------------------------------------------------------------------------
# xarray helpers: longitude conversion and grid reconciliation
# ---------------------------------------------------------------------------
class ProgressReporter:
    """Minimal console progress bar with no third-party dependency.

    The bar redraws on one line with a carriage return and throttles redraws
    by elapsed time, so opening thousands of files does not flood the console.
    Pass a reporter factory to the loaders to monitor long-running reads.
    """

    def __init__(self, total: int, label: str = "", width: int = 28,
                 stream=None, min_interval: float = 0.2):
        self.total = max(int(total), 1)
        self.label = label
        self.width = width
        self.stream = stream if stream is not None else sys.stdout
        self.min_interval = min_interval
        self.current = 0
        self._last_draw = 0.0
        self._closed = False

    def update(self, amount: int = 1) -> None:
        self.current = min(self.current + amount, self.total)
        now = time.monotonic()
        if self.current >= self.total or now - self._last_draw >= self.min_interval:
            self._draw()
            self._last_draw = now

    def close(self) -> None:
        if self._closed:
            return
        if self.current < self.total:
            self.current = self.total
            self._draw()
        self.stream.write("\n")
        self.stream.flush()
        self._closed = True

    def _draw(self) -> None:
        fraction = self.current / self.total
        filled = int(self.width * fraction)
        bar = "#" * filled + "-" * (self.width - filled)
        self.stream.write(
            f"\r  {self.label} [{bar}] {self.current}/{self.total} "
            f"({fraction * 100:5.1f}%)"
        )
        self.stream.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def convert_longitude_360_to_180(dataset, lon_name: str = "longitude"):
    """Convert a 0..360 longitude axis to -180..180 and sort it.

    The coordinate values are reassigned positionally, so the data attached to
    each cell are preserved; the axis is then sorted into ascending order.
    """
    result = dataset.copy()
    longitude = result[lon_name]
    if float(longitude.min()) >= 0.0 and float(longitude.max()) > 180.0:
        new_longitude = ((longitude + 180) % 360) - 180
        result = result.assign_coords({lon_name: new_longitude})
        result = result.sortby(lon_name)
    return result


def _open_and_combine(files: list[Path], progress=None,
                      label: str = "opening files"):
    """Open files eagerly and combine them by coordinates, without dask.

    ``progress`` is an optional callable ``(label, total) -> reporter``; the
    reporter exposes ``update()`` and ``close()`` and is driven once per file.
    """
    import xarray as xr

    reporter = progress(label, len(files)) if progress else None
    datasets = []
    for path in files:
        datasets.append(xr.open_dataset(path))
        if reporter is not None:
            reporter.update(1)
    try:
        # Real per-day files carry global attributes (e.g. date_created,
        # time_coverage_start) that differ across files, so the default
        # 'no_conflicts' would raise. Drop those conflicting attributes while
        # keeping the shared ones, and pin compat/data_vars explicitly to opt
        # into fixed behaviour and avoid the combine-related FutureWarnings.
        return xr.combine_by_coords(
            datasets,
            compat="no_conflicts",
            data_vars="minimal",
            combine_attrs="drop_conflicts",
        )
    finally:
        for dataset in datasets:
            dataset.close()
        if reporter is not None:
            reporter.close()


def load_era5_dataset(era5_dir: str | Path, years=None, progress=None,
                      prefix: str = "nwp"):
    """Open and merge the ERA5 wind/wave files, then convert the longitude.

    ``prefix`` selects the file family: the original Northwest Passage files
    use ``nwp`` and the European Arctic ARCO files use ``euarc``. The European
    box already stores positive east longitudes (6..25.5), so the 360-to-180
    conversion is a no-op there and only rewrites the 0..360 NWP axis.
    """
    era5_dir = Path(era5_dir)
    if years is None:
        files = sorted(era5_dir.glob(f"era5_{prefix}_*.nc"))
    else:
        files = []
        for year in years:
            files.extend(sorted(era5_dir.glob(f"era5_{prefix}_*_{year}.nc")))
        files = sorted(set(files))
    if not files:
        raise FileNotFoundError(
            f"No ERA5 NetCDF files found under {era5_dir} "
            f"(prefix '{prefix}')"
        )
    dataset = _open_and_combine(files, progress=progress, label="ERA5 files")
    return convert_longitude_360_to_180(dataset)


def nsidc_grid_latlon(x, y):
    """Transform NSIDC x/y projection coordinates (metres) to 2D lat/lon."""
    try:
        import pyproj
    except ImportError as exc:
        raise RuntimeError(
            "Aligning NSIDC data requires the 'pyproj' package "
            "(pip install pyproj)."
        ) from exc

    source = pyproj.CRS.from_epsg(NSIDC_POLAR_STEREO_NORTH_EPSG)
    target = pyproj.CRS.from_epsg(WGS84_EPSG)
    transformer = pyproj.Transformer.from_crs(source, target, always_xy=True)
    x_grid, y_grid = np.meshgrid(np.asarray(x), np.asarray(y))
    lon2d, lat2d = transformer.transform(x_grid, y_grid)
    return lat2d, lon2d


def _nsidc_file_year(path: Path) -> int | None:
    """Extract the four-digit year from a daily NSIDC file name."""
    match = re.search(r"_(\d{4})\d{4}_", path.name)
    return int(match.group(1)) if match else None


def load_nsidc_dataset(nsidc_dir: str | Path,
                       variable: str = "cdr_seaice_conc",
                       pattern: str = "**/sic_psn25_*.nc",
                       progress=None, years=None):
    """Open the daily NSIDC files, clear non-physical flags, and add lat/lon.

    ``years`` optionally restricts the read to a set of calendar years. The
    full archive holds several thousand daily files, so filtering by year keeps
    the European Arctic build bounded instead of opening the whole tree.
    """
    import xarray as xr

    nsidc_dir = Path(nsidc_dir)
    files = sorted(nsidc_dir.glob(pattern))
    if years is not None:
        wanted_years = {int(year) for year in years}
        files = [p for p in files if _nsidc_file_year(p) in wanted_years]
    if not files:
        raise FileNotFoundError(
            f"No NSIDC files found under {nsidc_dir}"
            + (f" for years {sorted(years)}" if years is not None else "")
        )
    dataset = _open_and_combine(files, progress=progress, label="NSIDC files")

    # Land and missing flags lie outside the physical 0..1 range.
    values = dataset[variable]
    physical = (values >= CONCENTRATION_MIN) & (values <= CONCENTRATION_MAX)
    dataset = dataset.assign({variable: values.where(physical)})

    lat2d, lon2d = nsidc_grid_latlon(dataset["x"].values, dataset["y"].values)
    dataset = dataset.assign_coords(
        nsidc_lat=(("y", "x"), lat2d),
        nsidc_lon=(("y", "x"), lon2d),
    )
    return dataset


def _unit_vectors(lat, lon):
    """Return unit-sphere xyz vectors so nearest neighbours are not distorted."""
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    return np.column_stack([
        np.cos(lat_rad) * np.cos(lon_rad),
        np.cos(lat_rad) * np.sin(lon_rad),
        np.sin(lat_rad),
    ])


def regrid_nsidc_to_era5(nsidc_dataset, era5_dataset,
                         variable: str = "cdr_seaice_conc"):
    """Remap NSIDC ice concentration onto the ERA5 grid by nearest neighbour.

    A spatial tree is built once over the fixed NSIDC grid, and the same
    nearest-neighbour index is then applied to every time step. Nearest
    neighbour is used rather than linear interpolation because concentration
    is a bounded fraction and interpolation could invent in-between values.
    """
    from scipy.spatial import cKDTree
    import xarray as xr

    lat2d = nsidc_dataset["nsidc_lat"].values
    lon2d = nsidc_dataset["nsidc_lon"].values
    valid = ~np.isnan(lat2d)
    tree = cKDTree(_unit_vectors(lat2d[valid], lon2d[valid]))

    target_lat = era5_dataset["latitude"].values
    target_lon = era5_dataset["longitude"].values
    lon_grid, lat_grid = np.meshgrid(target_lon, target_lat)
    target_vectors = _unit_vectors(lat_grid.ravel(), lon_grid.ravel())
    _, subset_index = tree.query(target_vectors)

    # Translate the valid-subset index back to full flattened grid positions.
    full_index = np.flatnonzero(valid.reshape(-1))
    nearest = full_index[subset_index]

    concentration = np.asarray(nsidc_dataset[variable].values)
    n_time = concentration.shape[0]
    flat = concentration.reshape(n_time, -1)
    remapped = flat[:, nearest].reshape(
        n_time, len(target_lat), len(target_lon)
    )
    return xr.DataArray(
        remapped.astype("float32"),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": nsidc_dataset["time"].values,
            "latitude": target_lat,
            "longitude": target_lon,
        },
        name="sic",
    )


def build_aligned_environment(era5_dir: str | Path, nsidc_dir: str | Path,
                              start: date | None = None,
                              end: date | None = None,
                              progress=None, prefix: str = "nwp",
                              years=None):
    """Load both sources, reconcile the grids, and align them on calendar days.

    The output dataset uses the regular ERA5 lat/lon grid and one daily time
    axis, with u10, v10, swh from ERA5 and sic from NSIDC. ``prefix`` selects
    the ERA5 file family and ``years`` restricts both sources to the same
    calendar years, so the European build reads only ``euarc`` files.
    ``progress`` is an optional reporter factory forwarded to the file loaders.
    """
    import xarray as xr

    era5 = load_era5_dataset(era5_dir, progress=progress, prefix=prefix,
                             years=years)
    nsidc = load_nsidc_dataset(nsidc_dir, progress=progress, years=years)
    sic = regrid_nsidc_to_era5(nsidc, era5)

    # Normalise both timestamps to the calendar day before joining.
    era5 = era5.assign_coords(time=era5["time"].dt.floor("D"))
    sic = sic.assign_coords(time=xr.DataArray(
        pd.to_datetime(sic["time"].values).floor("D"), dims="time"
    ))
    merged = xr.merge([era5, sic], join="inner",
                      combine_attrs="drop_conflicts")
    if start is not None and end is not None:
        merged = merged.sel(
            time=slice(pd.Timestamp(start), pd.Timestamp(end))
        )
    return merged


def regional_daily_summary(aligned_dataset) -> pd.DataFrame:
    """Average the grid spatially and return one regional row per day."""
    summary = aligned_dataset.mean(
        dim=("latitude", "longitude"), skipna=True
    )
    return summary.to_dataframe().reset_index()
