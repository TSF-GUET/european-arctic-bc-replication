"""Ingestion of point-level AIS data and aggregation onto the analysis grid.

The Norwegian Coastal Administration (Kystverket) Historical AIS service,
HAIS, delivers vessel position reports as Parquet files (EPSG:4326) inside a
``position/`` folder. Each report carries a UTC timestamp, the transponder
identity (``mmsi``), longitude and latitude, and, when present, the speed over
ground in knots. The same loader also accepts the HAIS CSV option and any
other AIS export that follows the same column convention, so it can be pointed
at the PAME ASTD extracts later without changing the downstream code.

AIS points are irregular and dense, whereas the DiD panel needs one outcome
per grid cell and period. The workflow therefore:

1. reads one file, a whole extracted folder, or a glob of files;
2. validates the schema and removes non-physical reports;
3. optionally clips the points to a bounding box;
4. snaps each point to the nearest environmental grid cell with a unit-sphere
   tree, so the resulting ``unit_id`` matches the cell environment exactly;
5. aggregates the points into traffic and speed metrics per cell and period.

Nothing in this module invokes a language model or fabricates a policy effect.
When real HAIS files are not yet available, ``make_sample_hais_points``
produces a clearly labelled synthetic table with the identical schema purely
for offline pipeline validation.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .alignment import ProgressReporter
from .config import DataConfig

# Columns every HAIS position extract must contain.
HAIS_REQUIRED_COLUMNS = ("date_time_utc", "mmsi", "longitude", "latitude")
# Optional speed column, reported in knots.
HAIS_SPEED_COLUMN = "speed_over_ground"
# Metrics that can be selected as the DiD outcome ``y``.
OUTCOME_METRICS = ("n_messages", "n_vessels", "mean_sog", "median_sog")

# Physical coordinate bounds; AIS uses 91 and 181 as "not available" sentinels.
LATITUDE_MIN, LATITUDE_MAX = -90.0, 90.0
LONGITUDE_MIN, LONGITUDE_MAX = -180.0, 180.0
# A vessel speed above this is treated as non-physical for merchant shipping;
# values around 102 knots encode AIS "not available" rather than real motion.
MAX_PHYSICAL_SOG = 60.0

# xarray offset aliases that differ from the equivalent pandas Period aliases.
_PERIOD_FREQ_ALIAS = {
    "ME": "M",
    "YE": "Y",
    "QE": "Q",
}


# ---------------------------------------------------------------------------
# File discovery and reading
# ---------------------------------------------------------------------------
def _discover_files(source) -> list[Path]:
    """Resolve a file, directory or glob into a sorted list of data files."""
    if isinstance(source, (list, tuple)):
        files = [Path(item) for item in source]
    else:
        target = Path(source)
        text = str(source)
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = []
            for pattern in ("*.parquet", "*.csv.gz", "*.csv"):
                files.extend(target.rglob(pattern))
            files = sorted(set(files))
        elif any(char in text for char in "*?["):
            # pathlib rejects absolute globs, so use the glob module which
            # resolves the anchor itself and supports recursive patterns.
            import glob as glob_module

            files = [Path(p) for p in glob_module.glob(text, recursive=True)]
        else:
            raise FileNotFoundError(f"AIS source does not exist: {source}")

    files = [path for path in files if path.is_file()]
    if not files:
        raise FileNotFoundError(f"No readable AIS files found under {source}")
    return files


def _read_one(path: Path) -> pd.DataFrame:
    """Read a single Parquet or CSV file, ignoring the optional geometry col."""
    name = path.name.lower()
    if name.endswith(".parquet"):
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path)
    # The GEOMETRY column is redundant alongside longitude/latitude and is not
    # supported by every Parquet engine, so it is never required downstream.
    return frame.drop(columns=["geometry"], errors="ignore")


def load_ais_points(source, progress=None) -> pd.DataFrame:
    """Load and concatenate AIS position files.

    ``source`` is a file path, an extracted directory (HAIS places the
    Parquet files under ``position/``), a glob pattern, or a list of paths.
    ``progress`` is an optional ``(label, total) -> reporter`` factory used
    while reading many files. The schema is validated before returning.
    """
    files = _discover_files(source)
    reporter = progress("AIS files", len(files)) if progress else None
    frames = []
    try:
        for path in files:
            frames.append(_read_one(path))
            if reporter is not None:
                reporter.update(1)
    finally:
        if reporter is not None:
            reporter.close()

    points = pd.concat(frames, ignore_index=True)
    missing = [c for c in HAIS_REQUIRED_COLUMNS if c not in points.columns]
    if missing:
        raise ValueError(
            f"AIS data is missing required columns {missing}. A HAIS position "
            "extract must contain date_time_utc, mmsi, longitude and latitude."
        )
    return points


# ---------------------------------------------------------------------------
# Cleaning and spatial filtering
# ---------------------------------------------------------------------------
def clean_ais_points(points: pd.DataFrame, bbox: dict | None = None) -> pd.DataFrame:
    """Normalise timestamps and remove non-physical or duplicate reports.

    ``bbox`` optionally clips the data with the keys ``lon_min``, ``lon_max``,
    ``lat_min`` and ``lat_max`` (the :class:`NWPRegion` bounding box uses these
    names). Coordinates outside the physical ranges, including the AIS 91/181
    sentinels, are dropped, and exact duplicate reports are removed. A speed
    column, when present, is parsed to numeric and its "not available" codes
    are converted to missing rather than treated as real speed.
    """
    frame = points.copy()

    frame["date_time_utc"] = pd.to_datetime(frame["date_time_utc"], utc=True)
    frame["date"] = frame["date_time_utc"].dt.normalize()

    longitude = pd.to_numeric(frame["longitude"], errors="coerce")
    latitude = pd.to_numeric(frame["latitude"], errors="coerce")
    valid_coord = (
        latitude.between(LATITUDE_MIN, LATITUDE_MAX)
        & longitude.between(LONGITUDE_MIN, LONGITUDE_MAX)
    )
    frame["longitude"] = longitude
    frame["latitude"] = latitude
    frame = frame.loc[valid_coord]

    if HAIS_SPEED_COLUMN in frame.columns:
        sog = pd.to_numeric(frame[HAIS_SPEED_COLUMN], errors="coerce")
        frame[HAIS_SPEED_COLUMN] = sog.where(
            (sog >= 0.0) & (sog <= MAX_PHYSICAL_SOG)
        )

    if bbox is not None:
        in_box = (
            frame["longitude"].between(bbox["lon_min"], bbox["lon_max"])
            & frame["latitude"].between(bbox["lat_min"], bbox["lat_max"])
        )
        frame = frame.loc[in_box]

    frame = frame.drop_duplicates(
        subset=["mmsi", "date_time_utc", "longitude", "latitude"]
    )
    return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Grid snapping
# ---------------------------------------------------------------------------
def _unit_vectors(lat, lon):
    """Return unit-sphere xyz vectors so nearest neighbours are not distorted."""
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    return np.column_stack([
        np.cos(lat_rad) * np.cos(lon_rad),
        np.cos(lat_rad) * np.sin(lon_rad),
        np.sin(lat_rad),
    ])


def assign_grid_cells(points: pd.DataFrame, grid_lat, grid_lon):
    """Snap each point to the nearest grid coordinate.

    A tree is built over the full set of grid nodes, and every point is
    assigned its nearest node on the unit sphere. The returned
    ``(cell_latitude, cell_longitude)`` arrays hold actual grid coordinate
    values, which are later joined to the cell environment to recover the
    matching ``unit_id``.
    """
    from scipy.spatial import cKDTree

    grid_lat = np.asarray(grid_lat, dtype=float)
    grid_lon = np.asarray(grid_lon, dtype=float)
    lon_mesh, lat_mesh = np.meshgrid(grid_lon, grid_lat)
    tree = cKDTree(_unit_vectors(lat_mesh.ravel(), lon_mesh.ravel()))

    query_lat = points["latitude"].to_numpy(dtype=float)
    query_lon = points["longitude"].to_numpy(dtype=float)
    _, index = tree.query(_unit_vectors(query_lat, query_lon))

    cell_lat = lat_mesh.ravel()[index]
    cell_lon = lon_mesh.ravel()[index]
    return cell_lat, cell_lon


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate_outcome(
    snapped: pd.DataFrame,
    freq: str | None = None,
) -> pd.DataFrame:
    """Aggregate snapped points into traffic and speed metrics.

    The default period is the calendar day. ``freq`` (for example ``"ME"`` for
    month ends) first maps every report onto its period start, so the unique
    vessel count is computed over the whole period rather than by summing daily
    counts, which would double-count a vessel present on several days.
    """
    frame = snapped.copy()
    if freq is not None:
        # xarray resample uses the offset alias "ME", while Period only accepts
        # the period alias "M". Translate the common aliases before converting.
        period_freq = _PERIOD_FREQ_ALIAS.get(freq, freq)
        period_dates = frame["date"]
        if period_dates.dt.tz is not None:
            # The date is already a UTC day, so dropping the zone does not move
            # the calendar day and avoids the timezone conversion warning.
            period_dates = period_dates.dt.tz_localize(None)
        # Label the period by its end and normalise to a clean midnight date,
        # matching the xarray ``resample("ME")`` labels exactly rather than
        # leaving a 23:59:59.999 nanosecond timestamp.
        frame["date"] = (
            period_dates.dt.to_period(period_freq)
            .dt.to_timestamp(how="end")
            .dt.normalize()
        )

    agg_spec = {
        "n_messages": ("mmsi", "size"),
        "n_vessels": ("mmsi", "nunique"),
    }
    if HAIS_SPEED_COLUMN in frame.columns:
        agg_spec["mean_sog"] = (HAIS_SPEED_COLUMN, "mean")
        agg_spec["median_sog"] = (HAIS_SPEED_COLUMN, "median")

    daily = (
        frame.groupby(["unit_id", "date"], sort=True)
        .agg(**agg_spec)
        .reset_index()
    )
    return daily


def build_ais_outcome(
    source,
    cell_env: pd.DataFrame,
    metric: str = "n_vessels",
    bbox: dict | None = None,
    freq: str | None = None,
    progress=None,
):
    """Run the full AIS-to-outcome workflow and return the panel outcome.

    Points are loaded, cleaned, clipped to ``bbox`` and snapped onto the grid
    described by ``cell_env``. The cell identifiers are recovered by joining on
    the grid coordinates, so they match the cell environment exactly. The
    selected ``metric`` is renamed to ``y`` and returned alongside the full
    multi-metric table, which is useful for robustness checks.
    """
    if metric not in OUTCOME_METRICS:
        raise ValueError(
            f"Unknown outcome metric '{metric}'. Choose one of {OUTCOME_METRICS}."
        )

    points = load_ais_points(source, progress=progress)
    points = clean_ais_points(points, bbox=bbox)

    grid = cell_env[["unit_id", "latitude", "longitude"]].drop_duplicates()
    cell_lat, cell_lon = assign_grid_cells(
        points, grid["latitude"].unique(), grid["longitude"].unique()
    )
    snapped = points.copy()
    snapped["cell_latitude"] = cell_lat
    snapped["cell_longitude"] = cell_lon
    snapped = snapped.merge(
        grid,
        left_on=["cell_latitude", "cell_longitude"],
        right_on=["latitude", "longitude"],
        how="inner",
        suffixes=("", "_grid"),
    )

    daily = aggregate_outcome(snapped, freq=freq)
    if metric not in daily.columns:
        raise ValueError(
            f"Metric '{metric}' is unavailable, most likely because the speed "
            "column is absent. Use n_messages or n_vessels instead."
        )
    outcome = daily.rename(columns={metric: "y"})[["unit_id", "date", "y"]]
    return outcome, daily


# ---------------------------------------------------------------------------
# Loader object and synthetic sample
# ---------------------------------------------------------------------------
class HAISLoader:
    """Convenience loader binding an AIS source to the data configuration."""

    def __init__(self, source, config: DataConfig | None = None):
        self.source = source
        self.config = config or DataConfig()

    def load_points(self, bbox: dict | None = None) -> pd.DataFrame:
        """Load and clean the raw points, defaulting to the config bbox."""
        if bbox is None:
            bbox = self.config.region.as_bbox()
        return clean_ais_points(load_ais_points(self.source), bbox=bbox)

    def build_outcome(
        self,
        cell_env: pd.DataFrame,
        metric: str = "n_vessels",
        bbox: dict | None = None,
        freq: str | None = None,
    ):
        """Build the panel outcome from this source."""
        if bbox is None:
            bbox = self.config.region.as_bbox()
        return build_ais_outcome(
            self.source, cell_env, metric=metric, bbox=bbox, freq=freq
        )


def make_sample_hais_points(
    n_vessels: int = 24,
    start: str = "2019-01-01",
    end: str = "2020-12-31",
    reports_per_day: int = 3,
    treat_lon_threshold: float = 13.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Generate synthetic AIS points with the exact HAIS schema.

    The output is explicitly synthetic and exists only to validate the pipeline
    offline. Vessels move through a HAIS-style region and report a timestamp,
    identity, coordinates and a speed in knots. Vessels whose base longitude
    lies at or east of ``treat_lon_threshold`` reduce speed after 2020, while
    the others do not. The differential response gives a regional DiD a
    detectable signal, but it must not be read as an observed policy response.
    """
    rng = np.random.default_rng(seed)
    # A compact region near Svalbard, within the HAIS coverage area.
    base_lon = rng.uniform(8.0, 18.0, size=n_vessels)
    base_lat = rng.uniform(74.5, 78.5, size=n_vessels)
    treated_vessel = base_lon >= treat_lon_threshold
    mmsi = 257000000 + rng.integers(0, 1_000_000, size=n_vessels)

    days = pd.date_range(start, end, freq="D", tz="UTC")
    rows = []
    for day_index, day in enumerate(days):
        post = day >= pd.Timestamp("2020-01-01", tz="UTC")
        for vessel in range(n_vessels):
            # Slow drift over time keeps the tracks inside the sample region.
            drift = day_index * 0.004
            lon = base_lon[vessel] + np.sin(drift + vessel) * 0.6
            lat = base_lat[vessel] + np.cos(drift + vessel) * 0.4
            base_speed = rng.uniform(10.0, 16.0)
            # Only vessels inside the treated region respond after the event.
            responds = post and treated_vessel[vessel]
            speed = base_speed - (3.0 if responds else 0.0)
            for report in range(reports_per_day):
                rows.append({
                    "date_time_utc": day + pd.Timedelta(
                        hours=rng.integers(0, 24),
                        minutes=rng.integers(0, 60),
                    ),
                    "mmsi": int(mmsi[vessel]),
                    "longitude": float(
                        lon + rng.normal(0.0, 0.03)
                    ),
                    "latitude": float(
                        lat + rng.normal(0.0, 0.02)
                    ),
                    "speed_over_ground": float(
                        speed + rng.normal(0.0, 0.4)
                    ),
                    "status": 0,
                    "course_over_ground": float(rng.uniform(0, 359)),
                    "true_heading": int(rng.integers(0, 360)),
                    "data_source": "satellite",
                    "ais_class": "A",
                    "msg_type": 1,
                })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Streaming ingestion for large multi-file or zipped extracts
# ---------------------------------------------------------------------------
# HAIS names each daily file with its calendar date, for example
# position/hais_2021-01-01.snappy.parquet. The date is used to detect the same
# daily file delivered inside two different yearly zips.
_ENTRY_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def _entry_logical_date(label: str):
    """Return the calendar date encoded in an entry name, or None when absent."""
    match = _ENTRY_DATE_RE.search(str(label))
    if match is None:
        return None
    try:
        return pd.Timestamp(
            year=int(match.group(1)),
            month=int(match.group(2)),
            day=int(match.group(3)),
        ).date()
    except ValueError:
        return None


def _build_grid_tree(cell_env: pd.DataFrame):
    """Build one unit-sphere tree and the matching grid table, reused per entry."""
    from scipy.spatial import cKDTree

    grid = cell_env[["unit_id", "latitude", "longitude"]].drop_duplicates()
    grid = grid.reset_index(drop=True)
    tree = cKDTree(
        _unit_vectors(grid["latitude"].to_numpy(), grid["longitude"].to_numpy())
    )
    return tree, grid


def _period_label(frame: pd.DataFrame, freq: str | None) -> pd.Series:
    """Label each report with its period end, or with the day when freq is None."""
    dates = frame["date"]
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    if freq is None:
        return dates
    period_freq = _PERIOD_FREQ_ALIAS.get(freq, freq)
    return (
        dates.dt.to_period(period_freq)
        .dt.to_timestamp(how="end")
        .dt.normalize()
    )


def _zip_path_list(source) -> list[str]:
    if isinstance(source, (list, tuple)):
        return [str(item) for item in source]
    return [str(source)]


def iter_ais_entries(source):
    """Yield ``(label, raw DataFrame)`` from zips, a directory, a glob or files."""
    text = str(source)
    looks_zip = text.lower().endswith(".zip") or (
        isinstance(source, (list, tuple))
        and all(str(item).lower().endswith(".zip") for item in source)
    )
    if looks_zip:
        for zip_path in _zip_path_list(source):
            with zipfile.ZipFile(zip_path) as archive:
                infos = sorted(
                    (
                        info
                        for info in archive.infolist()
                        if info.filename.lower().endswith(
                            (".parquet", ".csv", ".csv.gz")
                        )
                    ),
                    key=lambda info: info.filename,
                )
                for info in infos:
                    with archive.open(info) as handle:
                        buf = io.BytesIO(handle.read())
                    name = info.filename.lower()
                    if name.endswith(".parquet"):
                        frame = pd.read_parquet(buf)
                    else:
                        frame = pd.read_csv(buf)
                    yield info.filename, frame.drop(
                        columns=["geometry"], errors="ignore"
                    )
        return

    # Directory, glob or explicit file list: reuse the existing discovery.
    for path in _discover_files(source):
        yield str(path), _read_one(path)


def count_ais_entries(source) -> int:
    """Count the data entries that will be streamed, for progress reporting."""
    return sum(1 for _ in iter_ais_entries(source))


def stream_ais_outcome(
    source,
    cell_env: pd.DataFrame,
    metric: str = "n_vessels",
    bbox: dict | None = None,
    freq: str | None = "ME",
    progress=None,
    dedupe_entries: bool = False,
):
    """Stream a large AIS extract without holding every raw point in memory.

    Each entry is cleaned, snapped to the shared grid and reduced to per-cell,
    per-period statistics. Only the small reduced tables and the exact
    ``(cell, period, vessel)`` identity set are retained, so memory use depends
    on the number of occupied cells and periods rather than the raw signal
    count. The selected metric is returned as the panel outcome ``y`` alongside
    the full reduced table. The streaming median is not tracked, so use
    ``mean_sog`` rather than ``median_sog`` here. Within-entry duplicate
    removal is applied by the cleaning step, and it matches the ordinary HAIS
    layout of one file per day. When several yearly zips are merged, however,
    the same daily file can be delivered twice, as happens when the 2020 zip
    also carries the first day of 2021. Setting ``dedupe_entries`` to True
    reads the calendar date encoded in each entry name and processes every
    logical date only once, which prevents the duplicated day from inflating
    the message and speed totals. Entries whose names carry no parseable date
    are always processed.
    """
    if metric not in OUTCOME_METRICS:
        raise ValueError(
            f"Unknown outcome metric '{metric}'. Choose one of {OUTCOME_METRICS}."
        )
    if metric == "median_sog":
        raise ValueError(
            "stream_ais_outcome tracks the mean speed, not the median. "
            "Use metric='mean_sog' or the non-streaming build_ais_outcome."
        )

    tree, grid = _build_grid_tree(cell_env)
    grid_units = grid["unit_id"].to_numpy()

    total_entries = count_ais_entries(source)
    reporter = progress("AIS entries", total_entries) if progress else None
    traffic_parts = []
    vessel_keys = set()
    seen_dates: set = set()
    try:
        for label, raw in iter_ais_entries(source):
            if dedupe_entries:
                logical_date = _entry_logical_date(label)
                if logical_date is not None:
                    if logical_date in seen_dates:
                        if reporter is not None:
                            reporter.update(1)
                        continue
                    seen_dates.add(logical_date)
            frame = clean_ais_points(raw, bbox=bbox)
            if not frame.empty:
                query = _unit_vectors(
                    frame["latitude"].to_numpy(), frame["longitude"].to_numpy()
                )
                _, index = tree.query(query)
                frame = frame.copy()
                frame["unit_id"] = grid_units[index]
                frame["period"] = _period_label(frame, freq)

                grouped = frame.groupby(["unit_id", "period"], sort=False)
                stat = grouped.size().rename("n_messages").to_frame()
                if HAIS_SPEED_COLUMN in frame.columns:
                    stat["speed_sum"] = grouped[HAIS_SPEED_COLUMN].sum()
                    stat["speed_count"] = grouped[HAIS_SPEED_COLUMN].count()
                traffic_parts.append(stat.reset_index())

                identities = frame[
                    ["unit_id", "period", "mmsi"]
                ].drop_duplicates()
                vessel_keys.update(
                    tuple(item)
                    for item in identities.itertuples(index=False, name=None)
                )
            if reporter is not None:
                reporter.update(1)
    finally:
        if reporter is not None:
            reporter.close()

    if not traffic_parts:
        raise ValueError("No AIS points remained after cleaning.")

    traffic = pd.concat(traffic_parts, ignore_index=True)
    agg_dict = {"n_messages": ("n_messages", "sum")}
    if "speed_sum" in traffic.columns:
        agg_dict["speed_sum"] = ("speed_sum", "sum")
        agg_dict["speed_count"] = ("speed_count", "sum")
    traffic = (
        traffic.groupby(["unit_id", "period"], sort=True)
        .agg(**agg_dict)
        .reset_index()
    )

    vessels = pd.DataFrame(
        sorted(vessel_keys), columns=["unit_id", "period", "mmsi"]
    )
    vessel_count = (
        vessels.groupby(["unit_id", "period"])
        .size()
        .rename("n_vessels")
        .reset_index()
    )
    reduced = traffic.merge(
        vessel_count, on=["unit_id", "period"], how="outer"
    )
    reduced["n_messages"] = reduced["n_messages"].fillna(0)
    reduced["n_vessels"] = reduced["n_vessels"].fillna(0)
    if "speed_count" in reduced.columns:
        has_speed = reduced["speed_count"].fillna(0) > 0
        reduced["mean_sog"] = (
            reduced["speed_sum"] / reduced["speed_count"]
        ).where(has_speed)
    reduced = reduced.rename(columns={"period": "date"})
    reduced = reduced.sort_values(["unit_id", "date"]).reset_index(drop=True)

    outcome = reduced[["unit_id", "date", metric]].rename(
        columns={metric: "y"}
    )
    return outcome, reduced
