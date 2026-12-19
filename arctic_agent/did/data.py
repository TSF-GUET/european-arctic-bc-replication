"""Panel data structures and synthetic data generation for DiD analysis.

A :class:`PanelData` wraps a long-format pandas DataFrame with the canonical
columns ``unit_id``, ``time`` (an integer period index), ``y`` (the outcome),
``treated`` (static group membership) and ``post`` (periods at or after the
event). The active treatment state is ``treated & post``.

Real data can be loaded from CSV or Parquet once it arrives (for example AIS
aggregates). Until then, :func:`make_synthetic_panel` produces a panel with a
known treatment effect, so the estimator can be validated by checking that it
recovers the known effect. A non-zero ``differential_trend`` deliberately
breaks parallel trends and is used to test the diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"unit_id", "time", "y", "treated", "post"}


@dataclass
class PanelData:
    """Long-format panel with a single, common treatment timing."""

    frame: pd.DataFrame
    event_time: int

    def __post_init__(self) -> None:
        missing = REQUIRED_COLUMNS - set(self.frame.columns)
        if missing:
            raise ValueError(f"Panel is missing required columns: {sorted(missing)}")
        self.frame = self.frame.copy()
        self.frame["treatment"] = (
            self.frame["treated"].astype(bool) & self.frame["post"].astype(bool)
        ).astype(int)
        self.frame["relative_time"] = self.frame["time"] - self.event_time

    @property
    def n_obs(self) -> int:
        return len(self.frame)

    @property
    def n_units(self) -> int:
        return self.frame["unit_id"].nunique()

    @property
    def n_periods(self) -> int:
        return self.frame["time"].nunique()

    @property
    def treated_units(self) -> list:
        return sorted(
            self.frame.loc[self.frame["treated"], "unit_id"].unique().tolist()
        )

    @property
    def control_units(self) -> list:
        return sorted(
            self.frame.loc[~self.frame["treated"], "unit_id"].unique().tolist()
        )


def load_panel(path: str | Path, event_time: int) -> PanelData:
    """Load a real panel from CSV or Parquet and validate its columns."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path)
    return PanelData(frame, event_time)


def make_synthetic_panel(
    *,
    n_treated: int = 40,
    n_control: int = 40,
    n_pre: int = 12,
    n_post: int = 12,
    true_att: float = 2.0,
    unit_fe_scale: float = 1.0,
    group_level_gap: float = 0.5,
    noise_scale: float = 1.0,
    differential_trend: float = 0.0,
    seed: int = 42,
) -> PanelData:
    """Generate a panel with a known effect.

    With ``differential_trend=0`` the two groups share the same time effects
    (parallel trends), and an unbiased DiD estimator recovers ``true_att``.
    A positive ``differential_trend`` adds a treated-specific linear post trend
    so that parallel trends fail.
    """
    rng = np.random.default_rng(seed)
    event_time = n_pre
    times = list(range(n_pre + n_post))
    rows = []

    # Shared time shocks enforce common (parallel) dynamics across groups.
    time_effects = rng.normal(0.0, 1.0, size=len(times))

    for group_is_treated in (False, True):
        n = n_treated if group_is_treated else n_control
        prefix = "T" if group_is_treated else "C"
        for i in range(n):
            unit_id = f"{prefix}{i:03d}"
            # Groups may differ in level (absorbed by unit FE); the treated
            # group gets a constant level shift.
            unit_fe = rng.normal(0.0, unit_fe_scale) + (
                group_level_gap if group_is_treated else 0.0
            )
            for t in times:
                post = t >= event_time
                relative = t - event_time
                # A treated-specific slope over the whole window (including
                # pre-event periods) creates non-parallel trends that the
                # pre-event Wald test is designed to detect.
                dynamic_trend = (
                    differential_trend * relative
                    if group_is_treated
                    else 0.0
                )
                y = (
                    unit_fe
                    + time_effects[t]
                    + true_att * (1 if group_is_treated and post else 0)
                    + dynamic_trend
                    + rng.normal(0.0, noise_scale)
                )
                rows.append(
                    {
                        "unit_id": unit_id,
                        "time": t,
                        "y": y,
                        "treated": bool(group_is_treated),
                        "post": post,
                    }
                )

    return PanelData(pd.DataFrame(rows), event_time)


# ---------------------------------------------------------------------------
# Real environmental controls: aligned ERA5/NSIDC daily covariates
# ---------------------------------------------------------------------------
ENVIRONMENT_CONTROL_COLUMNS = ["u10", "v10", "swh", "sic"]


def load_environment_controls(path: str | Path) -> pd.DataFrame:
    """Load the aligned environment CSV as daily covariates.

    The file produced by ``align_environment.py`` holds one regional row per
    calendar day. The date column is normalised and the expected environmental
    variables are validated before they can be joined onto a panel.
    """
    path = Path(path)
    raw = pd.read_csv(path)
    if "time" not in raw.columns:
        raise ValueError("Environment file must contain a 'time' date column.")
    missing = [c for c in ENVIRONMENT_CONTROL_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(
            f"Environment file is missing control columns: {missing}"
        )
    controls = raw[["time"] + ENVIRONMENT_CONTROL_COLUMNS].copy()
    controls["date"] = pd.to_datetime(controls["time"]).dt.normalize()
    controls = controls.drop(columns="time")
    if controls["date"].duplicated().any():
        raise ValueError("Environment file contains duplicate calendar dates.")
    return controls[["date"] + ENVIRONMENT_CONTROL_COLUMNS]


def _period_date_map(period_dates, periods) -> dict:
    """Build and validate an integer-period to calendar-date mapping."""
    if isinstance(period_dates, dict):
        mapping = {int(k): v for k, v in period_dates.items()}
    else:
        seq = list(period_dates)
        if len(seq) != len(periods):
            raise ValueError(
                f"period_dates has {len(seq)} entries for {len(periods)} periods."
            )
        mapping = dict(zip(periods, seq))
    missing_periods = sorted(set(periods) - set(mapping))
    if missing_periods:
        raise ValueError(f"No date supplied for periods: {missing_periods}")
    return mapping


def attach_environment_controls(
    panel: PanelData,
    controls: pd.DataFrame,
    period_dates,
) -> PanelData:
    """Join daily environmental covariates onto panel rows by calendar date.

    The integer panel ``time`` carries no calendar date, so ``period_dates``
    explicitly maps every integer period to a date. It accepts a dict
    ``{period: date}`` or a sequence aligned to the sorted unique periods.
    Rows whose date has no environmental record keep NaN covariates rather
    than being silently dropped.
    """
    frame = panel.frame.copy()
    periods = sorted(frame["time"].unique())
    mapping = _period_date_map(period_dates, periods)

    env = controls.copy()
    env["date"] = pd.to_datetime(env["date"]).dt.normalize()
    if env["date"].duplicated().any():
        raise ValueError("Environment controls contain duplicate dates.")

    frame["_date"] = pd.to_datetime(frame["time"].map(mapping)).dt.normalize()
    merged = frame.merge(env, left_on="_date", right_on="date", how="left")
    merged = merged.drop(columns=["_date", "date"])
    return PanelData(merged, panel.event_time)


def load_panel_with_environment(
    panel_path: str | Path,
    event_time: int,
    environment_path: str | Path,
    period_dates,
) -> PanelData:
    """Load a real panel and attach the aligned environment controls at once."""
    panel = load_panel(panel_path, event_time)
    controls = load_environment_controls(environment_path)
    return attach_environment_controls(panel, controls, period_dates)


# ---------------------------------------------------------------------------
# Cell-level panel: covariates vary across cells, so they survive time FE
# ---------------------------------------------------------------------------
def _cell_id(latitude: pd.Series, longitude: pd.Series) -> pd.Series:
    """Build a stable, Patsy-safe cell identifier from its coordinates."""
    lat = latitude.round(3).astype(str).str.replace("-", "m").str.replace(".", "p")
    lon = longitude.round(3).astype(str).str.replace("-", "m").str.replace(".", "p")
    return "lat" + lat + "_lon" + lon


def build_cell_environment(
    grid_path: str | Path,
    freq: str | None = None,
    active_only: bool = True,
    active_variables=("swh", "sic"),
) -> pd.DataFrame:
    """Melt the aligned gridded NetCDF into a cell-level long table.

    Each row is one (cell, period) carrying that cell's own u10, v10, swh and
    sic. Because these covariates differ across cells, they are identifiable
    alongside time fixed effects, unlike a regional daily average.

    ``grid_path`` is either a NetCDF path or an already-open ``Dataset``.

    ``freq`` optionally resamples the daily grid (for example ``"ME"`` for
    monthly means) to keep the long table bounded. ``active_only`` drops cells
    whose ``active_variables`` are missing for the whole window, i.e. land.
    """
    import xarray as xr

    if isinstance(grid_path, xr.Dataset):
        ds = grid_path
        should_close = False
    else:
        ds = xr.open_dataset(Path(grid_path))
        should_close = True
    try:
        if freq is not None:
            ds = ds.resample(time=freq).mean()
            # A discontinuous input (for example years separated by a calendar
            # gap) produces empty resampled bins across the gap. Keep only the
            # bins in which at least one variable carries a finite value, since
            # all-empty bins would later create rank-deficient fixed effects.
            present = np.zeros(ds.sizes["time"], dtype=bool)
            for name in ds.data_vars:
                array = ds[name].values
                other_axes = tuple(axis for axis in range(1, array.ndim))
                if other_axes:
                    present = present | np.isfinite(array).any(axis=other_axes)
                else:
                    present = present | np.isfinite(array)
            ds = ds.sel(time=ds["time"].values[present])
        frame = ds.to_dataframe().reset_index()
    finally:
        if should_close:
            ds.close()

    frame = frame.rename(columns={"time": "date"})
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["unit_id"] = _cell_id(frame["latitude"], frame["longitude"])

    if active_only:
        # Filter at the long-table level: a two-dimensional land mask cannot be
        # dropped by ``where`` along either axis, whereas here we simply remove
        # cells whose active variables are missing in every period.
        keep: set = set()
        for name in active_variables:
            keep.update(frame.loc[frame[name].notnull(), "unit_id"].unique())
        frame = frame[frame["unit_id"].isin(keep)]

    columns = ["unit_id", "date", "latitude", "longitude",
               "u10", "v10", "swh", "sic"]
    return frame[columns].sort_values(["unit_id", "date"]).reset_index(drop=True)


def make_cell_panel(
    cell_env: pd.DataFrame,
    event,
    outcome: pd.DataFrame | None = None,
    treated_cells=None,
) -> PanelData:
    """Convert the cell environment into a DiD panel for one event.

    A contiguous integer period index is derived from the dates, and ``post``
    follows the event date. ``treated_cells`` names treated unit ids; without
    it every cell is control. ``outcome`` optionally supplies ``y`` keyed by
    unit_id and date. Without real AIS, y stays NaN, so the structure is
    testable but no treatment effect is fabricated.
    """
    frame = cell_env.copy()
    dates = sorted(frame["date"].unique())
    period_index = {d: i for i, d in enumerate(dates)}
    frame["time"] = frame["date"].map(period_index)

    event_date = pd.Timestamp(event.event_date)
    frame["post"] = frame["date"] >= event_date
    frame["treated"] = frame["unit_id"].isin(set(treated_cells or []))

    if outcome is not None:
        y_frame = outcome.copy()
        y_frame["date"] = pd.to_datetime(y_frame["date"]).dt.normalize()
        frame = frame.merge(
            y_frame[["unit_id", "date", "y"]],
            on=["unit_id", "date"], how="left",
        )
    if "y" not in frame.columns:
        frame["y"] = np.nan

    post_dates = [d for d in dates if d >= event_date]
    event_time = period_index[post_dates[0]] if post_dates else len(dates)
    return PanelData(frame, event_time=event_time)
