"""End-to-end demonstration of the HAIS AIS pipeline.

This script validates the full path from AIS position files to a DiD estimate
without requiring any network access. It writes synthetic HAIS position files
with the real HAIS schema, builds a small environmental grid on the same
region, aggregates the AIS points onto that grid, and then fits both a two-way
fixed-effects regression and an event study.

Every input here is synthetic and labelled as such. The purpose is to prove
that the ingestion and identification code runs end to end. When the real
HAIS download arrives, the same functions are pointed at the extracted
``position/`` folder, and no downstream code changes. HAIS covers the Norwegian
zone and the Svalbard protection zone rather than the Northwest Passage box,
so the sample region is a compact Svalbard-style area.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from arctic_agent.data import DataConfig, make_sample_hais_points
from arctic_agent.data.ais import build_ais_outcome
from arctic_agent.did.data import (
    ENVIRONMENT_CONTROL_COLUMNS,
    build_cell_environment,
    make_cell_panel,
)
from arctic_agent.did.estimator import estimate_event_study, estimate_twfe
from arctic_agent.did.events import EVENT1

# Compact Svalbard-style grid, kept coarse so the demo stays fast offline.
GRID_LATITUDE = np.arange(74.5, 79.01, 0.5)
GRID_LONGITUDE = np.arange(7.5, 18.51, 0.5)
GRID_MONTHS = pd.date_range("2019-01-01", "2020-12-01", freq="MS")
# Cells at or east of this longitude form the treated region.
TREAT_LONGITUDE = 13.0


def make_sample_grid_dataset() -> xr.Dataset:
    """Build a small environmental grid with physically plausible covariates."""
    rng = np.random.default_rng(11)
    n_time = len(GRID_MONTHS)
    n_lat = len(GRID_LATITUDE)
    n_lon = len(GRID_LONGITUDE)

    # Sea ice follows a seasonal cycle rather than pure noise.
    month = GRID_MONTHS.month.to_numpy()
    winter = np.isin(month, [1, 2, 3, 11, 12])
    seasonal_level = np.where(winter, 0.7, 0.2)
    sic = seasonal_level[:, None, None] + rng.normal(
        0.0, 0.08, size=(n_time, n_lat, n_lon)
    )
    sic = np.clip(sic, 0.0, 1.0).astype("float32")

    return xr.Dataset(
        {
            "u10": (
                ("time", "latitude", "longitude"),
                rng.normal(0.0, 4.0, size=(n_time, n_lat, n_lon)),
            ),
            "v10": (
                ("time", "latitude", "longitude"),
                rng.normal(0.0, 4.0, size=(n_time, n_lat, n_lon)),
            ),
            "swh": (
                ("time", "latitude", "longitude"),
                np.clip(
                    rng.uniform(0.8, 3.5, size=(n_time, n_lat, n_lon)),
                    0.0, None,
                ),
            ),
            "sic": (("time", "latitude", "longitude"), sic),
        },
        coords={
            "time": GRID_MONTHS,
            "latitude": GRID_LATITUDE,
            "longitude": GRID_LONGITUDE,
        },
    )


def write_sample_hais_files(position_dir: Path) -> Path:
    """Write synthetic HAIS points as Parquet, one file per calendar year."""
    points = make_sample_hais_points(
        start="2019-01-01",
        end="2020-12-31",
        treat_lon_threshold=TREAT_LONGITUDE,
    )
    position_dir.mkdir(parents=True, exist_ok=True)
    for year, group in points.groupby(points["date_time_utc"].dt.year):
        target = position_dir / f"hais_position_{year}.parquet"
        group.to_parquet(target, index=False)
    return position_dir


def main() -> None:
    print("=" * 72)
    print("HAIS AIS pipeline - end-to-end validation")
    print("NOTE: all inputs are synthetic. This validates the code path, not a")
    print("real policy effect.")
    print("=" * 72)

    config = DataConfig()
    sample_root = config.data_root / "sample_hais"
    position_dir = sample_root / "position"
    write_sample_hais_files(position_dir)
    print(f"\n[1] Synthetic HAIS Parquet files written under {position_dir}")
    for path in sorted(position_dir.glob("*.parquet")):
        print(f"    - {path.name}")

    print("\n[2] Building the environmental grid and cell environment")
    dataset = make_sample_grid_dataset()
    cell_env = build_cell_environment(dataset, freq="ME")
    print(
        f"    cells={cell_env['unit_id'].nunique()}, "
        f"months={cell_env['date'].nunique()}, rows={len(cell_env)}"
    )

    print("\n[3] Loading AIS points and aggregating to monthly cell outcomes")
    outcome, daily = build_ais_outcome(
        position_dir,
        cell_env,
        metric="mean_sog",
        freq="ME",
    )
    print(f"    outcome rows={len(outcome)}, columns={list(daily.columns)}")
    print("    sample outcomes:")
    print(outcome.head(6).to_string(index=False))

    treated_cells = sorted(
        cell_env.loc[
            cell_env["longitude"] >= TREAT_LONGITUDE, "unit_id"
        ].unique()
    )
    print(f"\n[4] Treated cells (longitude >= {TREAT_LONGITUDE}): "
          f"{len(treated_cells)} of {cell_env['unit_id'].nunique()}")

    panel = make_cell_panel(
        cell_env,
        EVENT1,
        outcome=outcome,
        treated_cells=treated_cells,
    )
    print(
        f"    panel rows={panel.n_obs}, units={panel.n_units}, "
        f"periods={panel.n_periods}"
    )

    print("\n[5] Two-way fixed-effects estimate (mean speed over ground)")
    result = estimate_twfe(
        panel, control_columns=ENVIRONMENT_CONTROL_COLUMNS
    )
    print(f"    ATT = {result.att:.4f}")
    print(f"    SE  = {result.std_error:.4f}")
    print(f"    95% CI = [{result.ci_low:.4f}, {result.ci_high:.4f}]")
    print(f"    p = {result.p_value:.4f}, n_obs = {result.n_obs}")
    print(f"    R-squared = {result.r_squared:.4f}")

    print("\n[6] Event study (relative time, baseline = -1)")
    event_study = estimate_event_study(panel)
    event_table = pd.DataFrame({
        "relative_time": event_study.relative_times,
        "coefficient": event_study.coefficients,
        "std_error": event_study.std_errors,
        "ci_low": event_study.ci_low,
        "ci_high": event_study.ci_high,
    })
    print(event_table.to_string(index=False))

    print("\n" + "-" * 72)
    print("Pipeline completed. With the real HAIS extract, replace the source")
    print("directory with the downloaded 'position/' folder and rerun.")
    print("-" * 72)


if __name__ == "__main__":
    main()
