"""One-click streaming aggregation of the real HAIS zips into a study panel.

The downloaded yearly HAIS zips are read directly, without extracting the
roughly 13 GB of Parquet files. Every report is cleaned and snapped to the
fixed-step grid of the four study regions, and the reduced cell-by-period
table is written under ``outputs/`` so it can feed the DiD analysis. Only
small reduced tables and the exact cell-period-vessel identity set are held
in memory, so the memory footprint stays bounded even though the raw extract
contains tens of millions of reports.

Run from this directory:
    python stream_hais.py

Optional flags:
    --source DIR          folder that holds the YYYY.zip files
    --years 2013 2020     subset of year zips to process
    --freq ME             ME for monthly periods (default), D for daily
    --metric n_vessels    n_vessels, n_messages or mean_sog
"""

from __future__ import annotations

import argparse
import pathlib
import sys

# Allow running directly from the project directory without installation.
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from arctic_agent.data import ProgressReporter  # noqa: E402
from arctic_agent.data.ais import stream_ais_outcome  # noqa: E402
from arctic_agent.data.regions import region_grid_frame  # noqa: E402

# Default location of the downloaded HAIS zips on this machine.
DEFAULT_SOURCE = r"C:\Users\Administrator\Downloads\Compressed"


def _progress(label: str, total: int):
    return ProgressReporter(total, label=label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--years", nargs="*", type=int, default=None)
    parser.add_argument("--freq", default="ME")
    parser.add_argument("--metric", default="n_vessels")
    parser.add_argument(
        "--dedupe", action=argparse.BooleanOptionalAction, default=True,
        help="Process each calendar-date file once across yearly zips (default on).",
    )
    return parser.parse_args()


def discover_zips(source: str, years) -> list[pathlib.Path]:
    """Return the sorted year zips, optionally restricted to the requested years."""
    root = pathlib.Path(source)
    if not root.exists():
        raise FileNotFoundError(
            f"HAIS source folder does not exist: {root}. "
            "Pass the correct folder with --source."
        )
    zips = sorted(root.glob("*.zip"))
    if years:
        wanted = {str(year) for year in years}
        zips = [zip_path for zip_path in zips if zip_path.stem in wanted]
    if not zips:
        raise FileNotFoundError(
            f"No matching HAIS year zips were found under {root}."
        )
    return zips


def _resolve_freq(text: str) -> str | None:
    # Daily streaming maps to freq=None inside the loader.
    return None if text.upper() in {"D", "DAILY"} else text


def main() -> None:
    args = parse_args()
    freq = _resolve_freq(args.freq)
    zips = discover_zips(args.source, args.years)

    print("=" * 72)
    print("Real HAIS streaming aggregation")
    print("=" * 72)
    print("Year zips:")
    for zip_path in zips:
        print(f"  - {zip_path.name}")
    print(f"Cross-zip day dedupe: {'on' if args.dedupe else 'off'}")

    grid = region_grid_frame()
    print("\nStudy grid:")
    print(
        f"  grid nodes={len(grid)}, unique cells={grid['unit_id'].nunique()}"
    )
    for region, group in grid.groupby("region"):
        role = group["role"].iloc[0]
        print(f"  {region:14s} role={role:7s} cells={len(group)}")

    print("\nStreaming reports...")
    outcome, reduced = stream_ais_outcome(
        [str(zip_path) for zip_path in zips],
        grid,
        metric=args.metric,
        freq=freq,
        progress=_progress,
        dedupe_entries=args.dedupe,
    )

    # Attach the region and treatment role plus the exact cell coordinates.
    meta = grid[
        ["unit_id", "region", "role", "latitude", "longitude"]
    ].drop_duplicates(subset=["unit_id"])
    panel = reduced.merge(meta, on="unit_id", how="left")
    panel = panel.sort_values(
        ["region", "unit_id", "date"]
    ).reset_index(drop=True)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / "hais_panel.parquet"
    csv_path = output_dir / "hais_panel.csv"
    panel.to_parquet(parquet_path, index=False)
    panel.to_csv(csv_path, index=False)

    print("\n" + "-" * 72)
    print(
        f"Panel written: {len(panel)} rows, "
        f"{panel['unit_id'].nunique()} occupied cells, "
        f"{panel['date'].nunique()} periods"
    )
    print(f"  Parquet: {parquet_path}")
    print(f"  CSV    : {csv_path}")

    print("\nRegion summary (messages and message-weighted mean speed):")
    summary_rows = []
    panel["year"] = panel["date"].dt.year
    for (region, role, year), group in panel.groupby(["region", "role", "year"]):
        speed_count = group["speed_count"].sum()
        weighted_speed = (
            group["speed_sum"].sum() / speed_count if speed_count else float("nan")
        )
        summary_rows.append({
            "region": region,
            "role": role,
            "year": year,
            "n_messages": int(group["n_messages"].sum()),
            "occupied_cell_periods": len(group),
            "weighted_mean_sog": weighted_speed,
        })
    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("-" * 72)


if __name__ == "__main__":
    main()
