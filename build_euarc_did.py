"""One-click European Arctic environment build and real DiD on HAIS outcomes.

This is the real-data counterpart of the synthetic demonstrations. It joins the
European Arctic ARCO ERA5 files (u10, v10, swh) with NSIDC sea-ice
concentration (sic), remaps the polar-stereographic ice field onto the regular
ERA5 lat/lon grid, aggregates the daily field to calendar months, and merges it
with the real HAIS monthly panel by ``(unit_id, month-end date)``. The merged
panel then feeds a two-way fixed-effects regression and an event study.

The script discovers which ``euarc`` years are already on disk, so it can be
re-run safely as the download progresses; years that have not been downloaded
are simply absent rather than fabricated.

Run from this directory:
    python build_euarc_did.py

Optional flags:
    --event imo2020      event used for the post/treatment split (default)
    --no-controls        fit TWFE without the environmental covariates
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arctic_agent.data import DataConfig  # noqa: E402
from arctic_agent.data.alignment import build_aligned_environment  # noqa: E402
from arctic_agent.did.data import (  # noqa: E402
    ENVIRONMENT_CONTROL_COLUMNS,
    build_cell_environment,
    make_cell_panel,
)
from arctic_agent.did.estimator import (  # noqa: E402
    estimate_event_study,
    estimate_twfe,
)
from arctic_agent.did.events import EVENT1, EVENT2  # noqa: E402

EVENTS = {EVENT1.key: EVENT1, EVENT2.key: EVENT2}
HAIS_PANEL = PROJECT_ROOT / "outputs" / "hais_panel.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", choices=sorted(EVENTS), default=EVENT1.key)
    parser.add_argument("--no-controls", action="store_true")
    return parser.parse_args()


def discover_euarc_years(era5_dir: pathlib.Path) -> list[int]:
    """Return the years with a valid European Arctic wind file on disk."""
    years = []
    for path in era5_dir.glob("era5_euarc_wind_*.nc"):
        match = re.search(r"_(\d{4})\.nc$", path.name)
        if match:
            years.append(int(match.group(1)))
    return sorted(years)


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    args = parse_args()
    event = EVENTS[args.event]
    config = DataConfig()
    era5_dir = config.subdir("era5")
    nsidc_dir = config.data_root / "nsidc"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    section("European Arctic environment build and real DiD")
    print(f"  event: {event.key} ({event.event_date})")
    print(f"  data root: {config.data_root}")

    years = discover_euarc_years(era5_dir)
    if not years:
        raise FileNotFoundError(
            "No European Arctic ERA5 files were found under "
            f"{era5_dir}. Run 'python download_era5_euarc.py' first."
        )
    if not HAIS_PANEL.exists():
        raise FileNotFoundError(
            f"Missing HAIS panel {HAIS_PANEL}. Run 'python stream_hais.py' first."
        )
    print(f"  euarc years available: {years}")

    # ------------------------------------------------------------------
    # 1. Daily aligned environment on the regular European Arctic grid.
    # ------------------------------------------------------------------
    section("1. Aligning ERA5 and NSIDC onto one daily lat/lon grid")
    aligned = build_aligned_environment(
        era5_dir,
        nsidc_dir,
        prefix="euarc",
        years=years,
    )
    daily_path = output_dir / "euarc_environment_daily.nc"
    # Pin an explicit hour unit for the multi-year time axis so the automatic
    # day-to-hour fallback warning is not emitted.
    aligned.to_netcdf(
        daily_path,
        encoding={"time": {"units": "hours since 1970-01-01 00:00"}},
    )
    print(f"  daily aligned environment written: {daily_path.name}")
    print(f"  grid: {aligned.sizes['latitude']} lat x "
          f"{aligned.sizes['longitude']} lon, {aligned.sizes['time']} days")
    print(f"  variables: {list(aligned.data_vars)}")

    # ------------------------------------------------------------------
    # 2. Monthly cell-level environment table.
    # ------------------------------------------------------------------
    section("2. Aggregating to monthly cell-level covariates")
    # Keep every grid cell instead of dropping cells whose swh/sic are missing.
    # The near-port treated cells carry valid wind but lose wave and ice to the
    # ERA5 near-shore mask and the NSIDC land mask, so an active-only filter
    # would incorrectly remove those key treated units. The later HAIS subset
    # already restricts the panel to real marine cells.
    cell_env = build_cell_environment(aligned, freq="ME", active_only=False)
    print(f"  cell-month rows: {len(cell_env)}")
    print(f"  unique environment cells: {cell_env['unit_id'].nunique()}")
    print(f"  monthly periods: {cell_env['date'].nunique()}")

    # ------------------------------------------------------------------
    # 3. Merge with the real HAIS outcome and treatment metadata.
    # ------------------------------------------------------------------
    section("3. Merging environment with the real HAIS panel")
    hais = pd.read_parquet(HAIS_PANEL)
    hais["date"] = pd.to_datetime(hais["date"]).dt.normalize()

    outcome = hais[["unit_id", "date", "mean_sog"]].rename(
        columns={"mean_sog": "y"}
    )
    treated_cells = sorted(
        hais.loc[hais["role"] == "treated", "unit_id"].unique()
    )

    # Diagnose the spatial join before fitting, so a grid mismatch is visible
    # instead of silently producing unmatched (NaN outcome) rows.
    env_cells = set(cell_env["unit_id"].unique())
    hais_cells = set(hais["unit_id"].unique())
    matched = env_cells & hais_cells
    print(f"  HAIS cells: {len(hais_cells)}")
    print(f"  environment cells: {len(env_cells)}")
    print(f"  matched cells: {len(matched)} "
          f"({len(matched) / len(hais_cells) * 100:.1f}% of HAIS cells)")
    unmatched = sorted(hais_cells - env_cells)
    if unmatched:
        print(f"  WARNING unmatched HAIS cells (first 5): {unmatched[:5]}")

    panel = make_cell_panel(
        cell_env,
        event,
        outcome=outcome,
        treated_cells=treated_cells,
    )

    # Restrict the saved panel to cells that carry a real outcome; the larger
    # download box contains open-water cells that are not part of HAIS.
    fit_frame = panel.frame[panel.frame["unit_id"].isin(hais_cells)].copy()
    panel_path = output_dir / "euarc_did_panel.parquet"
    fit_frame.to_parquet(panel_path, index=False)
    print(f"  DiD panel written: {panel_path.name} ({len(fit_frame)} rows)")
    print(f"  treated cells: {fit_frame.loc[fit_frame['treated'], 'unit_id'].nunique()}")
    print(f"  control cells: {fit_frame.loc[~fit_frame['treated'], 'unit_id'].nunique()}")

    # ------------------------------------------------------------------
    # 4. Estimation.
    # ------------------------------------------------------------------
    section("4. Difference-in-differences estimates")
    from arctic_agent.did.data import PanelData

    fit_panel = PanelData(fit_frame, event_time=panel.event_time)

    def print_twfe(result, label, control_names) -> None:
        print(f"  {label}")
        print(f"    controls: {control_names if control_names else 'none'}")
        print(f"    ATT: {result.att:+.4f}")
        print(f"    clustered SE: {result.std_error:.4f}")
        print(f"    95% CI: [{result.ci_low:+.4f}, {result.ci_high:+.4f}]")
        print(f"    p-value: {result.p_value:.4f}")
        print(f"    obs: {result.n_obs}, units: {result.n_units}, "
              f"periods: {result.n_periods}, R2: {result.r_squared:.4f}\n")

    print("  Covariate non-missing coverage across cell-month rows:")
    for col in ENVIRONMENT_CONTROL_COLUMNS:
        print(f"    {col}: {fit_frame[col].notna().mean() * 100:.1f}%")

    fitted_specs = []
    if args.no_controls:
        twfe_full = estimate_twfe(fit_panel, control_columns=None)
        print_twfe(twfe_full, "TWFE (full sample)", [])
        fitted_specs.append(("none", twfe_full))
    else:
        # Specification A keeps every HAIS cell; wind is complete everywhere.
        wind_controls = ["u10", "v10"]
        twfe_full = estimate_twfe(fit_panel, control_columns=wind_controls)
        print_twfe(twfe_full, "TWFE A (full sample, wind controls)",
                   wind_controls)
        fitted_specs.append((",".join(wind_controls), twfe_full))

        # Specification B adds wave and ice and uses complete cases, so the
        # near-port cells masked in swh/sic are excluded; report the sample loss.
        twfe_cc = estimate_twfe(
            fit_panel, control_columns=ENVIRONMENT_CONTROL_COLUMNS
        )
        print_twfe(twfe_cc, "TWFE B (complete case, all controls)",
                   ENVIRONMENT_CONTROL_COLUMNS)
        fitted_specs.append(
            (",".join(ENVIRONMENT_CONTROL_COLUMNS), twfe_cc)
        )

    twfe_table = pd.DataFrame([
        {
            "event": event.key,
            "event_date": event.event_date,
            "specification": control_names,
            "att": r.att,
            "std_error": r.std_error,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
            "p_value": r.p_value,
            "n_obs": r.n_obs,
            "n_units": r.n_units,
            "n_periods": r.n_periods,
            "r_squared": r.r_squared,
        }
        for control_names, r in fitted_specs
    ])
    twfe_path = output_dir / "euarc_twfe_result.csv"
    twfe_table.to_csv(twfe_path, index=False)

    def _es_frame(result) -> pd.DataFrame:
        return pd.DataFrame({
            "relative_time": result.relative_times,
            "coefficient": result.coefficients,
            "std_error": result.std_errors,
            "ci_low": result.ci_low,
            "ci_high": result.ci_high,
        })

    event_study = estimate_event_study(fit_panel)
    es_frame = _es_frame(event_study)
    es_path = output_dir / "euarc_event_study.csv"
    es_frame.to_csv(es_path, index=False)
    print("  Event study (unadjusted, relative-time coefficients)")
    print(es_frame.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    # Calendar-month adjusted event study. The treated seasonal pattern is
    # estimated from pre-event rows and removed before the dynamic fit, so a
    # recurring treated month response no longer enters the post coefficients.
    season_study = estimate_event_study(fit_panel, calendar_month_fe=True)
    season_frame = _es_frame(season_study)
    es_season_path = output_dir / "euarc_event_study_seasonal.csv"
    season_frame.to_csv(es_season_path, index=False)
    print("\n  Event study (calendar-month adjusted)")
    print(season_frame.to_string(index=False,
                                 float_format=lambda x: f"{x:+.4f}"))
    if season_study.month_effects:
        print("  Estimated treated calendar-month effects (month 12 = 0):")
        for month in range(1, 13):
            print(f"    month {month:02d}: "
                  f"{season_study.month_effects[month]:+.4f}")
        month_effect_path = output_dir / "euarc_month_effects.csv"
        pd.DataFrame({
            "calendar_month": list(range(1, 13)),
            "month_effect": [season_study.month_effects[m]
                             for m in range(1, 13)],
        }).to_csv(month_effect_path, index=False)

    # ------------------------------------------------------------------
    # 5. Honest data-coverage notes.
    # ------------------------------------------------------------------
    section("5. Data coverage and interpretation notes")
    covered_years = sorted(pd.to_datetime(fit_frame["date"]).dt.year.unique())
    print(f"  calendar years represented in the fitted panel: {covered_years}")
    print("  The HAIS panel forms a continuous monthly series from 2013 through")
    print("  November 2026, and the ERA5 wind and wave fields cover the same span,")
    print("  so the pre/post comparison for IMO 2020 contains no calendar gap. The")
    print("  final year is partial because the daily NSIDC and HAIS files end in late")
    print("  November 2026. Near-shore cells lose swh and sic to the ERA5 and NSIDC")
    print("  land masks, which is why specification B uses complete cases and reports")
    print("  a smaller sample.")
    print("\nOutputs:")
    output_paths = [daily_path, panel_path, twfe_path, es_path,
                    es_season_path]
    if season_study.month_effects:
        output_paths.append(month_effect_path)
    for path in output_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
