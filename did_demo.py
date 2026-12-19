"""End-to-end demonstration of the two-event DiD baseline.

The demo runs on a synthetic panel with a known treatment effect, so the point
of the exercise is to show that (1) the TWFE estimator recovers the known
effect and the event-study path is flat before the event, and (2) the
diagnostic suite passes on a healthy panel but rejects a panel with broken
parallel trends. When real AIS aggregates arrive, replace the synthetic panel
with ``load_panel(...)`` and the same functions apply unchanged.

Run:
    python did_demo.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from arctic_agent.did import (
    attach_environment_controls,
    build_cell_environment,
    estimate_event_study,
    estimate_twfe,
    make_cell_panel,
    make_synthetic_panel,
    run_diagnostics,
)


def main() -> None:
    print("# Healthy synthetic panel (true ATT = 2.0)")
    panel = make_synthetic_panel(true_att=2.0)
    twfe = estimate_twfe(panel)
    print("TWFE   :", twfe.summary())

    event_study = estimate_event_study(panel)
    pre = event_study.pre_coefficients()
    print(
        "Pre-event coefficients (should be near 0): ",
        ", ".join(f"{v:.2f}" for v in pre),
    )
    post = [event_study.at(k) for k in event_study.post_times]
    print(
        "Post-event coefficients (should center on 2): ",
        ", ".join(f"{v:.2f}" for v in post),
    )

    report = run_diagnostics(panel, n_perm=100)
    print("\nDiagnostics:")
    for result in report.results:
        print(f"  [{'PASS' if result.passed else 'FAIL'}] {result.name}")
        print(f"         {result.detail}")
    print(f"Overall verdict: {'GO' if report.passed else 'NO-GO'}")

    print("\n# Panel with broken parallel trends (differential slope = 0.3)")
    broken = make_synthetic_panel(
        true_att=2.0, differential_trend=0.3, seed=7
    )
    print("Naive TWFE ATT:", round(estimate_twfe(broken).att, 3),
          "(biased relative to the true 2.0)")
    broken_report = run_diagnostics(broken, n_perm=100)
    for result in broken_report.results:
        print(f"  [{'PASS' if result.passed else 'FAIL'}] {result.name}")
    print(f"Overall verdict: {'GO' if broken_report.passed else 'NO-GO'}")

    print("\n# Aligned environmental controls (ERA5/NSIDC daily covariates)")
    period_ids = sorted(panel.frame["time"].unique())
    dates = np.asarray(
        np.datetime64("2019-01-01") + np.arange(panel.n_periods)
    )
    rng = np.random.default_rng(0)
    regional = pd.DataFrame({
        "date": dates,
        "u10": rng.normal(0, 1, panel.n_periods),
        "v10": rng.normal(0, 1, panel.n_periods),
        "swh": rng.random(panel.n_periods),
        "sic": rng.random(panel.n_periods),
    })
    enriched = attach_environment_controls(
        panel, regional, dict(zip(period_ids, dates))
    )
    attached = [c for c in ("u10", "v10", "swh", "sic")
                if c in enriched.frame.columns]
    print("Attached control columns:", attached)
    try:
        estimate_twfe(enriched, control_columns=["u10", "v10", "swh", "sic"])
    except ValueError as exc:
        print("Regional average cannot enter TWFE directly ->", exc)

    print("\n# Cell-level panel: covariates vary across cells (identifiable)")
    import xarray as xr

    cell_dates = np.array(
        np.datetime64("2019-06-01") + np.arange(24), dtype="datetime64[ns]"
    )
    clat = np.arange(66.0, 70.1, 1.0)
    clon = np.arange(-95.0, -89.9, 1.0)
    crng = np.random.default_rng(6)
    cshape = (len(cell_dates), len(clat), len(clon))
    grid_ds = xr.Dataset(
        {
            "u10": (("time", "latitude", "longitude"), crng.normal(0, 1, cshape)),
            "v10": (("time", "latitude", "longitude"), crng.normal(0, 1, cshape)),
            "swh": (("time", "latitude", "longitude"), crng.random(cshape)),
            "sic": (("time", "latitude", "longitude"), crng.random(cshape)),
        },
        coords={"time": cell_dates, "latitude": clat, "longitude": clon},
    )
    cell_env = build_cell_environment(grid_ds)
    cell_ids = sorted(cell_env.unit_id.unique())
    treated_cells = set(cell_ids[:12])
    event_date = pd.Timestamp("2019-06-12")

    @dataclass(frozen=True)
    class LocalEvent:
        event_date: str = "2019-06-12"

    y_frame = cell_env[["unit_id", "date"]].copy()
    active = y_frame.unit_id.isin(treated_cells) & (y_frame.date >= event_date)
    y_frame["y"] = crng.normal(0, 1, len(y_frame)) + 2.0 * active
    cell_panel = make_cell_panel(
        cell_env, LocalEvent(), outcome=y_frame, treated_cells=treated_cells
    )
    cell_result = estimate_twfe(
        cell_panel, control_columns=["u10", "v10", "swh", "sic"]
    )
    print(
        f"Cells: {cell_panel.n_units} | periods: {cell_panel.n_periods} | "
        f"TWFE ATT with controls: {cell_result.att:.3f} (known 2.0)"
    )


if __name__ == "__main__":
    main()
