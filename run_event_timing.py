"""Run the 2020 event-timing diagnostics on the real panel.

The script loads the monthly DiD panel, runs the narrow-window, within-treated
and structural-break tests, writes a JSON report and a code-driven figure, and
prints the key statistics.

Usage:
    python run_event_timing.py
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from arctic_agent.event_timing import (  # noqa: E402
    EVENT_2020,
    run_event_timing,
    seasonally_adjusted_treated,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


def make_figure(panel, report) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # Panel A: narrow-window effect with its confidence interval.
    narrow = report.narrow_window
    axes[0].bar(["TWFE 2018-2021"], [narrow.twfe_att], color="#1f6f8b",
                width=0.5)
    axes[0].errorbar(
        0, narrow.twfe_att,
        yerr=[[narrow.twfe_att - narrow.twfe_ci_low],
              [narrow.twfe_ci_high - narrow.twfe_att]],
        fmt="none", color="black", capsize=5, lw=1.2,
    )
    axes[0].scatter([0], [narrow.two_by_two_att], color="#c0504d", zorder=3,
                    label="Two-by-two")
    axes[0].axhline(0, color="gray", lw=0.8, ls="--")
    axes[0].set_ylabel("Estimated 2020 effect (knots)")
    axes[0].set_title(
        f"Narrow-window effect (p = {narrow.twfe_p_value:.3f})"
    )
    axes[0].legend(frameon=False, fontsize=8)

    # Panel B: seasonally adjusted treated series with the event marker.
    series = seasonally_adjusted_treated(panel)
    axes[1].plot(series["date"], series["adj_y"], color="#1f6f8b", lw=1.1)
    axes[1].axvline(EVENT_2020, color="#c0504d", ls="--", lw=1.2,
                    label="Jan 2020")
    shift = report.within_treated.level_shift_2020
    axes[1].set_title(f"Within-treated shift = {shift:.3f}")
    axes[1].set_ylabel("Seasonally adjusted speed (knots)")
    axes[1].legend(frameon=False, fontsize=8)

    # Panel C: Chow F profile with the best break and the 2020 position.
    break_report = report.structural_break
    dates = pd.to_datetime([p.date for p in break_report.profile])
    f_values = [p.chow_f for p in break_report.profile]
    axes[2].plot(dates, f_values, color="#7a5195", lw=1.2)
    best_date = pd.to_datetime(break_report.best_break_date)
    axes[2].axvline(best_date, color="#3f8f6b", ls="-", lw=1.2,
                    label=f"Best break {break_report.best_break_date}")
    axes[2].axvline(EVENT_2020, color="#c0504d", ls="--", lw=1.2,
                    label="Jan 2020")
    axes[2].set_title(
        f"2020 rank {break_report.rank_of_2020} of "
        f"{break_report.n_candidates}"
    )
    axes[2].set_ylabel("Chow F statistic")
    axes[2].legend(frameon=False, fontsize=7)

    fig.tight_layout()
    outputs = ROOT / "outputs"
    fig.savefig(outputs / "fig16_event_timing.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(outputs / "fig16_event_timing.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    panel = pd.read_parquet(PANEL_PATH)
    report = run_event_timing(panel)

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    json_path = outputs / "event_timing.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    make_figure(panel, report)
    print(json.dumps(report.model_dump(), indent=2)[:2600])
    print("Saved:", json_path)
    print("Saved:", outputs / "fig16_event_timing.png")


if __name__ == "__main__":
    main()
