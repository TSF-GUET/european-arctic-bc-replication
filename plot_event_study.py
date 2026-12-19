"""Plot the unadjusted and calendar-month-adjusted event studies.

The script reads the CSV outputs written by ``build_euarc_did.py`` and renders
a two-panel figure: the dynamic event-study coefficients with 95% confidence
intervals on top, and the estimated treated calendar-month effects below. It
is fully deterministic and depends only on the saved CSV files, so it can be
re-run without touching the raw AIS or ERA5 data.

Usage
-----
    python plot_event_study.py
    python plot_event_study.py --output-dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _load_event_study(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame.sort_values("relative_time").reset_index(drop=True)


def plot_event_studies(output_dir: Path) -> tuple[Path, Path]:
    unadjusted = _load_event_study(output_dir / "euarc_event_study.csv")
    adjusted = _load_event_study(
        output_dir / "euarc_event_study_seasonal.csv"
    )
    month_effects = pd.read_csv(output_dir / "euarc_month_effects.csv")

    fig, (ax_dyn, ax_month) = plt.subplots(
        2, 1, figsize=(9, 8.2), gridspec_kw={"height_ratios": [2.1, 1.0]}
    )

    # Upper panel: dynamic event-study coefficients.
    for frame, color, label, marker in (
        (unadjusted, "#9e9e9e", "Unadjusted", "o"),
        (adjusted, "#1f5fb4", "Calendar-month adjusted", "s"),
    ):
        x = frame["relative_time"].to_numpy()
        beta = frame["coefficient"].to_numpy()
        lower = frame["ci_low"].to_numpy()
        upper = frame["ci_high"].to_numpy()
        ax_dyn.errorbar(
            x, beta,
            yerr=(beta - lower, upper - beta),
            fmt=marker + "-", color=color, label=label,
            markersize=3.5, linewidth=1.4, capsize=2.5, alpha=0.9,
        )

    ax_dyn.axhline(0, color="black", linewidth=0.8)
    ax_dyn.axvline(-0.5, color="#d62728", linestyle="--", linewidth=1.0)
    ax_dyn.axvline(-1, color="#777777", linestyle=":", linewidth=0.9)
    ax_dyn.annotate(
        "event month (0)", xy=(-0.5, ax_dyn.get_ylim()[1]),
        xytext=(2, 0), textcoords="offset points",
        fontsize=8, color="#d62728", va="top",
    )
    ax_dyn.set_xlabel("Event time (months relative to policy)")
    ax_dyn.set_ylabel(r"Estimated coefficient on treated $\times$ period")
    ax_dyn.set_title(
        "Event study before and after treated-season adjustment",
        fontsize=11,
    )
    ax_dyn.legend(frameon=False, loc="upper left", fontsize=9)
    ax_dyn.grid(alpha=0.25, linewidth=0.5)

    # Lower panel: treated calendar-month effects.
    months = month_effects["calendar_month"].to_numpy()
    effects = month_effects["month_effect"].to_numpy()
    bar_colors = [
        "#e07b39" if m in (6, 7, 8) else "#8fb3dd" for m in months
    ]
    ax_month.bar(months, effects, color=bar_colors, edgecolor="black",
                 linewidth=0.5)
    ax_month.axhline(0, color="black", linewidth=0.8)
    ax_month.set_xticks(range(1, 13))
    ax_month.set_xlabel("Calendar month")
    ax_month.set_ylabel("Month effect")
    ax_month.set_title(
        "Estimated treated calendar-month effects (December = 0)",
        fontsize=10,
    )
    ax_month.grid(axis="y", alpha=0.25, linewidth=0.5)

    fig.tight_layout(h_pad=2.0)
    png_path = output_dir / "euarc_event_study_compare.png"
    pdf_path = output_dir / "euarc_event_study_compare.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"),
        help="Directory holding the build_euarc_did CSV outputs.",
    )
    args = parser.parse_args()
    png_path, pdf_path = plot_event_studies(args.output_dir)
    print(f"PNG written: {png_path}")
    print(f"PDF written: {pdf_path}")


if __name__ == "__main__":
    main()
