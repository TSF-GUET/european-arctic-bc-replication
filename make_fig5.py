"""Render the heterogeneity forest plot (fig5_heterogeneity).

The plot reads ``outputs/heterogeneity_results.csv`` and shows the overall and
treated-region-specific effects with 95% cluster-robust confidence intervals.
The Longyear estimate is highlighted because it drives most of the pooled
effect. The output is written to ``outputs`` as PDF and PNG.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "outputs" / "heterogeneity_results.csv"
OUT = ROOT / "outputs"


def main():
    res = pd.read_csv(RES)
    order = ["Overall", "LONGYEAR", "NORTHCAPE"]
    res = res.set_index("sample").loc[order].reset_index()
    y_pos = np.arange(len(res))[::-1]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    colors = {"Overall": "#1f5fb4", "LONGYEAR": "#d62728",
              "NORTHCAPE": "#7f9fc4"}

    for y, (_, row) in zip(y_pos, res.iterrows()):
        sample_name = row["sample"]
        left = row.effect - row.ci_low
        right = row.ci_high - row.effect
        ax.errorbar(
            row.effect, y, xerr=[[left], [right]],
            fmt="s", markersize=8, capsize=5, capthick=1.2,
            color=colors[sample_name], ecolor=colors[sample_name],
            linewidth=1.5,
        )
        ax.text(
            row.ci_high + 0.04, y,
            f"{row.effect:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}]",
            va="center", fontsize=9,
        )

    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        ["Overall (all treated cells)",
         "Longyear treated cells vs controls",
         "North Cape treated cells vs controls"],
        fontsize=10,
    )
    ax.set_xlabel("Treatment effect on speed (knots), 95% cluster-robust CI")
    ax.set_title("Heterogeneity of the treatment effect across treated regions",
                 fontsize=11)
    ax.set_xlim(-0.05, res.ci_high.max() + 0.65)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_heterogeneity.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig5_heterogeneity.png", dpi=200, bbox_inches="tight")
    print("written:", OUT / "fig5_heterogeneity.pdf")


if __name__ == "__main__":
    main()
