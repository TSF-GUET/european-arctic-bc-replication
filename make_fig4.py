"""Render the extended empirical figure (fig4_empirical).

Every panel is computed from the real European-Arctic DiD panel
(``outputs/euarc_did_panel.parquet``). The four panels are the long-run speed
time series with the two policy dates, the group-wise speed distribution, the
speed-wind relationship, and a placebo permutation distribution. The output is
written into ``outputs`` as both PDF and PNG.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "outputs" / "euarc_did_panel.parquet"
OUT = ROOT / "outputs"

rng = np.random.default_rng(20240701)


def main():
    df = pd.read_parquet(PANEL)
    df["treated"] = df["treated"].astype(int)
    df["post"] = df["post"].astype(int)
    df["wind"] = np.sqrt(df["u10"] ** 2 + df["v10"] ** 2)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    ax_ts, ax_box, ax_wind, ax_placebo = axes.flat

    # Panel (a): monthly mean speed time series, treated versus control.
    ts = df.dropna(subset=["y"]).groupby(["date", "treated"])["y"] \
        .mean().unstack()
    dates = ts.index
    ax_ts.plot(dates, ts[1], color="#1f5fb4", linewidth=1.5, label="Treated")
    ax_ts.plot(dates, ts[0], color="#9e9e9e", linewidth=1.5, label="Control")
    policy_dates = [pd.Timestamp("2020-01-31"), pd.Timestamp("2024-07-31")]
    policy_labels = ["IMO 2020 sulfur cap", "2024 Arctic HFO ban"]
    for d, lab in zip(policy_dates, policy_labels):
        ax_ts.axvline(d, color="#d62728", linestyle="--", linewidth=1.0)
        ax_ts.annotate(
            lab, xy=(d, 1.0), xycoords=("data", "axes fraction"),
            xytext=(4, -2), textcoords="offset points",
            fontsize=8, color="#d62728", va="top", rotation=90,
        )
    ax_ts.set_xlabel("Calendar time")
    ax_ts.set_ylabel("Monthly mean speed (knots)")
    ax_ts.set_title("(a) Speed time series with the two policy events",
                    fontsize=10)
    ax_ts.legend(frameon=False, fontsize=9)
    ax_ts.grid(alpha=0.25, linewidth=0.5)

    # Panel (b): group-wise speed box plots.
    groups = [
        ("Treated, pre", df[(df.treated == 1) & (df.post == 0)]["y"]),
        ("Treated, post", df[(df.treated == 1) & (df.post == 1)]["y"]),
        ("Control, pre", df[(df.treated == 0) & (df.post == 0)]["y"]),
        ("Control, post", df[(df.treated == 0) & (df.post == 1)]["y"]),
    ]
    data = [g.dropna().to_numpy() for _, g in groups]
    bp = ax_box.boxplot(
        data, patch_artist=True, showfliers=True, widths=0.6,
        flierprops=dict(marker=".", markersize=2, alpha=0.4),
        medianprops=dict(color="black", linewidth=1.2),
    )
    box_colors = ["#9ec0e8", "#1f5fb4", "#cfcfcf", "#8a8a8a"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.7)
    ax_box.set_xticklabels([n for n, _ in groups], rotation=15, fontsize=8)
    ax_box.set_ylabel("Speed (knots)")
    ax_box.set_title("(b) Speed distributions by group and period",
                     fontsize=10)
    ax_box.grid(axis="y", alpha=0.25, linewidth=0.5)

    # Panel (c): speed versus wind, sampled scatter with group fits.
    sub = df.dropna(subset=["y"])
    for treated, color, label in [
        (1, "#1f5fb4", "Treated"), (0, "#9e9e9e", "Control"),
    ]:
        part = sub[sub.treated == treated]
        if len(part) > 1200:
            part = part.sample(1200, random_state=7)
        ax_wind.scatter(
            part["wind"], part["y"], s=8, color=color, alpha=0.35,
            label=label,
        )
        full = sub[sub.treated == treated]
        slope, intercept = np.polyfit(full["wind"], full["y"], 1)
        xline = np.linspace(full["wind"].min(), full["wind"].max(), 50)
        ax_wind.plot(
            xline, slope * xline + intercept, color=color, linewidth=1.8,
            label=f"{label} fit: {slope:+.2f} knot per m/s",
        )
    ax_wind.set_xlabel("Wind speed (m/s)")
    ax_wind.set_ylabel("Speed (knots)")
    ax_wind.set_title("(c) Speed versus wind speed", fontsize=10)
    ax_wind.legend(frameon=False, fontsize=8)
    ax_wind.grid(alpha=0.25, linewidth=0.5)

    # Panel (d): placebo permutation test at the unit level. The group means
    # are weighted by observation counts so that the benchmark effect matches
    # the observation-weighted 2x2 estimate reported in the manuscript.
    agg = sub.groupby(["unit_id", "post"])["y"].agg(["mean", "count"])
    unit_treated = sub.groupby("unit_id")["treated"].first()
    unit_index = unit_treated.index
    mean_post = agg.xs(1, level="post")["mean"].reindex(unit_index).to_numpy()
    mean_pre = agg.xs(0, level="post")["mean"].reindex(unit_index).to_numpy()
    n_post = agg.xs(1, level="post")["count"].reindex(unit_index).to_numpy()
    n_pre = agg.xs(0, level="post")["count"].reindex(unit_index).to_numpy()
    labels = unit_treated.to_numpy().astype(int)

    valid = ~(np.isnan(mean_post) | np.isnan(mean_pre) |
              np.isnan(n_post) | np.isnan(n_pre))
    mean_post = mean_post[valid]
    mean_pre = mean_pre[valid]
    n_post = n_post[valid]
    n_pre = n_pre[valid]
    labels = labels[valid]

    def did(vec):
        t = vec == 1

        def wmean(means, counts, mask):
            return np.sum(means[mask] * counts[mask]) / np.sum(counts[mask])

        treated_change = wmean(mean_post, n_post, t) - \
            wmean(mean_pre, n_pre, t)
        control_change = wmean(mean_post, n_post, ~t) - \
            wmean(mean_pre, n_pre, ~t)
        return treated_change - control_change

    real = did(labels)
    n_perm = 400
    perm_values = np.empty(n_perm)
    for i in range(n_perm):
        perm_values[i] = did(rng.permutation(labels))
    emp_p = (np.abs(perm_values) >= abs(real)).mean()

    ax_placebo.hist(
        perm_values, bins=28, color="#9ec0e8", edgecolor="black",
        linewidth=0.5,
    )
    ax_placebo.axvline(
        real, color="#d62728", linestyle="--", linewidth=1.4,
        label=f"Observed 2x2 = {real:.3f}",
    )
    ax_placebo.axvline(0, color="black", linewidth=0.8)
    ax_placebo.set_xlabel("Permuted 2x2 effect (knots)")
    ax_placebo.set_ylabel("Frequency")
    p_text = f"{emp_p:.3f}" if emp_p > 0 else f"< {1.0 / n_perm:.3f}"
    ax_placebo.set_title(
        f"(d) Placebo permutation (empirical two-sided p = {p_text})",
        fontsize=10,
    )
    ax_placebo.legend(frameon=False, fontsize=9)
    ax_placebo.grid(axis="y", alpha=0.25, linewidth=0.5)

    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig4_empirical.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig4_empirical.png", dpi=200, bbox_inches="tight")
    print("written:", OUT / "fig4_empirical.pdf")

    # Console verification of the key statistics.
    print("unit-level observed 2x2 =", round(real, 4))
    print("permutation mean =", round(perm_values.mean(), 4),
          "SD =", round(perm_values.std(), 4))
    print("empirical two-sided p =", round(emp_p, 4))
    medians = [round(np.median(a), 3) for a in data]
    print("box medians:", dict(zip([n for n, _ in groups], medians)))
    for treated in (1, 0):
        full = sub[sub.treated == treated]
        sl = np.polyfit(full["wind"], full["y"], 1)[0]
        print(f"group {treated} wind slope =", round(sl, 4))


if __name__ == "__main__":
    main()
