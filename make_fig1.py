"""Render the conceptual framework figure (fig1_structure).

The diagram is drawn entirely in code so that it can be regenerated without any
manual layout tool. It reproduces the original framework and adds the three
methodological components that were previously only described in the text:
  * the resistance and required-power stage, which is the physical upstream of
    the fuel cubing law;
  * the black-carbon mass E_BC produced from the fuel burn;
  * the calendar-month (FWL) adjustment inside the quasi-experimental engine.

The former "TCE and delta solver" label is shortened to "TCE solver" because
the DiD coefficient delta is estimated by the quasi-experimental engine rather
than by a deterministic tool. The output is written into ``outputs`` as both a
vector PDF and a raster PNG.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

# Palette sampled from the original figure.
C_INPUT = "#e5e5ff"
C_RAG = "#d1ffd1"
C_LLM = "#ffe3c7"
C_TOOL = "#eddbed"
C_EVENT = "#ffe5e5"
C_OUTPUT = "#d6f2fc"

E_INPUT = "#1a1a1a"
E_RAG = "#2f7d32"
E_LLM = "#1a1a1a"
E_TOOL = "#6a4c93"
E_EVENT = "#a53a47"
E_OUTPUT = "#1a1a1a"

GROUP = "#555555"

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "dejavuserif"


def box(ax, cx, cy, w, h, fill, edge, lines, title_bold=False, lw=1.2,
        fs=9.5):
    """Draw a rounded box with one or more centered text lines."""
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.6",
        linewidth=lw,
        edgecolor=edge,
        facecolor=fill,
        zorder=3,
    )
    ax.add_patch(patch)
    n = len(lines)
    span = min(h * 0.30, 1.7)
    for i, line in enumerate(lines):
        offset = (n - 1) / 2 - i
        weight = "bold" if (title_bold and i == 0) else "normal"
        size = fs + 0.7 if (title_bold and i == 0) else fs
        ax.text(
            cx,
            cy + offset * span,
            line,
            ha="center",
            va="center",
            fontsize=size,
            fontweight=weight,
            zorder=4,
        )
    return cx, cy, w, h


def group_box(ax, x, y, w, h, label, lx, ly, fs=9.5):
    """Draw a dashed rectangular group with an external label."""
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            fill=False,
            linewidth=1.1,
            edgecolor=GROUP,
            linestyle=(0, (4, 4)),
            zorder=2,
        )
    )
    ax.text(lx, ly, label, ha="center", va="center", fontsize=fs,
            color="#222222", zorder=4)


def arrow(ax, p1, p2, dashed=False, double=False, color="#111111", lw=1.1,
          ms=11):
    """Draw a straight arrow between two points."""
    style = "<|-|>" if double else "-|>"
    ls = (0, (4, 3)) if dashed else "solid"
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle=style,
            mutation_scale=ms,
            linewidth=lw,
            linestyle=ls,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
    )


def polyline(ax, points, end_arrow=True, color="#111111", lw=1.1, ms=11):
    """Draw an orthogonal polyline with an optional arrow on the last segment."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=2,
            solid_capstyle="round")
    if end_arrow:
        arrow(ax, points[-2], points[-1], color=color, lw=lw, ms=ms)


def main():
    fig, ax = plt.subplots(figsize=(11.6, 11.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ------------------------------------------------------------------ inputs
    env = box(ax, 14, 96, 24, 5.6, C_INPUT, E_INPUT,
              ["Environmental data", r"NSIDC SIC; ERA5 $u_{10},v_{10}$,swh"])
    pol = box(ax, 50, 96, 28, 5.6, C_INPUT, E_INPUT,
              ["Policy documents",
               "IMO 2020 global sulfur cap; 2024 Arctic HFO ban"])
    shp = box(ax, 86, 96, 24, 5.6, C_INPUT, E_INPUT,
              ["Shipping data", "AIS/ASTD voyages, speed"])

    # ------------------------------------------------------------- RAG group
    group_box(ax, 35, 69, 30, 21, "Knowledge\nretrieval (RAG)", 32.5, 79.5)
    emb = box(ax, 50, 85.5, 17, 4, C_RAG, E_RAG, ["Embedding model"])
    vec = box(ax, 50, 79.5, 20, 4, C_RAG, E_RAG, ["Vector store (Qdrant)"])
    ctx = box(ax, 50, 73.5, 20, 4, C_RAG, E_RAG, ["Context retrieval"])

    # --------------------------------------------------------------- LLM agent
    llm = box(
        ax, 40, 53, 30, 13, C_LLM, E_LLM,
        [
            "LLM agent",
            "non-structured understanding",
            "multimodal perception",
            "heterogeneous-agent decisions",
            "bounded tool-calling loop",
            r"one-way $W9$ config freeze",
        ],
        title_bold=True,
        lw=1.8,
        fs=9.2,
    )

    # ----------------------------------------------------- deterministic tools
    group_box(ax, 58.5, 38, 28.5, 28,
              "Deterministic tools\n(no LLM arithmetic)",
              92.5, 52, fs=8.6)
    tool_specs = [
        (63, ["Resistance & power", r"$R=R_f+R_r$; $P_E=Rv$"]),
        (57.5, ["Fuel cubing", r"$F(v)=F_d(v/v_d)^3$"]),
        (52, [r"Black carbon $E_{BC}$", r"$E_{BC}=F\,e_{BC}$"]),
        (46.5, ["Speed optimization", "scalar min.; Ronen closed form"]),
        (41, ["TCE solver"]),
    ]
    tools = []
    for cy, lines in tool_specs:
        tools.append(box(ax, 73, cy, 23, 4.3, C_TOOL, E_TOOL, lines, fs=8.8))

    # ------------------------------------------------------- two-event design
    group_box(ax, 8, 9, 84, 25, "Two-event quasi-experimental design",
              50, 35.2, fs=9.6)
    ev1 = box(ax, 21, 30, 21, 6, C_EVENT, E_EVENT,
              ["Event 1: IMO 2020", r"calibration, info $\leq 2019$"])
    did = box(
        ax, 50, 30, 24, 7, C_EVENT, E_EVENT,
        ["Quasi-experimental DiD engine", "TWFE; event study; clustered SE",
         "parallel trends; placebo diagnostics"],
        fs=8.8,
    )
    ev2 = box(ax, 79, 30, 21, 6, C_EVENT, E_EVENT,
              ["Event 2: HFO 2024", r"zero-shot validation, info $\leq 2023$"])
    cal = box(ax, 50, 21.5, 34, 5, C_EVENT, E_EVENT,
              ["Calendar-month adjustment", "FWL two-stage residualization"],
              fs=9.0)
    gate = box(ax, 50, 13.5, 30, 5, C_EVENT, E_EVENT,
               ["Validation gate",
                r"calibrate $\rightarrow$ external validate $\rightarrow$ "
                "extrapolate"],
               fs=9.0)

    # ----------------------------------------------------------------- output
    out = box(ax, 50, 4, 42, 5.6, C_OUTPUT, E_OUTPUT,
              ["Black-carbon mitigation and policy response",
               "counterfactual extrapolation to unobserved policies"])

    # ------------------------------------------------------------- connections
    # Policy documents feed the RAG chain, which then reaches the agent.
    arrow(ax, (50, 93.2), (50, 87.5))
    arrow(ax, (50, 83.5), (50, 81.5))
    arrow(ax, (50, 77.5), (50, 75.5))
    arrow(ax, (50, 71.5), (50, 59.5))

    # Environmental data route into the agent from the left.
    polyline(ax, [(14, 93.2), (14, 53), (25, 53)])

    # Shipping data route into the shared tool bus from the right.
    polyline(ax, [(86, 93.2), (86, 66), (60, 66), (60, 63)])

    # Agent calls every tool through a shared dashed bus; the double arrow on
    # the first link denotes both the call and the returned result.
    ax.plot([60, 60], [41, 63], color="#111111", linewidth=1.1,
            linestyle=(0, (4, 3)), zorder=2)
    arrow(ax, (55, 53), (60, 53), dashed=True, double=True)
    for t in tools:
        tcx, tcy = t[0], t[1]
        arrow(ax, (60, tcy), (61.5, tcy), dashed=True)

    # Agent output enters the quasi-experimental engine.
    polyline(ax, [(40, 46.5), (40, 38), (50, 38), (50, 33.5)])

    # Events point into the engine; the engine proceeds through the calendar
    # adjustment and the validation gate before reaching the final output.
    arrow(ax, (31.5, 30), (38, 30))
    arrow(ax, (68.5, 30), (62, 30))
    arrow(ax, (50, 26.5), (50, 24))
    arrow(ax, (50, 19), (50, 16))
    arrow(ax, (50, 11), (50, 6.8))

    OUT.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT / "fig1_structure.pdf"
    png_path = OUT / "fig1_structure.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"wrote {pdf_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
