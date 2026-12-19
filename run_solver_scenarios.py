"""Deterministic solver scenario analysis.

The observation-level 45-degree comparison is not identifiable because the
monthly panel lacks freight, bunker and voyage parameters. This script instead
exercises the deterministic solver on a fixed reference vessel over explicit
market scenarios, which is the behavior the agent would obtain through its
tools. The four panels show the TCE curve, the optimal speed against the
bunker price and the freight revenue, and the family of TCE curves across
bunker prices. Outputs are written to ``outputs``.
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"C:\Users\Administrator\Desktop\arctic_agent")
sys.path.insert(0, str(ROOT))

from arctic_agent import (  # noqa: E402
    MarketParams,
    VesselParams,
    VoyageParams,
    optimize_speed,
    tce_breakdown,
)

OUT = ROOT / "outputs"


def base_parts():
    vessel = VesselParams(
        name="Reference Handymax",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        dwt=60000.0,
        v_min=8.0,
        v_max=15.0,
        ice_speed_cap=None,
    )
    voyage = VoyageParams(
        distance_nm=8000.0,
        port_days=4.0,
        port_canal_fee=150000.0,
        freight_revenue=1200000.0,
    )
    market = MarketParams(fuel_price=600.0, daily_charter_rate=18000.0)
    return vessel, voyage, market


def main():
    vessel, voyage, market = base_parts()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    ax_curve, ax_fuel, ax_freight, ax_family = axes.flat

    # Panel (a): TCE curve with the optimum.
    speeds = np.linspace(8.0, 15.0, 60)
    tce = np.array([
        tce_breakdown(vessel, voyage, market.fuel_price, v).tce_per_day
        for v in speeds
    ])
    base_opt = optimize_speed(vessel, voyage, market)
    v_star = base_opt.optimal_speed
    ax_curve.plot(speeds, tce, color="#1f5fb4", linewidth=1.6)
    ax_curve.axvline(v_star, color="#d62728", linestyle="--", linewidth=1.2,
                     label=f"Optimal speed = {v_star:.2f} knots")
    ax_curve.set_xlabel("Speed (knots)")
    ax_curve.set_ylabel("TCE per day (USD)")
    ax_curve.set_title("(a) TCE curve and the optimal speed", fontsize=10)
    ax_curve.legend(frameon=False, fontsize=9)
    ax_curve.grid(alpha=0.25, linewidth=0.5)

    # Panel (b): optimal speed against the bunker price.
    fuel_prices = np.linspace(300.0, 1000.0, 25)
    opt_fuel = np.array([
        optimize_speed(vessel, voyage,
                       MarketParams(fuel_price=p,
                                    daily_charter_rate=market.daily_charter_rate)
                       ).optimal_speed
        for p in fuel_prices
    ])
    ax_fuel.plot(fuel_prices, opt_fuel, color="#1f5fb4", marker="o",
                 markersize=3, linewidth=1.4)
    ax_fuel.set_xlabel("Bunker price (USD/tonne)")
    ax_fuel.set_ylabel("Optimal speed (knots)")
    ax_fuel.set_title("(b) Slow steaming as bunker prices rise", fontsize=10)
    ax_fuel.grid(alpha=0.25, linewidth=0.5)

    # Panel (c): optimal speed against freight revenue.
    revenues = np.linspace(600000.0, 2000000.0, 25)
    opt_rev = np.array([
        optimize_speed(
            vessel,
            VoyageParams(distance_nm=voyage.distance_nm,
                         port_days=voyage.port_days,
                         port_canal_fee=voyage.port_canal_fee,
                         freight_revenue=r),
            market,
        ).optimal_speed
        for r in revenues
    ])
    ax_freight.plot(revenues / 1e6, opt_rev, color="#1f5fb4", marker="o",
                    markersize=3, linewidth=1.4)
    ax_freight.set_xlabel("Freight revenue (million USD)")
    ax_freight.set_ylabel("Optimal speed (knots)")
    ax_freight.set_title("(c) Faster speed as freight revenue rises",
                         fontsize=10)
    ax_freight.grid(alpha=0.25, linewidth=0.5)

    # Panel (d): family of TCE curves across bunker prices.
    for price, color in [(300.0, "#9ec0e8"), (600.0, "#1f5fb4"),
                         (900.0, "#0b2f63")]:
        curve = np.array([
            tce_breakdown(vessel, voyage, price, v).tce_per_day
            for v in speeds
        ])
        opt = optimize_speed(
            vessel, voyage,
            MarketParams(fuel_price=price,
                         daily_charter_rate=market.daily_charter_rate),
        ).optimal_speed
        ax_family.plot(speeds, curve, color=color, linewidth=1.5,
                       label=f"Bunker {price:.0f}, v*={opt:.2f}")
    ax_family.set_xlabel("Speed (knots)")
    ax_family.set_ylabel("TCE per day (USD)")
    ax_family.set_title("(d) TCE curves across bunker scenarios", fontsize=10)
    ax_family.legend(frameon=False, fontsize=8)
    ax_family.grid(alpha=0.25, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig6_solver_scenarios.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig6_solver_scenarios.png", dpi=200,
                bbox_inches="tight")
    print("written:", OUT / "fig6_solver_scenarios.pdf")
    print("baseline optimal speed:", round(v_star, 4))
    print("v* at fuel 300:", round(opt_fuel[0], 3),
          "at 1000:", round(opt_fuel[-1], 3))
    print("v* at revenue 0.6m:", round(opt_rev[0], 3),
          "at 2.0m:", round(opt_rev[-1], 3))


if __name__ == "__main__":
    main()
