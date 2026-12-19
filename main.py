"""One-click demonstration of the deterministic solver tools.

Run from this directory:
    python main.py

The vessel, voyage and price values below are illustrative placeholders. Replace
them with real vessel particulars and Bloomberg/PAME data before research use.
"""

from __future__ import annotations

import json
import pathlib
import sys

# Allow running directly from the project directory without installation.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from arctic_agent import (  # noqa: E402
    FuelOption,
    FuelType,
    MarketParams,
    VesselParams,
    VoyageParams,
    all_tool_schemas,
    compare_fuels,
    optimize_speed,
    tce_breakdown,
)


def main() -> None:
    # Illustrative bulk carrier particulars.
    vessel = VesselParams(
        name="Illustrative Handymax",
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
    market = MarketParams(
        fuel_price=600.0,
        daily_charter_rate=18000.0,
    )

    print("=" * 70)
    print("1. SPEED OPTIMIZATION")
    print("=" * 70)
    result = optimize_speed(vessel, voyage, market)
    print(f"Numerical optimum : {result.optimal_speed:.3f} knots")
    print(f"TCE at optimum    : {result.optimal_tce_per_day:,.0f} USD/day")
    print(f"Sea / total days  : {result.sea_days:.2f} / {result.total_days:.2f}")
    print(f"Bound hit         : {result.bound_hit}")
    if result.analytic_simple_speed is not None:
        print(f"Simple analytic   : {result.analytic_simple_speed:.3f} knots "
              "(no port, no aux)")
    if result.analytic_ronen_speed is not None:
        print(f"Ronen analytic    : {result.analytic_ronen_speed:.3f} knots")
    print(f"Method            : {result.method}")

    print("\nTCE across candidate speeds:")
    for speed in (8.0, 10.0, 12.0, 13.0, 14.0, 15.0):
        bd = tce_breakdown(vessel, voyage, market.fuel_price, speed)
        print(f"  {speed:4.1f} kn -> TCE {bd.tce_per_day:9,.0f} USD/day, "
              f"fuel {bd.fuel_cost:11,.0f} USD")

    print("\n" + "=" * 70)
    print("2. FUEL COMPARISON AT THE OPTIMAL SPEED")
    print("=" * 70)
    options = [
        FuelOption(
            fuel=FuelType.HSFO,
            price=450.0,
            requires_scrubber=True,
            scrubber_day_cost=2500.0,
            compliant=True,
        ),
        FuelOption(fuel=FuelType.VLSFO, price=600.0, compliant=True),
        FuelOption(fuel=FuelType.MGO, price=700.0, compliant=True),
    ]
    choice = compare_fuels(vessel, voyage, options, result.optimal_speed)
    for row in choice.options:
        print(
            f"  {row.fuel.value:5s} compliant={row.compliant!s:5s} "
            f"fuel {row.fuel_cost:11,.0f} + scrubber {row.scrubber_cost:10,.0f} "
            f"= {row.total_cost:11,.0f} USD"
        )
    print(f"Recommended: {choice.recommended_fuel.value}")
    print(f"Reason: {choice.reason}")

    print("\n" + "=" * 70)
    print("3. DeepSeek/OpenAI TOOL SCHEMAS (passed to the LLM)")
    print("=" * 70)
    schemas = all_tool_schemas()
    print(f"Number of tools: {len(schemas)}")
    print(json.dumps(schemas[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
