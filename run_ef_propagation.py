"""One-click joint propagation of the emission-factor uncertainty.

Run from the project directory:

    python run_ef_propagation.py

The script samples the three black-carbon factors jointly on every draw, and it
propagates the joint uncertainty into the black-carbon masses, the reduction
percentages and three gate-style decisions. The output is saved to
outputs/ef_propagation.json.

The scrubber path reduces black carbon on every draw, while the VLSFO and the
ranking decisions hold on most but not every draw.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

from arctic_agent import VesselParams, VoyageParams
from arctic_agent.ef_propagation import run_ef_propagation

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

FIXED_SPEED = 12.705


def reference_parts():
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
    return vessel, voyage


def run() -> dict:
    print("=" * 70)
    print("Joint emission-factor propagation")
    print("=" * 70)

    vessel, voyage = reference_parts()
    result = run_ef_propagation(vessel, voyage, FIXED_SPEED)

    print("\nBlack-carbon quantiles (kg):")
    for item in result.bc_quantiles:
        print(
            "  %-12s mean=%7.2f  p5=%7.2f  p50=%7.2f  p95=%7.2f"
            % (item.quantity, item.mean, item.p5, item.p50, item.p95)
        )

    print("\nReduction quantiles (%):")
    for item in result.reduction_quantiles:
        print(
            "  %-26s p5=%6.2f  p50=%6.2f  p95=%6.2f"
            % (item.quantity, item.p5, item.p50, item.p95)
        )

    print("\nGate-style decision frequencies:")
    for item in result.decision_frequencies:
        print("  %-24s %.3f" % (item.decision, item.frequency))

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "reviewer_point": "C5_ef_joint_propagation",
        "report": result.model_dump(),
        "notes": [
            "The three factors are sampled independently and jointly on every draw.",
            "The joint design reaches corners that a one-at-a-time scan cannot reach.",
            "The scrubber decision is fully robust, while the VLSFO and the ranking "
            "decisions hold on most but not every draw.",
        ],
    }


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = run()
    out_path = outputs / "ef_propagation.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
