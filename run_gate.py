"""Run the validation gate on a synthetic self-check and the real event.

The synthetic self-check compares the estimator's recovered effect with the
known implanted truth, so the gate should pass. The real-event gate has no
independent fleet-level simulated effect, so it blocks by default. Results are
written to outputs/gate_results.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.did import estimate_twfe, make_synthetic_panel  # noqa: E402
from arctic_agent.gate import GateConfig, evaluate_gate  # noqa: E402

# Frozen before the validation run: one standard error of tolerance.
config = GateConfig(tolerance=1.0)

# 1. Synthetic self-check: recover a known implanted effect.
synthetic = make_synthetic_panel(true_att=2.0)
recovered = estimate_twfe(synthetic)
synthetic_gate = evaluate_gate(
    observed=2.0,
    observed_se=recovered.std_error,
    simulated=recovered.att,
    config=config,
)

# 2. Real IMO 2020 event: no independent fleet-level simulation yet.
real_gate = evaluate_gate(
    observed=0.6556328028120169,
    observed_se=0.12458468074213334,
    simulated=None,
    config=config,
)

print("Synthetic self-check:")
print("  recovered effect :", round(recovered.att, 4))
print("  gate passed      :", synthetic_gate.passed)
print("  discrepancy (SE) :", round(synthetic_gate.standardized_discrepancy, 4))
print("Real-event gate:")
print("  gate passed      :", real_gate.passed)
print("  reason           :", real_gate.reason)

outputs = ROOT / "outputs"
outputs.mkdir(exist_ok=True)
payload = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "tolerance": config.tolerance,
    "synthetic_self_check": synthetic_gate.model_dump(),
    "real_event_gate": real_gate.model_dump(),
}
out_path = outputs / "gate_results.json"
out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print("Saved:", out_path)
