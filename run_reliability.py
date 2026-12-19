"""Offline, reproducible reliability study.

The study runs two conditions for each event. The greedy condition sets the
modeled choice-layer flip probability to zero, and it represents the
temperature-zero case. The stochastic condition applies a positive flip
probability as a high-temperature stress test. Every numeric value is produced
by the real deterministic tools, and the fixed seed makes the study fully
reproducible without a network or an API key.
"""

from __future__ import annotations

import json
import pathlib
from datetime import datetime

from arctic_agent.reliability import (
    EVENT_LABELS,
    OfflineChoiceRunner,
    run_reliability,
)

ROOT = pathlib.Path(__file__).resolve().parent
N_RUNS = 20
CONDITIONS = (
    ("greedy", 0.0, 0.0),
    ("stochastic", 0.3, 1.0),
)


def main() -> None:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_runs": N_RUNS,
        "events": {},
    }
    for event in EVENT_LABELS:
        payload["events"][event] = {}
        for label, flip_prob, temperature in CONDITIONS:
            runner = OfflineChoiceRunner(flip_prob=flip_prob, seed=2026)
            report = run_reliability(runner, event, N_RUNS, temperature)
            payload["events"][event][label] = json.loads(
                report.model_dump_json()
            )

    out = ROOT / "outputs" / "reliability_offline.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved:", out)
    for event in EVENT_LABELS:
        for label, _, _ in CONDITIONS:
            report = payload["events"][event][label]
            print(
                event,
                label,
                "agreement",
                round(report["agreement_rate"], 3),
                "modal",
                report["modal_fuel"],
                "deterministic",
                report["deterministic"],
            )


if __name__ == "__main__":
    main()
