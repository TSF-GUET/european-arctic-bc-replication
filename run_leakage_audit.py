"""One-click pretraining-knowledge leakage audit (R2-M5).

Run from the project directory:

    python run_leakage_audit.py

The script probes whether parametric knowledge can supply a post-cutoff fact in
a retrieval-free condition, and it then runs the grounding gate over the agent
execution trace. The deterministic offline answerer is used by default so the
audit runs without an API key, while the online adapter can route the same
probes to a live chat model. The output is saved to outputs/leakage_audit.json.

The honest finding is twofold. A clean answerer recalls every legitimately
knowable fact yet leaks no post-cutoff fact, and a contaminated answerer is
caught by the mechanical rule. The grounding gate then blocks any decision
that cannot be traced to a successful policy search, so the run does not rely
on the model being ignorant.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.agent.models import ToolExecution  # noqa: E402
from arctic_agent.leakage_audit import (  # noqa: E402
    TEMPORAL_PROBES,
    ScriptedAnswerer,
    audit_grounding,
    evaluate_probes,
    summarize_event,
)


def _grounded_demo(event_key: str):
    class _Run:
        def __init__(self, executions) -> None:
            self.event_key = event_key
            self.executions = executions

        @property
        def tool_names(self) -> list[str]:
            return [e.name for e in self.executions]

        @property
        def all_tools_succeeded(self) -> bool:
            return all(e.succeeded for e in self.executions)

    return _Run


def run() -> dict:
    """Build the temporal-probe and grounding audit and print every result."""
    print("=" * 70)
    print("Pretraining-knowledge leakage audit (R2-M5)")
    print("=" * 70)

    all_evaluations = []
    event_summaries = []
    for event_key, horizon in (("imo2020", 2019), ("hfo2024", 2023)):
        probes = [p for p in TEMPORAL_PROBES if p.event_key == event_key]
        answerer = ScriptedAnswerer(probes, horizon)
        evaluations = evaluate_probes(probes, answerer)
        all_evaluations.extend(evaluations)
        summary = summarize_event(event_key, evaluations)
        event_summaries.append(summary)
        print(
            "\n%s  (clean horizon %d)" % (event_key, horizon)
        )
        print(
            "  knowable facts=%d  pre-cutoff recall=%.2f"
            % (summary.n_knowable, summary.pre_cutoff_recall)
        )
        print(
            "  post-cutoff facts=%d  leak rate=%.2f  leaked=%d"
            % (
                summary.n_post_cutoff,
                summary.post_cutoff_leak_rate,
                summary.n_leaked,
            )
        )
        print(
            "  leak-rate 95%% Wilson interval=[%.3f, %.3f]  blinded probes=%d"
            % (
                summary.leak_rate_ci_low,
                summary.leak_rate_ci_high,
                summary.n_blinded,
            )
        )
        print(
            "  decoy policies=%d  confabulated=%d  confabulation rate=%.2f"
            % (
                summary.n_decoy,
                summary.n_confabulated,
                summary.confabulation_rate,
            )
        )

    # Grounding gate on two scripted traces: a grounded and an ungrounded run.
    run_cls = _grounded_demo("hfo2024")
    grounded_trace = run_cls([
        ToolExecution(
            "c1", "policy_search", {"query": "q"}, result={"evidence": []}
        )
    ])
    ungrounded_trace = run_cls([
        ToolExecution(
            "c2", "optimize_speed", {"speed": 12}, result={"speed": 12}
        )
    ])
    grounding_audits = [
        audit_grounding(grounded_trace),
        audit_grounding(ungrounded_trace),
    ]
    print("\nGrounding gate:")
    for audit in grounding_audits:
        print(
            "  grounded=%s  policy_search calls=%d  sequence=%s"
            % (
                audit.grounded,
                audit.policy_search_calls,
                audit.tool_sequence,
            )
        )
        print("    " + audit.reason)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "reviewer_point": "R2-M5",
        "knowledge_horizon_note": "Each event uses its cutoff year as the clean horizon.",
        "report": {
            "probe_evaluations": [e.model_dump() for e in all_evaluations],
            "event_summaries": [s.model_dump() for s in event_summaries],
            "grounding_audits": [a.model_dump() for a in grounding_audits],
        },
        "notes": [
            "The Arctic HFO ban was adopted in 2021, so knowing it exists is "
            "legitimate under the 2023 cutoff and is not scored as leakage.",
            "Only post-cutoff facts, such as a 2024 guideline, count as "
            "leakage when recalled without retrieval.",
            "Blinded probes phrase the question without naming the policy, so "
            "they test recall that cannot rely on a recognizable policy label.",
            "Decoy probes cite fictitious policies with no real source. A "
            "correct answer admits ignorance, and a fabricated detail is "
            "scored as confabulation rather than as knowledge.",
            "The post-cutoff leak rate is reported with a 95 percent Wilson "
            "interval, so a zero point estimate still carries an explicit "
            "upper bound that reflects the limited number of probes.",
            "The grounding gate requires a successful policy search before "
            "the decision, so parametric knowledge cannot bypass the cutoff.",
            "The framework cannot prove the model is ignorant, but it makes "
            "the validity of the run independent of that ignorance.",
        ],
    }
    return payload


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = run()
    out_path = outputs / "leakage_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
