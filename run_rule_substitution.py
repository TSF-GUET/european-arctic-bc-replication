"""One-click audit of whether a deterministic rule can substitute for the LLM.

Run from the project directory:

    python run_rule_substitution.py

The script builds an offline decision grid that spans both events, six perturbed
contexts and five operator profiles, and it then reports three quantities. The
grounded choice agreement is given with a Wilson interval, the grounding
dependence counts contexts in which the rule cannot derive the compliance flag,
and the abstention audit checks failed retrieval. The output is saved to
outputs/rule_substitution.json.

The honest finding is narrow. The rule reproduces the final choice on every
grounded pair, because that choice is an argmax over tool-derived values, yet
the rule cannot start without the compliance flag that the language model
grounds in retrieved policy text. The language model is therefore an auditable
grounding and orchestration layer rather than an irreplaceable prediction box.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.rule_substitution import run_rule_substitution  # noqa: E402


def main() -> None:
    print("=" * 70)
    print("Rule-substitution audit (R1-C6 / R2-M4)")
    print("=" * 70)

    report = run_rule_substitution()
    agreement = report.agreement_summary
    dependence = report.grounding_dependence
    abstention = report.abstention_audit

    print("\nGrounded choice agreement:")
    print(
        "  pairs=%d  agree=%d  rate=%.2f  Wilson CI [%.2f, %.2f]"
        % (
            agreement.n_pairs,
            agreement.n_agree,
            agreement.agreement_rate,
            agreement.wilson_low,
            agreement.wilson_high,
        )
    )
    print("\nGrounding dependence:")
    print(
        "  contexts=%d  rule blocked without flag=%d  dependence=%.2f"
        % (
            dependence.n_contexts,
            dependence.n_rule_blocked,
            dependence.dependence_rate,
        )
    )
    print("\nAbstention under failed retrieval:")
    print(
        "  failed retrieval=%d  LLM abstain=%d  rule blocked=%d  "
        "force-fed ungrounded=%d"
        % (
            abstention.n_retrieval_failed,
            abstention.n_llm_abstain,
            abstention.n_rule_blocked,
            abstention.n_force_fed_ungrounded,
        )
    )
    print("\nLive LLM pairs:")
    print(
        "  pairs=%d  agreement=%.2f"
        % (report.live_llm_pairs, report.live_llm_agreement)
    )

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "reviewer_point": "R1-C6 / R2-M4",
        "report": report.model_dump(mode="json"),
        "notes": [
            "The reference policy is the deterministic strategy the system "
            "prompt requires, not a measurement of a live model.",
            "The final choice is an argmax over tool-derived values, so a rule "
            "reproduces it on every grounded pair.",
            "The rule cannot interpret policy text, and it cannot derive the "
            "compliance flag that the language model grounds in retrieval.",
            "A failed retrieval forces abstention, while a force-fed wrong flag "
            "would release an ungrounded decision that the gate prevents.",
        ],
    }
    out_path = outputs / "rule_substitution.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
