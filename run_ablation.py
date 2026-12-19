"""One-click LLM ablation: lexical retrieval and rule-based decisions.

The script builds the online semantic retriever and a BM25 lexical retriever on
the same persistent chunks, compares both on the labeled policy questions, and
then runs a deterministic rule-based decider against the live agent's recorded
choices. It writes machine-readable outputs and a code-driven figure. Only the
semantic route calls the embedding endpoint, while the BM25 and rule routes run
offline.

Usage:
    python run_ablation.py
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent


def load_dotenv(path: pathlib.Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from arctic_agent.ablation import (  # noqa: E402
    LexicalRetriever,
    load_records_from_store,
    run_decision_ablation,
    run_retrieval_ablation,
)
from arctic_agent.multiagent import FuelPriceSet  # noqa: E402
from arctic_agent.rag import (  # noqa: E402
    EmbeddingConfig,
    PolicyRetriever,
    RAGConfig,
    VectorStore,
    build_embedder,
)
from arctic_agent.schemas import VesselParams, VoyageParams  # noqa: E402
from run_rag_eval import CASES  # noqa: E402

EVAL_CUTOFF = 2023
TOP_K = 5

# Final fuel choices recorded in the latest online agent audits.
LLM_CHOICES = {"event1": "HSFO", "event2": "VLSFO"}


def build_context():
    vessel = VesselParams(
        name="baseline",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        dwt=60000,
        v_min=8.0,
        v_max=15.5,
    )
    voyage = VoyageParams(
        distance_nm=8000,
        port_days=4,
        port_canal_fee=150000,
        freight_revenue=1200000,
    )
    prices = FuelPriceSet(hsfo=450.0, vlsfo=600.0, mgo=700.0)
    return vessel, voyage, prices


def make_figure(retrieval_ablation, decision_ablation, hash_top1, outputs) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    # Panel A: retrieval top-1 accuracy across three routes.
    routes = ["Semantic", "BM25", "Hash"]
    values = [
        retrieval_ablation.summary.semantic_top1_accuracy,
        retrieval_ablation.summary.lexical_top1_accuracy,
        hash_top1,
    ]
    colors = ["#1f6f8b", "#c0843d", "#c0504d"]
    bars = axes[0].bar(routes, values, color=colors)
    for bar, value in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                     f"{value:.2f}", ha="center", fontsize=9)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Top-1 accuracy")
    axes[0].set_title("Retrieval top-1 accuracy")

    # Panel B: per-question lexical top-1 correctness.
    q_index = np.arange(len(retrieval_ablation.rows))
    correct = [
        1 if row.lexical_top1_correct else 0
        for row in retrieval_ablation.rows
    ]
    axes[1].barh(q_index, correct, color="#c0843d")
    axes[1].set_yticks(q_index)
    axes[1].set_yticklabels([f"Q{i + 1}" for i in q_index])
    axes[1].set_xlim(0, 1.25)
    axes[1].set_xlabel("BM25 top-1 correct")
    axes[1].set_title("Per-question BM25 correctness")
    axes[1].invert_yaxis()

    # Panel C: rule versus LLM decision agreement per event.
    events = list(decision_ablation.agreement.keys())
    agree = [
        1 if decision_ablation.agreement[e] else 0 for e in events
    ]
    bars = axes[2].bar(events, agree, color="#4f8a52")
    for bar, value in zip(bars, agree):
        axes[2].text(bar.get_x() + bar.get_width() / 2, value + 0.03,
                     "match" if value else "differ", ha="center", fontsize=9)
    axes[2].set_ylim(0, 1.15)
    axes[2].set_ylabel("Rule vs LLM agreement")
    axes[2].set_title("Decision agreement per event")

    fig.tight_layout()
    fig.savefig(outputs / "fig11_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(outputs / "fig11_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    embedding_cfg = EmbeddingConfig()
    if not embedding_cfg.api_key:
        raise SystemExit("Set EMBED_API_KEY in .env before running the ablation.")

    rag_config = RAGConfig()
    rag_config.corpus_dir = ROOT / "corpus" / "policy"
    rag_config.qdrant_path = ROOT / "data" / "qdrant"

    embedder = build_embedder(embedding_cfg)
    store = VectorStore(rag_config, embedder.dimension)
    if store.count() == 0:
        raise SystemExit("Persistent store is empty. Run run_rag_online.py first.")

    semantic_retriever = PolicyRetriever(embedder, store, rag_config)
    records = load_records_from_store(store)
    lexical_retriever = LexicalRetriever(records)
    print("Chunks loaded for BM25:", len(records))

    retrieval_ablation = run_retrieval_ablation(
        semantic_retriever, lexical_retriever, CASES, EVAL_CUTOFF, TOP_K
    )
    store.close()

    vessel, voyage, prices = build_context()
    decision_ablation = run_decision_ablation(
        vessel, voyage, prices, LLM_CHOICES
    )

    hash_top1 = 0.0
    hash_summary_path = ROOT / "outputs" / "rag_eval_summary.json"
    if hash_summary_path.exists():
        hash_top1 = json.loads(
            hash_summary_path.read_text(encoding="utf-8")
        )["offline"]["top1_accuracy"]

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eval_cutoff": EVAL_CUTOFF,
        "retrieval": json.loads(retrieval_ablation.model_dump_json()),
        "decision": json.loads(decision_ablation.model_dump_json()),
        "hash_top1_reference": hash_top1,
    }
    out_path = outputs / "ablation_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    make_figure(retrieval_ablation, decision_ablation, hash_top1, outputs)

    print("Retrieval summary:", retrieval_ablation.summary)
    print("Decision agreement:", decision_ablation.agreement,
          "| overall:", decision_ablation.overall_agreement)
    for decision in decision_ablation.decisions:
        print(
            f"  {decision.event}: rule selects {decision.chosen_fuel} "
            f"at {decision.chosen_speed:.3f} kn"
        )
    print("Saved:", out_path.name, "and fig11_ablation.png/.pdf")


if __name__ == "__main__":
    main()
