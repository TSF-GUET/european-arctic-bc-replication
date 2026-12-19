"""Retrieval quality evaluation: online semantic vs offline hash embedder.

Both embedders are run against the same curated corpus and the same query set,
which includes paraphrases so that semantic stability can be checked. Each query
carries an expected set of relevant document ids. The script reports the top-one
accuracy and the top-five recall, writes a comparison table and summary, and
produces a code-driven figure. The offline store is rebuilt in a temporary path
and removed at the end, so the persistent online index is never modified.

Usage:
    python run_rag_eval.py
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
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

from arctic_agent.rag import (  # noqa: E402
    EmbeddingConfig,
    OfflineHashEmbedder,
    PolicyRetriever,
    RAGConfig,
    VectorStore,
    build_embedder,
    ingest_directory,
)

EVAL_CUTOFF = 2023
TOP_K = 5

# Query, expected relevant documents (all visible under the 2023 cutoff).
CASES = [
    (
        "What is the global sulfur limit and which compliance options are available after 2020?",
        ["mepc280"],
    ),
    (
        "State the 0.50 percent mass cap entering into force in January 2020 and the ways to comply.",
        ["mepc280"],
    ),
    (
        "Can a vessel keep burning heavy fuel oil with an exhaust gas cleaning system under the sulfur cap?",
        ["mepc280", "mepc259"],
    ),
    (
        "Is heavy fuel oil banned in Arctic waters and which vessels are exempt?",
        ["mepc329", "mepc329_exemptions"],
    ),
    (
        "Which ships receive a waiver or a delay under the Arctic fuel oil prohibition?",
        ["mepc329_exemptions", "mepc329"],
    ),
    (
        "How is black carbon defined and how should the emissions be measured?",
        ["bc_definition"],
    ),
    (
        "What are the 2030 and 2050 greenhouse gas targets for international shipping?",
        ["ghg_strategy_2023", "ghg_initial_2018"],
    ),
    (
        "What share of global carbon dioxide did international shipping account for in 2018?",
        ["ghg4"],
    ),
    (
        "What does the fourth greenhouse gas study provide for emission factors and inventories?",
        ["ghg4"],
    ),
]


def base_config() -> RAGConfig:
    config = RAGConfig()
    config.corpus_dir = ROOT / "corpus" / "policy"
    return config


def evaluate(retriever: PolicyRetriever) -> list[dict]:
    rows: list[dict] = []
    for query, expected in CASES:
        result = retriever.retrieve(query, as_of_year=EVAL_CUTOFF, limit=TOP_K)
        doc_ids = [hit.doc_id for hit in result.hits]
        expected_set = set(expected)
        top1 = doc_ids[0] if doc_ids else None
        top1_correct = top1 in expected_set
        overlap = expected_set.intersection(doc_ids)
        recall = len(overlap) / len(expected_set)
        rows.append(
            {
                "query": query,
                "expected": "|".join(expected),
                "top1_doc": top1,
                "top1_score": round(float(result.hits[0].score), 4)
                if result.hits
                else None,
                "top1_correct": top1_correct,
                "top5_recall": round(recall, 4),
                "top5_docs": "|".join(doc_ids),
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    return {
        "n_queries": len(rows),
        "top1_accuracy": round(float(np.mean([r["top1_correct"] for r in rows])), 4),
        "top5_recall": round(float(np.mean([r["top5_recall"] for r in rows])), 4),
        "mean_top1_score": round(
            float(np.mean([r["top1_score"] for r in rows if r["top1_score"] is not None])),
            4,
        ),
    }


def make_figure(online_rows, offline_rows, online_summary, offline_summary) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Panel A: aggregate accuracy and recall.
    metrics = ["top1_accuracy", "top5_recall"]
    labels = ["Top-1 accuracy", "Top-5 recall"]
    x = np.arange(len(labels))
    width = 0.35
    online_vals = [online_summary[m] for m in metrics]
    offline_vals = [offline_summary[m] for m in metrics]
    axes[0].bar(x - width / 2, online_vals, width, label="Online semantic",
                color="#1f6f8b")
    axes[0].bar(x + width / 2, offline_vals, width, label="Offline hash",
                color="#c0504d")
    for i, v in enumerate(online_vals):
        axes[0].text(i - width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    for i, v in enumerate(offline_vals):
        axes[0].text(i + width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Aggregate retrieval quality")
    axes[0].legend(frameon=False)

    # Panel B: per-query top-1 correctness.
    q_index = np.arange(len(online_rows))
    online_correct = [1 if r["top1_correct"] else 0 for r in online_rows]
    offline_correct = [1 if r["top1_correct"] else 0 for r in offline_rows]
    axes[1].barh(q_index - 0.2, online_correct, 0.38, label="Online semantic",
                 color="#1f6f8b")
    axes[1].barh(q_index + 0.2, offline_correct, 0.38, label="Offline hash",
                 color="#c0504d")
    axes[1].set_yticks(q_index)
    axes[1].set_yticklabels([f"Q{i + 1}" for i in q_index])
    axes[1].set_xlim(0, 1.25)
    axes[1].set_xlabel("Top-1 correct (1 = yes)")
    axes[1].set_title("Per-query top-1 correctness")
    axes[1].invert_yaxis()

    fig.tight_layout()
    outputs = ROOT / "outputs"
    fig.savefig(outputs / "fig9_rag_eval.png", dpi=300, bbox_inches="tight")
    fig.savefig(outputs / "fig9_rag_eval.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    embedding_cfg = EmbeddingConfig()
    if not embedding_cfg.api_key:
        raise SystemExit("Set EMBED_API_KEY in .env before running the evaluation.")

    # Online retriever on the persistent store.
    online_config = base_config()
    online_config.qdrant_path = ROOT / "data" / "qdrant"
    online_embedder = build_embedder(embedding_cfg)
    online_store = VectorStore(online_config, online_embedder.dimension)
    online_retriever = PolicyRetriever(online_embedder, online_store, online_config)
    online_rows = evaluate(online_retriever)
    online_summary = summarize(online_rows)
    online_store.close()

    # Offline retriever on an isolated temporary store with the same corpus.
    offline_dim = online_embedder.dimension
    offline_path = ROOT / "data" / "qdrant_eval_offline"
    if offline_path.exists():
        shutil.rmtree(offline_path)
    offline_config = base_config()
    offline_config.qdrant_path = offline_path
    offline_embedder = OfflineHashEmbedder(offline_dim)
    offline_store = VectorStore(offline_config, offline_dim)
    written = ingest_directory(offline_config.corpus_dir, offline_embedder,
                               offline_store, offline_config)
    offline_retriever = PolicyRetriever(offline_embedder, offline_store,
                                        offline_config)
    offline_rows = evaluate(offline_retriever)
    offline_summary = summarize(offline_rows)
    offline_store.close()
    shutil.rmtree(offline_path, ignore_errors=True)

    print("Offline chunks ingested:", written)
    print("Online  summary:", online_summary)
    print("Offline summary:", offline_summary)

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)

    import csv

    csv_path = outputs / "rag_eval_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["embedder"] + list(online_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in online_rows:
            writer.writerow({"embedder": "online", **row})
        for row in offline_rows:
            writer.writerow({"embedder": "offline", **row})

    summary_path = outputs / "rag_eval_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "eval_cutoff": EVAL_CUTOFF,
                "top_k": TOP_K,
                "online": online_summary,
                "offline": offline_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    make_figure(online_rows, offline_rows, online_summary, offline_summary)
    print("Saved:", csv_path)
    print("Saved:", summary_path)
    print("Saved:", outputs / "fig9_rag_eval.png")


if __name__ == "__main__":
    main()
