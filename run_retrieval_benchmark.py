"""Run the expanded retrieval benchmark against the online semantic index.

The persistent Qdrant store is opened read-only and is never modified. The
script writes a per-case table, a JSON report with binomial intervals and
cross-convention agreement, and a code-driven figure.

Usage:
    python run_retrieval_benchmark.py
"""

from __future__ import annotations

import csv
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

from arctic_agent.rag import (  # noqa: E402
    EmbeddingConfig,
    PolicyRetriever,
    RAGConfig,
    VectorStore,
    build_embedder,
)
from arctic_agent.retrieval_benchmark import run_benchmark  # noqa: E402


def make_figure(report) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    summary = report.summary
    wilson = summary.strict_wilson95
    strict_err = [
        [summary.strict_top1_accuracy - wilson.lower],
        [wilson.upper - summary.strict_top1_accuracy],
    ]

    # Panel A: aggregate metrics with the strict Wilson interval.
    labels = ["Strict top-1", "Lenient top-5"]
    values = [summary.strict_top1_accuracy, summary.lenient_top5_accuracy]
    colors = ["#1f6f8b", "#3f8f6b"]
    bars = axes[0].bar(labels, values, color=colors, width=0.55)
    axes[0].errorbar(0, values[0], yerr=strict_err, fmt="none",
                     color="black", capsize=5, lw=1.2)
    for i, v in enumerate(values):
        axes[0].text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Aggregate accuracy (bars show Wilson 95% CI)")

    # Panel B: per-case correctness under both conventions.
    index = np.arange(len(report.cases))
    strict = [1 if c.strict_top1_correct else 0 for c in report.cases]
    lenient = [1 if c.lenient_top5_correct else 0 for c in report.cases]
    axes[1].barh(index - 0.2, strict, 0.38, label="Strict top-1",
                 color="#1f6f8b")
    axes[1].barh(index + 0.2, lenient, 0.38, label="Lenient top-5",
                 color="#3f8f6b")
    axes[1].set_yticks(index)
    axes[1].set_yticklabels([f"C{i + 1}" for i in index], fontsize=7)
    axes[1].set_xlim(0, 1.25)
    axes[1].set_xlabel("Correct (1 = yes)")
    axes[1].set_title("Per-case correctness")
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")

    # Panel C: boundary withholding and convention agreement.
    metrics = ["Boundary\nwithhold", "Convention\nagreement"]
    rates = [summary.boundary_withhold_rate, summary.convention_agreement]
    axes[2].bar(metrics, rates, color=["#c0504d", "#7a5195"], width=0.55)
    for i, v in enumerate(rates):
        axes[2].text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)
    axes[2].set_ylim(0, 1.12)
    axes[2].set_ylabel("Rate")
    axes[2].set_title("Information boundary and labeling consistency")

    fig.tight_layout()
    outputs = ROOT / "outputs"
    fig.savefig(outputs / "fig15_retrieval_benchmark.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(outputs / "fig15_retrieval_benchmark.pdf",
                bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    embedding_cfg = EmbeddingConfig()
    if not embedding_cfg.api_key:
        raise SystemExit("Set EMBED_API_KEY in .env before running.")

    config = RAGConfig()
    config.corpus_dir = ROOT / "corpus" / "policy"
    config.qdrant_path = ROOT / "data" / "qdrant"

    embedder = build_embedder(embedding_cfg)
    store = VectorStore(config, embedder.dimension)
    retriever = PolicyRetriever(embedder, store, config)
    report = run_benchmark(retriever)
    store.close()

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)

    csv_path = outputs / "retrieval_benchmark_cases.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_type", "query", "cutoff", "expected",
                         "retrieved", "strict_correct", "lenient_correct",
                         "recall"])
        for c in report.cases:
            writer.writerow([
                "labeled", c.query, c.cutoff_year, "|".join(c.expected),
                "|".join(c.retrieved_docs), int(c.strict_top1_correct),
                int(c.lenient_top5_correct), c.top5_recall,
            ])
        for b in report.boundary:
            writer.writerow([
                "boundary", b.query, b.cutoff_year,
                f"forbid:{b.forbidden_doc}", "", "", int(b.withheld), "",
            ])

    json_path = outputs / "retrieval_benchmark.json"
    payload = json.loads(report.model_dump_json())
    payload["generated_at"] = datetime.now().isoformat(timespec="seconds")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    make_figure(report)
    print(json.dumps(report.summary.model_dump(), indent=2))
    print("Saved:", csv_path)
    print("Saved:", json_path)
    print("Saved:", outputs / "fig15_retrieval_benchmark.png")


if __name__ == "__main__":
    main()
