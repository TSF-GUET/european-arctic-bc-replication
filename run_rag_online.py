"""Online policy RAG: semantic ingest and time-boundary verification.

This is the research entry point for the real, online-backed policy RAG. It uses
the Volcano Engine Ark (Doubao) embedding endpoint, ingests the curated corpus
under ``corpus/policy`` into the persistent embedded Qdrant store under
``data/qdrant``, and then verifies that each event's information cutoff hides
every document that was not publicly knowable at that time.

Usage from the project directory:
    python run_rag_online.py            # ingest (if needed) then retrieve
    python run_rag_online.py --rebuild  # drop and rebuild the collection
    python run_rag_online.py --no-ingest

The embedding key is read from the local .env file, and no secret is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent


def load_dotenv(path: pathlib.Path) -> None:
    """Load KEY=VALUE pairs from a local .env without new dependencies."""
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

from arctic_agent.rag import (  # noqa: E402
    EmbeddingConfig,
    PolicyRetriever,
    RAGConfig,
    VectorStore,
    build_embedder,
    ingest_directory,
)
from arctic_agent.rag.config import (  # noqa: E402
    EVENT1_CUTOFF_YEAR,
    EVENT2_CUTOFF_YEAR,
)

# Documents expected to be visible under each cutoff, based on known_year.
EXPECTED_EVENT1 = {
    "mepc176",
    "mepc259",
    "bc_definition",
    "mepc280",
    "ghg_initial_2018",
}
EXPECTED_EVENT2 = EXPECTED_EVENT1 | {
    "ghg4",
    "mepc329",
    "mepc329_exemptions",
    "ghg_strategy_2023",
}
FUTURE_ONLY = {"mepc393_394"}

QUERIES = [
    "What is the global sulfur limit and which compliance options are available after 2020?",
    "Can a vessel keep burning heavy fuel oil with an exhaust gas cleaning system under the sulfur cap?",
    "Is heavy fuel oil banned in Arctic waters and which vessels are exempt?",
    "How is black carbon defined and which measurement methods are recognized?",
    "What are the 2030 and 2050 greenhouse gas targets for international shipping?",
]


def build_config() -> RAGConfig:
    config = RAGConfig()
    # Point the research RAG at the curated corpus and the persistent store.
    config.corpus_dir = ROOT / "corpus" / "policy"
    config.qdrant_path = ROOT / "data" / "qdrant"
    return config


def reset_collection(config: RAGConfig, dimension: int) -> None:
    client_store = VectorStore(config, dimension)
    client_store.client.delete_collection(config.collection_name)
    client_store.close()
    # Recreate the empty collection immediately.
    fresh = VectorStore(config, dimension)
    fresh.close()


def visible_documents(retriever: PolicyRetriever, cutoff: int) -> set[str]:
    result = retriever.retrieve(
        "policy obligations exemptions targets methods",
        as_of_year=cutoff,
        limit=100,
    )
    return {hit.doc_id for hit in result.hits}


def main() -> None:
    parser = argparse.ArgumentParser(description="Online policy RAG entry point.")
    parser.add_argument("--rebuild", action="store_true", help="Drop and rebuild.")
    parser.add_argument("--no-ingest", action="store_true", help="Retrieve only.")
    args = parser.parse_args()

    embedding_cfg = EmbeddingConfig()
    if not embedding_cfg.api_key:
        raise SystemExit(
            "An embedding key is required. Set EMBED_API_KEY in .env first."
        )

    config = build_config()
    embedder = build_embedder(embedding_cfg)
    print("Embedder       :", type(embedder).__name__, "| model", embedding_cfg.model)
    print("Dimension      :", embedder.dimension)
    print("Corpus         :", config.corpus_dir)
    print("Qdrant path    :", config.qdrant_path)

    if args.rebuild:
        print("Resetting collection ...")
        reset_collection(config, embedder.dimension)

    store = VectorStore(config, embedder.dimension)
    if not args.no_ingest:
        print("Ingesting corpus ...")
        written = ingest_directory(config.corpus_dir, embedder, store, config)
        print("Chunks written :", written)
    print("Points in store:", store.count())

    retriever = PolicyRetriever(embedder, store, config)

    # Hard time-boundary verification.
    visible_e1 = visible_documents(retriever, EVENT1_CUTOFF_YEAR)
    visible_e2 = visible_documents(retriever, EVENT2_CUTOFF_YEAR)
    print("\n=== Information boundary ===")
    print("Event 1 (as of", EVENT1_CUTOFF_YEAR, ") visible:", sorted(visible_e1))
    print("Event 2 (as of", EVENT2_CUTOFF_YEAR, ") visible:", sorted(visible_e2))

    boundary_ok = (
        visible_e1 == EXPECTED_EVENT1
        and visible_e2 == EXPECTED_EVENT2
        and FUTURE_ONLY.isdisjoint(visible_e1)
        and FUTURE_ONLY.isdisjoint(visible_e2)
    )
    print("Boundary check :", "PASS" if boundary_ok else "FAIL")

    # Per-query semantic retrieval under both cutoffs.
    recorded: list[dict] = []
    for query in QUERIES:
        entry: dict = {"query": query, "events": {}}
        for label, cutoff in (
            ("event1", EVENT1_CUTOFF_YEAR),
            ("event2", EVENT2_CUTOFF_YEAR),
        ):
            result = retriever.retrieve(query, as_of_year=cutoff, limit=5)
            hits = [
                {
                    "doc_id": hit.doc_id,
                    "section_path": hit.section_path,
                    "score": round(float(hit.score), 4),
                }
                for hit in result.hits
            ]
            entry["events"][label] = hits
        recorded.append(entry)

    print("\n=== Top semantic hits ===")
    for entry in recorded:
        print("Q:", entry["query"])
        for label in ("event1", "event2"):
            top = entry["events"][label][:2]
            for hit in top:
                print(
                    f"  [{label}] {hit['doc_id']} | {hit['section_path']} | "
                    f"{hit['score']}"
                )
        print()

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "embedder": type(embedder).__name__,
        "model": embedding_cfg.model,
        "dimension": embedder.dimension,
        "points": store.count(),
        "boundary_ok": boundary_ok,
        "visible_event1": sorted(visible_e1),
        "visible_event2": sorted(visible_e2),
        "queries": recorded,
    }
    out_path = outputs / "rag_online_retrieval.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved          :", out_path)
    store.close()

    if not boundary_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
