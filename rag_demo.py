"""End-to-end demonstration of the time-aware policy RAG.

By default this uses the deterministic offline embedder so the pipeline runs
without an API key; the point of the demo is to show that the information
cutoff filters the visible documents. When EMBED_API_KEY is set, the same
script automatically uses the online embedding endpoint, and retrieval then
carries genuine semantic ranking.

Run:
    python rag_demo.py
"""

from __future__ import annotations

import shutil

from arctic_agent.rag import (
    RAGConfig,
    PolicyRetriever,
    VectorStore,
    build_embedder,
    ingest_directory,
)
from arctic_agent.rag.config import PROJECT_ROOT


def main() -> None:
    config = RAGConfig()
    # Keep the demo isolated from the real, online-backed store.
    config.corpus_dir = PROJECT_ROOT / "corpus" / "sample"
    config.qdrant_path = PROJECT_ROOT / "data" / "qdrant_demo"
    if config.qdrant_path.exists():
        shutil.rmtree(config.qdrant_path)

    use_online = bool(config.embedding.api_key)
    embedder = build_embedder(config.embedding, offline=not use_online)
    print(f"Embedder: {'online (' + config.embedding.model + ')' if use_online else 'offline test embedder'}")

    store = VectorStore(config, embedder.dimension)
    written = ingest_directory(config.corpus_dir, embedder, store, config)
    print(f"Ingested {written} chunks from {config.corpus_dir.name}; "
          f"collection now holds {store.count()} points.\n")

    retriever = PolicyRetriever(embedder, store, config)

    queries = [
        "What is the global sulfur limit and how can a vessel comply?",
        "Is heavy fuel oil banned in Arctic waters and are there exemptions?",
    ]

    for label, cutoff, method in (
        ("EVENT 1 (as of 2019)", 2019, "retrieve_event1"),
        ("EVENT 2 (as of 2023)", 2023, "retrieve_event2"),
    ):
        print("=" * 72)
        print(label)
        print("=" * 72)
        for query in queries:
            if method == "retrieve_event1":
                result = retriever.retrieve_event1(query, limit=20)
            else:
                result = retriever.retrieve_event2(query, limit=20)
            visible = sorted({hit.doc_id for hit in result.hits})
            print(f"Query: {query}")
            print(f"  visible documents: {visible}")
            for hit in result.hits[:2]:
                print(f"  - {hit.doc_id} | {hit.section_path} | score {hit.score:.3f}")
            print()

    print("Key check: the 2021-adopted Arctic HFO ban (mepc329) and the 2020")
    print("GHG study (ghg4) are invisible under the 2019 cutoff but visible under")
    print("the 2023 cutoff, while the 2016-adopted sulfur cap is visible in both.")
    store.close()


if __name__ == "__main__":
    main()
