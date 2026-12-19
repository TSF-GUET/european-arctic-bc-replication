"""Time-aware policy retrieval.

The retriever enforces the information boundary of each event. It never returns
a document whose entry-into-force year exceeds the requested cutoff, which is
what prevents the RAG from leaking future policy into a past event.
"""

from __future__ import annotations

from datetime import date

from .config import EVENT1_CUTOFF_YEAR, EVENT2_CUTOFF_YEAR, RAGConfig
from .embedder import Embedder
from .models import (
    DocType,
    Region,
    RetrievalResult,
    RetrievedChunk,
)
from .store import VectorStore


class PolicyRetriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        config: RAGConfig,
    ):
        self._embedder = embedder
        self._store = store
        self._config = config

    @staticmethod
    def _to_chunk(point) -> RetrievedChunk:
        payload = point.payload
        effective_date = payload.get("effective_date")
        return RetrievedChunk(
            point_id=point.id,
            doc_id=payload["doc_id"],
            text=payload["text"],
            score=point.score,
            doc_title=payload["doc_title"],
            source=payload["source"],
            section_path=payload["section_path"],
            doc_type=DocType(payload["doc_type"]),
            region=Region(payload["region"]),
            effective_year=payload["effective_year"],
            effective_date=date.fromisoformat(effective_date)
            if effective_date
            else None,
        )

    def retrieve(
        self,
        query: str,
        as_of_year: int,
        regions: list[Region] | None = None,
        doc_types: list[DocType] | None = None,
        limit: int = 5,
    ) -> RetrievalResult:
        query_vector = self._embedder.embed([query])[0]
        points = self._store.query(
            query_vector,
            as_of_year=as_of_year,
            regions=regions,
            doc_types=doc_types,
            limit=limit,
        )
        return RetrievalResult(
            query=query,
            as_of_year=as_of_year,
            regions=regions,
            doc_types=doc_types,
            limit=limit,
            hits=[self._to_chunk(point) for point in points],
        )

    def retrieve_event1(self, query: str, limit: int = 5) -> RetrievalResult:
        """Calibration event: only policy in force by end-2019."""
        return self.retrieve(query, EVENT1_CUTOFF_YEAR, limit=limit)

    def retrieve_event2(self, query: str, limit: int = 5) -> RetrievalResult:
        """Validation event: only policy in force by end-2023."""
        return self.retrieve(query, EVENT2_CUTOFF_YEAR, limit=limit)
