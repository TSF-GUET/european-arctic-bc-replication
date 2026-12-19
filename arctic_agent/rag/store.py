"""Qdrant vector-store wrapper with time-aware payload filtering."""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    Range,
    VectorParams,
)

from ..rag.models import ChunkRecord, DocType, Region
from .config import RAGConfig


class VectorStore:
    """Embedded, persistent Qdrant store (no Docker required)."""

    def __init__(self, config: RAGConfig, dimension: int):
        config.ensure_dirs()
        self.config = config
        self.dimension = dimension
        self.client = QdrantClient(path=str(config.qdrant_path))
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.config.collection_name):
            self.client.create_collection(
                self.config.collection_name,
                vectors_config=VectorParams(
                    size=self.dimension, distance=Distance.COSINE
                ),
            )

    def add(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        points = [
            PointStruct(id=chunk.point_id, vector=vector, payload=chunk.to_payload())
            for chunk, vector in zip(chunks, vectors)
        ]
        for start in range(0, len(points), 128):
            self.client.upsert(
                self.config.collection_name, points[start : start + 128]
            )

    def query(
        self,
        vector: list[float],
        as_of_year: int,
        regions: list[Region] | None,
        doc_types: list[DocType] | None,
        limit: int,
    ):
        must: list[FieldCondition] = [
            # Hard information cutoff: only documents publicly knowable by the
            # given year are visible, whether or not they are yet in force.
            FieldCondition(key="known_year", range=Range(lte=as_of_year))
        ]
        if regions:
            must.append(
                FieldCondition(
                    key="region",
                    match=MatchAny(any=[region.value for region in regions]),
                )
            )
        if doc_types:
            must.append(
                FieldCondition(
                    key="doc_type",
                    match=MatchAny(any=[doc_type.value for doc_type in doc_types]),
                )
            )
        result = self.client.query_points(
            self.config.collection_name,
            query=vector,
            query_filter=Filter(must=must),
            limit=limit,
            with_payload=True,
        )
        return result.points

    def count(self) -> int:
        return self.client.count(self.config.collection_name).count

    def close(self) -> None:
        self.client.close()
