"""Time-aware policy RAG package."""

from .config import (
    EVENT1_CUTOFF_YEAR,
    EVENT2_CUTOFF_YEAR,
    EmbeddingConfig,
    RAGConfig,
)
from .embedder import (
    ArkVisionEmbedder,
    Embedder,
    OfflineHashEmbedder,
    OnlineEmbedder,
    build_embedder,
)
from .ingest import (
    chunk_sections,
    ingest_directory,
    ingest_file,
    parse_markdown,
)
from .models import (
    DocType,
    DocumentMeta,
    Region,
    RetrievalResult,
    RetrievedChunk,
)
from .retriever import PolicyRetriever
from .store import VectorStore

__all__ = [
    "EVENT1_CUTOFF_YEAR",
    "EVENT2_CUTOFF_YEAR",
    "EmbeddingConfig",
    "RAGConfig",
    "Embedder",
    "OfflineHashEmbedder",
    "OnlineEmbedder",
    "ArkVisionEmbedder",
    "build_embedder",
    "chunk_sections",
    "ingest_directory",
    "ingest_file",
    "parse_markdown",
    "DocType",
    "DocumentMeta",
    "Region",
    "RetrievalResult",
    "RetrievedChunk",
    "PolicyRetriever",
    "VectorStore",
]
