"""Configuration for the time-aware policy RAG.

All deployment-specific values are read from environment variables so that no
secrets are hard-coded. The defaults target OpenAI's online embedding endpoint;
any OpenAI-compatible provider (for example a domestic Chinese service) can be
used by overriding the base URL, API key and model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Project root (arctic_agent/), two levels above this file.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Information-cutoff years for the two events. These are the hard boundaries
# enforced by retrieval to prevent look-ahead leakage.
EVENT1_CUTOFF_YEAR = 2019  # IMO 2020 calibration: only policy known by end-2019
EVENT2_CUTOFF_YEAR = 2023  # 2024 HFO validation: only policy known by end-2023

# Default retrieval instruction for the multimodal embedding model when the
# corpus is plain text. The Ark documentation asks users not to rely on the
# system default, so an explicit text-retrieval instruction is supplied here;
# it can be overridden through EMBED_INSTRUCTION.
DEFAULT_TEXT_INSTRUCTION = (
    "Target_modality: text.\n"
    "Instruction: Represent the regulatory policy text for semantic retrieval "
    "and question answering.\n"
    "Query:"
)


@dataclass
class EmbeddingConfig:
    """Online embedding provider configuration."""

    base_url: str = field(
        default_factory=lambda: os.getenv(
            "EMBED_BASE_URL", "https://api.openai.com/v1"
        )
    )
    api_key: str = field(
        default_factory=lambda: os.getenv("EMBED_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    )
    model: str = field(
        default_factory=lambda: os.getenv("EMBED_MODEL", "text-embedding-3-large")
    )
    # text-embedding-3-large is 3072-dimensional by default. Override when using
    # a different model or an explicit reduced dimension.
    dimension: int = field(
        default_factory=lambda: int(os.getenv("EMBED_DIMENSION", "3072"))
    )
    batch_size: int = field(
        default_factory=lambda: int(os.getenv("EMBED_BATCH_SIZE", "64"))
    )
    # Retrieval instruction used by the multimodal (vision) embedding model.
    instructions: str = field(
        default_factory=lambda: os.getenv(
            "EMBED_INSTRUCTION", DEFAULT_TEXT_INSTRUCTION
        )
    )
    # Explicit override for endpoint ids whose name does not reveal the model
    # family. An Ark endpoint id such as ``ep-m-...`` may back a multimodal
    # embedding model even though the string contains no "vision" token.
    force_vision: bool = field(
        default_factory=lambda: os.getenv(
            "EMBED_FORCE_VISION", "0"
        ).strip().lower()
        in {"1", "true", "yes", "on"}
    )

    @property
    def is_vision(self) -> bool:
        """Vision models are called through the multimodal REST endpoint."""
        return "vision" in self.model.lower()


@dataclass
class RAGConfig:
    """Overall RAG configuration."""

    collection_name: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION", "policy_rag")
    )
    qdrant_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("QDRANT_PATH", str(PROJECT_ROOT / "data" / "qdrant"))
        )
    )
    corpus_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("CORPUS_DIR", str(PROJECT_ROOT / "corpus"))
        )
    )
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120"))
    )
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)

    def ensure_dirs(self) -> None:
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
