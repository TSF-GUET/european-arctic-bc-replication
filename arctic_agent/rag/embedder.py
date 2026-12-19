"""Embedding clients.

Three concrete embedders share the same ``Embedder`` protocol (a ``dimension``
property plus an ``embed`` method), so the rest of the RAG pipeline is
independent of which provider is in use.

``OnlineEmbedder`` calls an OpenAI-compatible text embedding endpoint through
the OpenAI SDK, so it works with OpenAI or any compatible text provider.

``ArkVisionEmbedder`` calls the Ark multimodal endpoint
(``/embeddings/multimodal``) over httpx. The doubao-embedding-vision family
does not support the OpenAI ``embeddings.create`` route, and it returns one
embedding per request. The current policy RAG only sends text inputs, so one
text item is posted per chunk; image and video inputs are not used here.

``OfflineHashEmbedder`` is a deterministic, dependency-free stand-in used only
for unit tests and for running the pipeline without an API key. It has NO
semantic content; it must never be used for actual research retrieval.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import httpx
import numpy as np
from openai import OpenAI

from .config import EmbeddingConfig


class Embedder(Protocol):
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OnlineEmbedder:
    """Online text embedding over an OpenAI-compatible endpoint."""

    def __init__(self, config: EmbeddingConfig):
        if not config.api_key:
            raise ValueError(
                "An embedding API key is required for OnlineEmbedder. Set "
                "EMBED_API_KEY (or OPENAI_API_KEY), or use OfflineHashEmbedder "
                "for offline testing."
            )
        self._config = config
        self._client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    @property
    def dimension(self) -> int:
        return self._config.dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._config.batch_size):
            batch = texts[start : start + self._config.batch_size]
            response = self._client.embeddings.create(
                model=self._config.model, input=batch
            )
            # The API returns vectors in the same order as the input batch.
            vectors.extend(item.embedding for item in response.data)
        return vectors


class ArkVisionEmbedder:
    """Multimodal embedding via the Ark ``/embeddings/multimodal`` endpoint."""

    def __init__(self, config: EmbeddingConfig):
        if not config.api_key:
            raise ValueError(
                "An embedding API key is required for ArkVisionEmbedder. Set "
                "EMBED_API_KEY to your Ark API key, or use OfflineHashEmbedder "
                "for offline testing."
            )
        self._config = config
        self._client = httpx.Client(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=httpx.Timeout(60.0),
        )

    @property
    def dimension(self) -> int:
        return self._config.dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for text in texts:
            body: dict = {
                "model": self._config.model,
                "encoding_format": "float",
                "input": [{"type": "text", "text": text}],
            }
            if self._config.instructions:
                body["instructions"] = self._config.instructions
            response = self._client.post("/embeddings/multimodal", json=body)
            response.raise_for_status()
            # The multimodal endpoint returns a single object whose embedding
            # field holds the vector for the posted item.
            embedding = response.json()["data"]["embedding"]
            if len(embedding) != self.dimension:
                raise ValueError(
                    f"Returned embedding dimension {len(embedding)} does not "
                    f"match the configured dimension {self.dimension}. Set "
                    "EMBED_DIMENSION to the model's actual output dimension."
                )
            vectors.append(embedding)
        return vectors


class OfflineHashEmbedder:
    """Deterministic non-semantic embedder for offline tests only."""

    def __init__(self, dimension: int = 3072):
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "big")
            rng = np.random.default_rng(seed)
            vector = rng.normal(size=self.dimension)
            norm = np.linalg.norm(vector)
            vectors.append((vector / norm).tolist())
        return vectors


def build_embedder(config: EmbeddingConfig, *, offline: bool = False) -> Embedder:
    """Select the embedder: offline test, Ark vision, or OpenAI text."""
    if offline:
        return OfflineHashEmbedder(dimension=config.dimension)
    if config.is_vision or config.force_vision:
        return ArkVisionEmbedder(config)
    return OnlineEmbedder(config)
