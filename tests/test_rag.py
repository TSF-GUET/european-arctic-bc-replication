"""Unit tests for the time-aware policy RAG (standard-library unittest)."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.rag import (  # noqa: E402
    RAGConfig,
    ArkVisionEmbedder,
    DocType,
    EmbeddingConfig,
    OfflineHashEmbedder,
    OnlineEmbedder,
    PolicyRetriever,
    Region,
    VectorStore,
    build_embedder,
    ingest_directory,
    parse_markdown,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "corpus" / "sample"
TEST_DIM = 32


class RAGTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.config = RAGConfig()
        self.config.qdrant_path = pathlib.Path(self.tmp) / "qdrant"
        self.config.corpus_dir = SAMPLE_DIR
        self.config.embedding.dimension = TEST_DIM
        self.embedder = OfflineHashEmbedder(TEST_DIM)
        self.store = VectorStore(self.config, TEST_DIM)
        self.retriever = PolicyRetriever(
            self.embedder, self.store, self.config
        )

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ingest_all(self) -> int:
        return ingest_directory(
            SAMPLE_DIR, self.embedder, self.store, self.config
        )


class MetadataTests(RAGTestBase):
    def test_known_year_derived_from_adoption(self):
        meta, _ = parse_markdown(SAMPLE_DIR / "mepc280_imo2020_sulfur.md")
        self.assertEqual(meta.known_year, 2016)
        self.assertEqual(meta.effective_year, 2020)

    def test_explicit_known_year(self):
        meta, _ = parse_markdown(SAMPLE_DIR / "ghg4_study.md")
        self.assertEqual(meta.known_year, 2020)


class ChunkingTests(RAGTestBase):
    def test_section_path_and_prefix(self):
        meta, sections = parse_markdown(SAMPLE_DIR / "mepc329_hfo_ban.md")
        self.assertTrue(sections)
        section_paths = [path for path, _ in sections]
        self.assertTrue(any("Core prohibition" in path for path in section_paths))
        chunks = self.ingest_all()
        self.assertGreater(chunks, 0)


class CutoffFilterTests(RAGTestBase):
    def test_event1_excludes_future_documents(self):
        self.ingest_all()
        result = self.retriever.retrieve(
            "HFO ban exemptions", as_of_year=2019, limit=30
        )
        visible = {hit.doc_id for hit in result.hits}
        self.assertEqual(visible, {"mepc280"})
        self.assertNotIn("mepc329", visible)
        self.assertNotIn("ghg4", visible)

    def test_event2_sees_all_documents(self):
        self.ingest_all()
        result = self.retriever.retrieve(
            "sulfur and HFO policy", as_of_year=2023, limit=30
        )
        self.assertEqual(
            {hit.doc_id for hit in result.hits},
            {"mepc280", "mepc329", "ghg4"},
        )

    def test_region_filter(self):
        self.ingest_all()
        result = self.retriever.retrieve(
            "Arctic policy",
            as_of_year=2023,
            regions=[Region.ARCTIC],
            limit=30,
        )
        self.assertEqual({hit.doc_id for hit in result.hits}, {"mepc329"})

    def test_doc_type_filter(self):
        self.ingest_all()
        result = self.retriever.retrieve(
            "study figures",
            as_of_year=2023,
            doc_types=[DocType.STUDY],
            limit=30,
        )
        self.assertEqual({hit.doc_id for hit in result.hits}, {"ghg4"})


class StableIdTests(RAGTestBase):
    def test_reingest_overwrites_instead_of_duplicating(self):
        first = self.ingest_all()
        self.assertEqual(self.store.count(), first)
        self.ingest_all()
        self.assertEqual(self.store.count(), first)


class ArkVisionEmbedderTests(unittest.TestCase):
    def _make_embedder(self, dimension=8, returned_dim=None):
        config = EmbeddingConfig(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key="test-key",
            model="doubao-embedding-vision-251215",
            dimension=dimension,
        )
        embedder = ArkVisionEmbedder(config)
        seen = []
        out_dim = returned_dim if returned_dim is not None else dimension

        def handler(request):
            body = json.loads(request.content.decode("utf-8"))
            seen.append({"path": request.url.path, "body": body})
            return httpx.Response(
                200, json={"data": {"embedding": [0.1] * out_dim}}
            )

        embedder._client = httpx.Client(
            base_url=config.base_url, transport=httpx.MockTransport(handler)
        )
        return embedder, seen

    def test_posts_to_multimodal_endpoint_and_parses(self):
        embedder, seen = self._make_embedder()
        vectors = embedder.embed(["hello policy"])
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), 8)
        self.assertEqual(
            seen[0]["path"], "/api/v3/embeddings/multimodal"
        )
        self.assertEqual(
            seen[0]["body"]["model"], "doubao-embedding-vision-251215"
        )
        self.assertEqual(
            seen[0]["body"]["input"],
            [{"type": "text", "text": "hello policy"}],
        )
        self.assertIn("instructions", seen[0]["body"])

    def test_multiple_texts_issue_multiple_requests(self):
        embedder, seen = self._make_embedder()
        vectors = embedder.embed(["first", "second"])
        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(seen), 2)

    def test_dimension_mismatch_raises(self):
        embedder, _ = self._make_embedder(dimension=8, returned_dim=5)
        with self.assertRaises(ValueError):
            embedder.embed(["mismatch"])

    def test_empty_input_returns_empty(self):
        embedder, seen = self._make_embedder()
        self.assertEqual(embedder.embed([]), [])
        self.assertEqual(seen, [])


class EmbedderSelectionTests(unittest.TestCase):
    def test_vision_model_selects_ark_embedder(self):
        config = EmbeddingConfig(
            api_key="k",
            model="doubao-embedding-vision-251215",
            dimension=2048,
        )
        self.assertTrue(config.is_vision)
        self.assertIsInstance(build_embedder(config), ArkVisionEmbedder)

    def test_text_model_selects_online_embedder(self):
        config = EmbeddingConfig(
            api_key="k", model="text-embedding-3-large", dimension=3072
        )
        self.assertFalse(config.is_vision)
        self.assertIsInstance(build_embedder(config), OnlineEmbedder)

    def test_offline_returns_hash_embedder(self):
        config = EmbeddingConfig(model="x", dimension=16)
        self.assertIsInstance(
            build_embedder(config, offline=True), OfflineHashEmbedder
        )

    def test_force_vision_selects_ark_for_endpoint_id(self):
        # An endpoint id contains no "vision" token, yet force_vision must
        # route it through the multimodal Ark embedder.
        config = EmbeddingConfig(
            api_key="k",
            model="ep-m-20261118120826-ccgk7",
            dimension=2048,
            force_vision=True,
        )
        self.assertFalse(config.is_vision)
        self.assertTrue(config.force_vision)
        self.assertIsInstance(build_embedder(config), ArkVisionEmbedder)

    def test_endpoint_id_without_force_selects_online_embedder(self):
        config = EmbeddingConfig(
            api_key="k",
            model="ep-m-20261118120826-ccgk7",
            dimension=2048,
            force_vision=False,
        )
        self.assertFalse(config.is_vision)
        self.assertIsInstance(build_embedder(config), OnlineEmbedder)

    def test_force_vision_parsed_from_environment(self):
        os.environ["EMBED_FORCE_VISION"] = "true"
        try:
            config = EmbeddingConfig()
            self.assertTrue(config.force_vision)
        finally:
            del os.environ["EMBED_FORCE_VISION"]
        os.environ["EMBED_FORCE_VISION"] = "0"
        try:
            config = EmbeddingConfig()
            self.assertFalse(config.force_vision)
        finally:
            del os.environ["EMBED_FORCE_VISION"]


if __name__ == "__main__":
    unittest.main()
