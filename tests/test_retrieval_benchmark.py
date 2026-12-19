"""Unit tests for the expanded, objectively labeled retrieval benchmark."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.rag.models import (  # noqa: E402
    Region,
    RetrievedChunk,
    RetrievalResult,
)
from arctic_agent.retrieval_benchmark import (  # noqa: E402
    BENCHMARK_CASES,
    BOUNDARY_CASES,
    DOC_KNOWN_YEAR,
    _clopper_pearson_interval,
    _wilson_interval,
    run_benchmark,
)


def make_chunk(doc_id: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        point_id=rank + 1,
        doc_id=doc_id,
        text="body",
        score=0.9 - rank * 0.02,
        doc_title="title",
        source="source",
        section_path="section",
        doc_type="guideline",
        region=Region.GLOBAL,
        effective_year=2020,
        effective_date=None,
    )


class PerfectRetriever:
    """Returns the first labeled document and never leaks a boundary doc."""

    def retrieve(self, query, as_of_year, regions=None, doc_types=None,
                 limit=5):
        doc_ids: list[str] = []
        for case in BENCHMARK_CASES:
            if case.query == query:
                doc_ids = list(case.expected)
                break
        if not doc_ids:
            doc_ids = ["bc_definition"]
        hits = [make_chunk(doc_id, i) for i, doc_id in enumerate(doc_ids)]
        return RetrievalResult(
            query=query,
            as_of_year=as_of_year,
            regions=regions,
            doc_types=doc_types,
            limit=limit,
            hits=hits,
        )


class LeakingRetriever(PerfectRetriever):
    """Returns the forbidden document for every boundary question."""

    def retrieve(self, query, as_of_year, regions=None, doc_types=None,
                 limit=5):
        for case in BOUNDARY_CASES:
            if case.query == query:
                hits = [make_chunk(case.forbidden_doc, 0)]
                return RetrievalResult(
                    query=query, as_of_year=as_of_year, regions=regions,
                    doc_types=doc_types, limit=limit, hits=hits,
                )
        return super().retrieve(
            query, as_of_year, regions=regions, doc_types=doc_types,
            limit=limit,
        )


class LabelingTests(unittest.TestCase):
    def test_case_count(self):
        self.assertEqual(len(BENCHMARK_CASES), 27)
        self.assertEqual(len(BOUNDARY_CASES), 3)

    def test_labels_visible_under_cutoff(self):
        for case in BENCHMARK_CASES:
            for doc_id in case.expected:
                self.assertLessEqual(
                    DOC_KNOWN_YEAR[doc_id], case.cutoff_year
                )

    def test_boundary_doc_is_future(self):
        for case in BOUNDARY_CASES:
            self.assertGreater(
                DOC_KNOWN_YEAR[case.forbidden_doc], case.cutoff_year
            )


class PerfectBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.report = run_benchmark(PerfectRetriever())

    def test_perfect_scores(self):
        summary = self.report.summary
        self.assertEqual(summary.strict_top1_accuracy, 1.0)
        self.assertEqual(summary.lenient_top5_accuracy, 1.0)
        self.assertEqual(summary.mean_top5_recall, 1.0)
        self.assertEqual(summary.boundary_withhold_rate, 1.0)
        self.assertEqual(summary.convention_agreement, 1.0)

    def test_intervals_cover_one(self):
        wilson = self.report.summary.strict_wilson95
        self.assertEqual(wilson.upper, 1.0)
        self.assertGreater(wilson.lower, 0.8)


class LeakingBenchmarkTests(unittest.TestCase):
    def test_boundary_leak_detected(self):
        report = run_benchmark(LeakingRetriever())
        self.assertEqual(report.summary.boundary_withhold_rate, 0.0)


class IntervalTests(unittest.TestCase):
    def test_wilson_perfect(self):
        interval = _wilson_interval(27, 27)
        self.assertEqual(interval.upper, 1.0)
        self.assertGreater(interval.lower, 0.85)

    def test_clopper_pearson_zero(self):
        interval = _clopper_pearson_interval(0, 27)
        self.assertEqual(interval.lower, 0.0)
        self.assertLess(interval.upper, 0.15)

    def test_intervals_ordered(self):
        interval = _wilson_interval(20, 27)
        self.assertLess(interval.lower, 20 / 27)
        self.assertGreater(interval.upper, 20 / 27)


if __name__ == "__main__":
    unittest.main()
