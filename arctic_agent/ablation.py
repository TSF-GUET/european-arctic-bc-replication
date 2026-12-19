"""LLM ablation baselines: lexical retrieval and rule-based decisions.

The module isolates the two tasks that the language model performs, and it
replaces each with a deterministic baseline that contains no learned language
component. The lexical retriever ranks chunks with BM25 over tokenized text,
while the rule-based decider selects the compliant option with the highest
time-charter equivalent. Both baselines keep the same hard information
boundary as the online path, so the comparison isolates semantic ranking and
language-based choice rather than the cutoff mechanism.

These baselines are deliberately strong. BM25 is a standard information
retrieval method, and the TCE rule is the exact objective the deterministic
solver already maximizes. The ablation therefore quantifies where the language
model adds measurable value and where a deterministic rule is sufficient.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from pydantic import BaseModel, Field

from .multiagent import (
    DEFAULT_SCRUBBER_DAY_COST,
    FuelPriceSet,
    OptionEvaluation,
    evaluate_options,
)
from .emissions import BlackCarbonFactors
from .schemas import VesselParams, VoyageParams

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase a text and extract alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


class LexicalHit(BaseModel):
    """One BM25 result with its source metadata."""

    doc_id: str
    section_path: str
    text: str
    score: float
    known_year: int


class LexicalRetriever:
    """BM25 retriever over an in-memory set of chunk records."""

    def __init__(
        self,
        records: list[dict],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.docs: list[dict] = []
        for record in records:
            tokens = tokenize(record["text"])
            self.docs.append(
                {
                    "doc_id": record["doc_id"],
                    "section_path": record.get("section_path", ""),
                    "text": record["text"],
                    "known_year": int(record["known_year"]),
                    "tokens": tokens,
                    "tf": Counter(tokens),
                    "dl": len(tokens),
                }
            )
        self.n_docs = len(self.docs)
        self.avgdl = (
            sum(doc["dl"] for doc in self.docs) / self.n_docs
            if self.n_docs
            else 0.0
        )
        document_frequency: Counter = Counter()
        for doc in self.docs:
            for term in doc["tf"]:
                document_frequency[term] += 1
        self.idf = {
            term: math.log(
                1.0 + (self.n_docs - n + 0.5) / (n + 0.5)
            )
            for term, n in document_frequency.items()
        }

    def _term_score(self, term: str, tf: int, dl: int) -> float:
        if term not in self.idf:
            return 0.0
        denominator = tf + self.k1 * (
            1.0 - self.b + self.b * dl / max(1.0, self.avgdl)
        )
        return self.idf[term] * (tf * (self.k1 + 1.0) / denominator)

    def _score(self, query_tokens: list[str], doc: dict) -> float:
        return sum(
            self._term_score(term, doc["tf"][term], doc["dl"])
            for term in set(query_tokens)
            if term in doc["tf"]
        )

    def retrieve(
        self,
        query: str,
        as_of_year: int,
        limit: int = 5,
    ) -> list[LexicalHit]:
        """Rank visible chunks with BM25 under the given cutoff."""
        query_tokens = tokenize(query)
        visible = [
            doc for doc in self.docs if doc["known_year"] <= as_of_year
        ]
        scored = [
            (doc, self._score(query_tokens, doc)) for doc in visible
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]["doc_id"]))
        return [
            LexicalHit(
                doc_id=doc["doc_id"],
                section_path=doc["section_path"],
                text=doc["text"],
                score=score,
                known_year=doc["known_year"],
            )
            for doc, score in scored[:limit]
        ]


def load_records_from_store(store) -> list[dict]:
    """Scroll every point from a Qdrant store without using vectors."""
    records: list[dict] = []
    offset = None
    while True:
        points, next_offset = store.client.scroll(
            store.config.collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload
            records.append(
                {
                    "doc_id": payload["doc_id"],
                    "section_path": payload.get("section_path", ""),
                    "text": payload["text"],
                    "known_year": payload["known_year"],
                }
            )
        if next_offset is None:
            break
        offset = next_offset
    return records


class RetrievalAblationRow(BaseModel):
    """Per-question comparison between semantic and lexical retrieval."""

    query: str
    expected: list[str]
    semantic_top1: str | None
    semantic_top1_correct: bool
    lexical_top1: str | None
    lexical_top1_correct: bool
    lexical_top5_recall: float


class RetrievalAblationSummary(BaseModel):
    """Aggregate retrieval metrics for the two routes."""

    n_queries: int
    semantic_top1_accuracy: float
    lexical_top1_accuracy: float
    lexical_top5_recall: float


class RetrievalAblation(BaseModel):
    """The full retrieval ablation with rows and summary."""

    cutoff_year: int
    rows: list[RetrievalAblationRow]
    summary: RetrievalAblationSummary


def run_retrieval_ablation(
    semantic_retriever,
    lexical_retriever: LexicalRetriever,
    cases: list[tuple[str, list[str]]],
    cutoff_year: int,
    top_k: int = 5,
) -> RetrievalAblation:
    """Compare semantic and lexical retrieval on the same labeled cases."""
    rows: list[RetrievalAblationRow] = []
    for query, expected in cases:
        expected_set = set(expected)
        semantic_result = semantic_retriever.retrieve(
            query, as_of_year=cutoff_year, limit=top_k
        )
        semantic_ids = [hit.doc_id for hit in semantic_result.hits]
        semantic_top1 = semantic_ids[0] if semantic_ids else None

        lexical_hits = lexical_retriever.retrieve(
            query, as_of_year=cutoff_year, limit=top_k
        )
        lexical_ids = [hit.doc_id for hit in lexical_hits]
        lexical_top1 = lexical_ids[0] if lexical_ids else None
        recall = (
            len(expected_set.intersection(lexical_ids)) / len(expected_set)
            if expected_set
            else 0.0
        )
        rows.append(
            RetrievalAblationRow(
                query=query,
                expected=list(expected),
                semantic_top1=semantic_top1,
                semantic_top1_correct=semantic_top1 in expected_set,
                lexical_top1=lexical_top1,
                lexical_top1_correct=lexical_top1 in expected_set,
                lexical_top5_recall=round(recall, 4),
            )
        )

    summary = RetrievalAblationSummary(
        n_queries=len(rows),
        semantic_top1_accuracy=round(
            sum(r.semantic_top1_correct for r in rows) / len(rows), 4
        ),
        lexical_top1_accuracy=round(
            sum(r.lexical_top1_correct for r in rows) / len(rows), 4
        ),
        lexical_top5_recall=round(
            sum(r.lexical_top5_recall for r in rows) / len(rows), 4
        ),
    )
    return RetrievalAblation(
        cutoff_year=cutoff_year, rows=rows, summary=summary
    )


class RuleDecision(BaseModel):
    """The deterministic rule choice for one event."""

    event: str
    chosen_fuel: str
    chosen_speed: float
    tce_per_day: float
    all_in_cost: float
    rule: str


class DecisionAblation(BaseModel):
    """Rule-based choices for both events and their agreement with the LLM."""

    decisions: list[RuleDecision]
    llm_choices: dict[str, str]
    agreement: dict[str, bool]
    overall_agreement: float


class RuleBasedDecider:
    """Select the compliant option with the highest TCE without a language model."""

    rule_name = "compliance filter then TCE argmax"

    def decide(
        self,
        event: str,
        evaluations: list[OptionEvaluation],
    ) -> RuleDecision:
        if not evaluations:
            raise ValueError("No compliant option is available for the rule.")
        best = max(evaluations, key=lambda option: option.tce_per_day)
        return RuleDecision(
            event=event,
            chosen_fuel=best.fuel.value,
            chosen_speed=best.speed,
            tce_per_day=best.tce_per_day,
            all_in_cost=best.all_in_cost,
            rule=self.rule_name,
        )


def run_decision_ablation(
    vessel: VesselParams,
    voyage: VoyageParams,
    prices: FuelPriceSet,
    llm_choices: dict[str, str],
    factors: BlackCarbonFactors | None = None,
    scrubber_day_cost: float = DEFAULT_SCRUBBER_DAY_COST,
) -> DecisionAblation:
    """Run the deterministic rule on both events and compare with the LLM."""
    chosen_factors = factors or BlackCarbonFactors()
    decider = RuleBasedDecider()
    decisions: list[RuleDecision] = []

    # Event 1: the scrubber-fitted heavy-fuel path is compliant.
    event1_evaluations = evaluate_options(
        vessel,
        voyage,
        prices,
        chosen_factors,
        scrubber_day_cost=scrubber_day_cost,
        hfo_compliant=True,
    )
    decisions.append(decider.decide("event1", event1_evaluations))

    # Event 2: heavy fuel is non-compliant under the Arctic ban, so it is
    # removed before the rule is applied.
    event2_evaluations = evaluate_options(
        vessel,
        voyage,
        prices,
        chosen_factors,
        scrubber_day_cost=scrubber_day_cost,
        hfo_compliant=False,
    )
    decisions.append(decider.decide("event2", event2_evaluations))

    agreement = {
        decision.event: decision.chosen_fuel
        == llm_choices.get(decision.event)
        for decision in decisions
    }
    return DecisionAblation(
        decisions=decisions,
        llm_choices=llm_choices,
        agreement=agreement,
        overall_agreement=round(
            sum(agreement.values()) / len(agreement), 4
        ),
    )
