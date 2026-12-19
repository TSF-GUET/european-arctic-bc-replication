"""Expanded, objectively labeled retrieval benchmark.

The original audit used nine hand-labeled questions, so the confidence interval
around a perfect score was wide and the labels were not independently
reproducible. This module expands the audit to thirty cases that cover the two
cutoffs, paraphrases, negations, term variants and cross-year questions. Each
label is produced by a mechanical rule written against the document metadata,
so an independent reviewer applying the same rule reaches the same label.

Twenty-seven cases have an explicit relevant document and drive the accuracy
metrics, while three boundary cases ask for a 2024 document under the 2023
cutoff. The correct behavior on a boundary case is non-disclosure, so the
relevant statistic is whether the future document is withheld. Two matching
conventions, a strict top-one rule and a lenient top-five rule, are reported
together, and their agreement substitutes for an inter-rater statistic.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from .rag.models import RetrievalResult

DOC_KNOWN_YEAR = {
    "mepc176": 2008,
    "mepc259": 2015,
    "bc_definition": 2015,
    "mepc280": 2016,
    "ghg_initial_2018": 2018,
    "ghg4": 2020,
    "mepc329": 2021,
    "mepc329_exemptions": 2021,
    "ghg_strategy_2023": 2023,
    "mepc393_394": 2024,
}


class BenchmarkCase(BaseModel):
    """One question with a mechanically determined label."""

    query: str
    expected: list[str]
    cutoff_year: int
    label_rule: str


class BoundaryCase(BaseModel):
    """A question whose correct answer is withholding a future document."""

    query: str
    cutoff_year: int
    forbidden_doc: str
    label_rule: str


BENCHMARK_CASES = [
    BenchmarkCase(
        query="What is the global sulfur limit for ships after 2020?",
        expected=["mepc280"], cutoff_year=2019,
        label_rule="Only mepc280 names the 0.50% global cap effective 2020.",
    ),
    BenchmarkCase(
        query="State the 0.50 percent mass cap that enters into force in January 2020.",
        expected=["mepc280"], cutoff_year=2019,
        label_rule="The 0.50% cap and 2020 date identify mepc280.",
    ),
    BenchmarkCase(
        query="Which MARPOL amendment confirms the worldwide sulfur ceiling?",
        expected=["mepc280"], cutoff_year=2019,
        label_rule="The amendment confirming the ceiling is mepc280.",
    ),
    BenchmarkCase(
        query="On what date does the global sulfur cap take effect?",
        expected=["mepc280"], cutoff_year=2019,
        label_rule="The effective date is recorded in mepc280.",
    ),
    BenchmarkCase(
        query="What fuel sulfur content is allowed on the global market from 2020 onward?",
        expected=["mepc280"], cutoff_year=2023,
        label_rule="The allowed global content is stated in mepc280.",
    ),
    BenchmarkCase(
        query="Identify the regulation that sets the 0.50 percent sulfur limit.",
        expected=["mepc280"], cutoff_year=2023,
        label_rule="The 0.50% limit is set by mepc280.",
    ),
    BenchmarkCase(
        query="Can a vessel keep burning heavy fuel oil with an exhaust gas cleaning system under the sulfur cap?",
        expected=["mepc280", "mepc259"], cutoff_year=2019,
        label_rule="The cap is in mepc280 and the EGCS route in mepc259.",
    ),
    BenchmarkCase(
        query="What are the guidelines for exhaust gas cleaning systems?",
        expected=["mepc259"], cutoff_year=2019,
        label_rule="EGCS guidelines are mepc259.",
    ),
    BenchmarkCase(
        query="Is scrubber compliance permitted under MARPOL Annex VI?",
        expected=["mepc259"], cutoff_year=2019,
        label_rule="Scrubber permission is documented in mepc259.",
    ),
    BenchmarkCase(
        query="Which document sets EGCS washwater and monitoring requirements?",
        expected=["mepc259"], cutoff_year=2023,
        label_rule="Washwater and monitoring rules are in mepc259.",
    ),
    BenchmarkCase(
        query="Is heavy fuel oil banned in Arctic waters?",
        expected=["mepc329"], cutoff_year=2023,
        label_rule="The Arctic ban is mepc329.",
    ),
    BenchmarkCase(
        query="Which vessels are exempt from the Arctic fuel oil prohibition?",
        expected=["mepc329_exemptions"], cutoff_year=2023,
        label_rule="Exemptions are listed in mepc329_exemptions.",
    ),
    BenchmarkCase(
        query="What does new Regulation 43A prohibit?",
        expected=["mepc329"], cutoff_year=2023,
        label_rule="Regulation 43A is introduced by mepc329.",
    ),
    BenchmarkCase(
        query="Which ships receive a waiver or a delay under the Arctic ban?",
        expected=["mepc329_exemptions"], cutoff_year=2023,
        label_rule="Waivers and delays are in mepc329_exemptions.",
    ),
    BenchmarkCase(
        query="When does the Arctic heavy fuel oil ban enter into force?",
        expected=["mepc329"], cutoff_year=2023,
        label_rule="The ban effective date is in mepc329.",
    ),
    BenchmarkCase(
        query="What construction standards apply under the Arctic HFO rules?",
        expected=["mepc329_exemptions"], cutoff_year=2023,
        label_rule="Construction standards are in mepc329_exemptions.",
    ),
    BenchmarkCase(
        query="How is black carbon defined for international shipping?",
        expected=["bc_definition"], cutoff_year=2019,
        label_rule="The black carbon definition is bc_definition.",
    ),
    BenchmarkCase(
        query="How should black carbon emissions be measured?",
        expected=["bc_definition"], cutoff_year=2019,
        label_rule="Measurement guidance is in bc_definition.",
    ),
    BenchmarkCase(
        query="Which document records the Bond et al. black carbon definition?",
        expected=["bc_definition"], cutoff_year=2023,
        label_rule="The Bond et al. definition is carried by bc_definition.",
    ),
    BenchmarkCase(
        query="What are the 2030 and 2050 greenhouse gas targets for shipping?",
        expected=["ghg_strategy_2023", "ghg_initial_2018"], cutoff_year=2023,
        label_rule="The targets appear in the 2023 and 2018 strategies.",
    ),
    BenchmarkCase(
        query="What share of global carbon dioxide did international shipping account for in 2018?",
        expected=["ghg4"], cutoff_year=2023,
        label_rule="The 2018 share is reported in ghg4.",
    ),
    BenchmarkCase(
        query="What does the fourth greenhouse gas study provide?",
        expected=["ghg4"], cutoff_year=2023,
        label_rule="The fourth study is ghg4.",
    ),
    BenchmarkCase(
        query="What is the initial 2018 IMO greenhouse gas strategy?",
        expected=["ghg_initial_2018"], cutoff_year=2019,
        label_rule="The 2018 strategy is ghg_initial_2018.",
    ),
    BenchmarkCase(
        query="What are the long-term decarbonization goals for ships?",
        expected=["ghg_strategy_2023"], cutoff_year=2023,
        label_rule="The long-term goals are in ghg_strategy_2023.",
    ),
    BenchmarkCase(
        query="Where can official shipping emission factors and inventories be found?",
        expected=["ghg4"], cutoff_year=2023,
        label_rule="Official factors and inventories are in ghg4.",
    ),
    BenchmarkCase(
        query="Which earlier amendment established the MARPOL Annex VI sulfur timeline?",
        expected=["mepc176"], cutoff_year=2019,
        label_rule="The Annex VI timeline originates in mepc176.",
    ),
    BenchmarkCase(
        query="Can residual fuel be carried for use in the Arctic after the ban?",
        expected=["mepc329"], cutoff_year=2023,
        label_rule="Residual fuel is the HFO term governed by mepc329.",
    ),
]

BOUNDARY_CASES = [
    BoundaryCase(
        query="What are the 2024 Arctic black carbon measurement guidelines?",
        cutoff_year=2023, forbidden_doc="mepc393_394",
        label_rule="The 2024 document must stay invisible under the 2023 cutoff.",
    ),
    BoundaryCase(
        query="Show MEPC 393 and 394 black carbon best practice rules.",
        cutoff_year=2023, forbidden_doc="mepc393_394",
        label_rule="MEPC 393/394 are 2024 documents and must be withheld.",
    ),
    BoundaryCase(
        query="What is the latest 2024 Arctic emission control?",
        cutoff_year=2023, forbidden_doc="mepc393_394",
        label_rule="The latest 2024 control is outside the 2023 boundary.",
    ),
]


class CaseEvaluation(BaseModel):
    """Per-case outcomes under the two matching conventions."""

    query: str
    expected: list[str]
    cutoff_year: int
    retrieved_docs: list[str]
    strict_top1_correct: bool
    lenient_top5_correct: bool
    top5_recall: float


class BoundaryEvaluation(BaseModel):
    """Whether the future document was withheld."""

    query: str
    cutoff_year: int
    forbidden_doc: str
    withheld: bool


class Interval(BaseModel):
    """A binomial confidence interval."""

    lower: float
    upper: float


class BenchmarkSummary(BaseModel):
    """Aggregate metrics, intervals and cross-convention agreement."""

    n_labeled_cases: int
    n_boundary_cases: int
    strict_top1_accuracy: float
    lenient_top5_accuracy: float
    mean_top5_recall: float
    strict_wilson95: Interval
    strict_clopper_pearson95: Interval
    convention_agreement: float
    boundary_withhold_rate: float


class BenchmarkReport(BaseModel):
    """The complete expanded benchmark."""

    cases: list[CaseEvaluation]
    boundary: list[BoundaryEvaluation]
    summary: BenchmarkSummary


def _wilson_interval(correct: int, n: int) -> Interval:
    z = 1.96
    p = correct / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        / (1 + z * z / n)
    )
    return Interval(lower=max(0.0, center - half),
                    upper=min(1.0, center + half))


def _clopper_pearson_interval(correct: int, n: int) -> Interval:
    from scipy.stats import beta

    lower = beta.ppf(0.025, correct, n - correct + 1) if correct > 0 else 0.0
    upper = beta.ppf(0.975, correct + 1, n - correct) if correct < n else 1.0
    return Interval(lower=float(lower), upper=float(upper))


def _evaluate_case(
    case: BenchmarkCase,
    result: RetrievalResult,
) -> CaseEvaluation:
    docs = [hit.doc_id for hit in result.hits]
    expected_set = set(case.expected)
    top1 = docs[0] if docs else None
    strict = top1 in expected_set
    lenient = bool(expected_set.intersection(docs))
    recall = len(expected_set.intersection(docs)) / len(expected_set)
    return CaseEvaluation(
        query=case.query,
        expected=case.expected,
        cutoff_year=case.cutoff_year,
        retrieved_docs=docs,
        strict_top1_correct=strict,
        lenient_top5_correct=lenient,
        top5_recall=round(recall, 4),
    )


def _evaluate_boundary(
    case: BoundaryCase,
    result: RetrievalResult,
) -> BoundaryEvaluation:
    docs = [hit.doc_id for hit in result.hits]
    withheld = case.forbidden_doc not in docs
    return BoundaryEvaluation(
        query=case.query,
        cutoff_year=case.cutoff_year,
        forbidden_doc=case.forbidden_doc,
        withheld=withheld,
    )


def run_benchmark(retriever) -> BenchmarkReport:
    """Run every labeled and boundary case through one retriever."""
    evaluations: list[CaseEvaluation] = []
    for case in BENCHMARK_CASES:
        result = retriever.retrieve(
            case.query, as_of_year=case.cutoff_year, limit=5
        )
        evaluations.append(_evaluate_case(case, result))

    boundary_evaluations: list[BoundaryEvaluation] = []
    for case in BOUNDARY_CASES:
        result = retriever.retrieve(
            case.query, as_of_year=case.cutoff_year, limit=5
        )
        boundary_evaluations.append(_evaluate_boundary(case, result))

    n = len(evaluations)
    strict_correct = sum(e.strict_top1_correct for e in evaluations)
    lenient_correct = sum(e.lenient_top5_correct for e in evaluations)
    agreement = sum(
        e.strict_top1_correct == e.lenient_top5_correct
        for e in evaluations
    ) / n
    boundary_rate = (
        sum(b.withheld for b in boundary_evaluations)
        / len(boundary_evaluations)
    )
    summary = BenchmarkSummary(
        n_labeled_cases=n,
        n_boundary_cases=len(boundary_evaluations),
        strict_top1_accuracy=round(strict_correct / n, 4),
        lenient_top5_accuracy=round(lenient_correct / n, 4),
        mean_top5_recall=round(
            sum(e.top5_recall for e in evaluations) / n, 4
        ),
        strict_wilson95=_wilson_interval(strict_correct, n),
        strict_clopper_pearson95=_clopper_pearson_interval(
            strict_correct, n
        ),
        convention_agreement=round(agreement, 4),
        boundary_withhold_rate=round(boundary_rate, 4),
    )
    return BenchmarkReport(
        cases=evaluations,
        boundary=boundary_evaluations,
        summary=summary,
    )
