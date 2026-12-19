"""Unit tests for the LLM ablation baselines."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.ablation import (  # noqa: E402
    LexicalRetriever,
    RuleBasedDecider,
    run_decision_ablation,
    tokenize,
)
from arctic_agent.multiagent import FuelPriceSet  # noqa: E402
from arctic_agent.schemas import VesselParams, VoyageParams  # noqa: E402


def make_records() -> list[dict]:
    return [
        {"doc_id": "doc1", "text": "global sulfur cap fuel oil regulation",
         "known_year": 2016, "section_path": "a"},
        {"doc_id": "doc2", "text": "black carbon arctic shipping emission",
         "known_year": 2018, "section_path": "b"},
        {"doc_id": "doc3", "text": "heavy fuel oil ban exemption arctic",
         "known_year": 2023, "section_path": "c"},
    ]


def make_vessel() -> VesselParams:
    return VesselParams(
        name="baseline", v_design=14.5, f_design=30.0, f_aux=1.2,
        dwt=60000, v_min=8.0, v_max=15.5,
    )


def make_voyage() -> VoyageParams:
    return VoyageParams(
        distance_nm=8000, port_days=4, port_canal_fee=150000,
        freight_revenue=1200000,
    )


def make_prices() -> FuelPriceSet:
    return FuelPriceSet(hsfo=450.0, vlsfo=600.0, mgo=700.0)


class TokenizeTests(unittest.TestCase):
    def test_lowercase_and_alphanumeric(self):
        self.assertEqual(
            tokenize("Sulfur CAP 2020!"), ["sulfur", "cap", "2020"]
        )

    def test_empty(self):
        self.assertEqual(tokenize("!!!"), [])


class LexicalRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = LexicalRetriever(make_records())

    def test_cutoff_filters_future_documents(self):
        hits = self.retriever.retrieve(
            "arctic", as_of_year=2019, limit=5
        )
        ids = {hit.doc_id for hit in hits}
        self.assertNotIn("doc3", ids)
        self.assertEqual(len(ids), 2)

    def test_query_ranks_relevant_doc_first(self):
        hits = self.retriever.retrieve(
            "sulfur cap", as_of_year=2019, limit=3
        )
        self.assertEqual(hits[0].doc_id, "doc1")
        self.assertGreater(hits[0].score, 0)

    def test_scores_are_ordered(self):
        hits = self.retriever.retrieve(
            "black carbon", as_of_year=2019, limit=3
        )
        scores = [hit.score for hit in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))


class RuleBasedDeciderTests(unittest.TestCase):
    def test_rule_selects_highest_tce(self):
        from arctic_agent.emissions import BlackCarbonFactors
        from arctic_agent.multiagent import evaluate_options

        evaluations = evaluate_options(
            make_vessel(), make_voyage(), make_prices(),
            BlackCarbonFactors(),
        )
        decision = RuleBasedDecider().decide("event1", evaluations)
        tce_map = {o.fuel.value: o.tce_per_day for o in evaluations}
        expected = max(tce_map, key=tce_map.get)
        self.assertEqual(decision.chosen_fuel, expected)


class DecisionAblationTests(unittest.TestCase):
    def test_agreement_with_declared_llm_choices(self):
        result = run_decision_ablation(
            make_vessel(),
            make_voyage(),
            make_prices(),
            {"event1": "HSFO", "event2": "VLSFO"},
        )
        self.assertTrue(result.agreement["event1"])
        self.assertTrue(result.agreement["event2"])
        self.assertEqual(result.overall_agreement, 1.0)


if __name__ == "__main__":
    unittest.main()
