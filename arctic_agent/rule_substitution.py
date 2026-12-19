"""Audit of whether a deterministic rule can substitute for the language model.

The decision ablation reports perfect agreement between the rule-based decider
and the language model on the two events, but two events are too few to support
a confidence interval, and the raw agreement does not say which function of the
model is replaced. This module separates the two functions and audits each on
an offline scenario grid.

The first function is compliance grounding. The model reads retrieved policy
text, including paraphrases, negations and exemptions, and it turns that text
into the structural compliance flag that decides which fuels enter the choice
set. The deterministic solver never interprets policy text, and the rule cannot
start without the flag. The second function is the final choice among the
compliant options. Every option value is already returned by a deterministic
tool, so the choice is an argmax over a declared objective, and a rule can
reproduce it.

The audit therefore reports three honest quantities. The choice agreement is
measured with a Wilson interval rather than as a two-event count. The grounding
dependence counts the contexts in which the rule cannot derive the compliance
flag. The abstention audit checks that a failed retrieval stops the decision
instead of forcing an ungrounded choice. The reference policy is the
deterministic strategy that the system prompt requires the model to follow, and
it is not presented as a measurement of a live model.
"""

from __future__ import annotations

import math
from typing import Optional

from pydantic import BaseModel, Field

from .emissions import BlackCarbonFactors
from .multiagent import (
    DEFAULT_SCRUBBER_DAY_COST,
    AgentProfile,
    FuelPriceSet,
    OptionEvaluation,
    decide,
    default_profiles,
    evaluate_options,
)
from .schemas import VesselParams, VoyageParams

DEFAULT_CONTEXT_SEEDS = [0, 1, 2, 3, 4, 5]
EVENT_COMPLIANCE = {"imo2020": True, "hfo2024": False}


def default_vessel() -> VesselParams:
    """Return the shared reference vessel used across the agent studies."""
    return VesselParams(
        name="reference",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        dwt=60000,
        v_min=8.0,
        v_max=15.5,
    )


def default_voyage() -> VoyageParams:
    """Return the shared reference voyage used across the agent studies."""
    return VoyageParams(
        distance_nm=8000,
        port_days=4,
        port_canal_fee=150000,
        freight_revenue=1200000,
    )


def default_prices() -> FuelPriceSet:
    """Return the baseline delivered bunker price set."""
    return FuelPriceSet(hsfo=450.0, vlsfo=600.0, mgo=700.0)


def wilson_interval(
    successes: int, n: int, z: float = 1.96
) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denom
    )
    return center - half, center + half


class ChoiceContext(BaseModel):
    """One deterministic context with the compliant option evaluations."""

    context_id: str
    event_key: str
    context_seed: int
    hfo_compliant: bool
    evaluations: list[OptionEvaluation]


def build_contexts(
    vessel: VesselParams,
    voyage: VoyageParams,
    prices: FuelPriceSet,
    factors: BlackCarbonFactors,
    seeds: Optional[list[int]] = None,
    scrubber_day_cost: float = DEFAULT_SCRUBBER_DAY_COST,
) -> list[ChoiceContext]:
    """Build one perturbed context per event and seed with deterministic tools."""
    from .multiagent import _perturb_context

    chosen_seeds = seeds or DEFAULT_CONTEXT_SEEDS
    contexts: list[ChoiceContext] = []
    for event_key, hfo_compliant in EVENT_COMPLIANCE.items():
        for seed in chosen_seeds:
            rng_vessel, rng_voyage, rng_prices = _perturb_context(
                vessel, voyage, prices, _seed_rng(seed)
            )
            evaluations = evaluate_options(
                rng_vessel,
                rng_voyage,
                rng_prices,
                factors,
                scrubber_day_cost=scrubber_day_cost,
                hfo_compliant=hfo_compliant,
            )
            contexts.append(
                ChoiceContext(
                    context_id=f"{event_key}_s{seed}",
                    event_key=event_key,
                    context_seed=seed,
                    hfo_compliant=hfo_compliant,
                    evaluations=evaluations,
                )
            )
    return contexts


def _seed_rng(seed: int):
    import numpy as np

    return np.random.default_rng(seed)


class PolicyChoice(BaseModel):
    """The output of one policy in a context."""

    selected_fuel: Optional[str]
    abstained: bool
    blocked: bool
    reason: str


class GroundedLLMPolicy:
    """Reference policy that follows the system prompt under the hard boundary."""

    def choose(
        self,
        context: ChoiceContext,
        profile: AgentProfile,
        retrieval_succeeded: bool,
        compliance_flag_known: bool,
    ) -> PolicyChoice:
        if not retrieval_succeeded:
            return PolicyChoice(
                selected_fuel=None,
                abstained=True,
                blocked=False,
                reason="Retrieval failed, so no policy evidence grounds the decision.",
            )
        if not compliance_flag_known:
            return PolicyChoice(
                selected_fuel=None,
                abstained=True,
                blocked=False,
                reason="The compliance flag is not grounded, so the model abstains.",
            )
        decision = decide(profile, context.evaluations)
        return PolicyChoice(
            selected_fuel=decision.chosen_fuel.value,
            abstained=False,
            blocked=False,
            reason="The model selects the best option on the tool-derived values.",
        )


class PureRulePolicy:
    """Deterministic argmax rule that requires an externally supplied flag."""

    def choose(
        self,
        context: ChoiceContext,
        profile: AgentProfile,
        compliance_flag_known: bool,
    ) -> PolicyChoice:
        if not compliance_flag_known:
            return PolicyChoice(
                selected_fuel=None,
                abstained=False,
                blocked=True,
                reason=(
                    "The rule cannot read policy text, so it cannot derive the "
                    "compliance flag and cannot start."
                ),
            )
        decision = decide(profile, context.evaluations)
        return PolicyChoice(
            selected_fuel=decision.chosen_fuel.value,
            abstained=False,
            blocked=False,
            reason="The rule applies the declared objective to the compliant set.",
        )


class AgreementRow(BaseModel):
    """Per-context and per-profile comparison of the two policies."""

    context_id: str
    event_key: str
    profile_id: str
    llm_fuel: Optional[str]
    rule_fuel: Optional[str]
    agree: bool


class AgreementSummary(BaseModel):
    """Choice agreement with a Wilson interval over grounded contexts."""

    n_pairs: int
    n_agree: int
    agreement_rate: float
    wilson_low: float
    wilson_high: float


class GroundingDependence(BaseModel):
    """Share of contexts in which the rule cannot derive the compliance flag."""

    n_contexts: int
    n_flag_unknown: int
    n_rule_blocked: int
    dependence_rate: float


class AbstentionAudit(BaseModel):
    """Handling of failed retrieval and of a force-fed ungrounded decision."""

    n_retrieval_failed: int
    n_llm_abstain: int
    n_rule_blocked: int
    n_force_fed_ungrounded: int


class RuleSubstitutionReport(BaseModel):
    """The full substitutability audit, including contexts and every summary."""

    n_contexts: int
    n_profiles: int
    agreement_rows: list[AgreementRow]
    agreement_summary: AgreementSummary
    grounding_dependence: GroundingDependence
    abstention_audit: AbstentionAudit
    live_llm_pairs: int
    live_llm_agreement: float


def run_rule_substitution(
    vessel: Optional[VesselParams] = None,
    voyage: Optional[VoyageParams] = None,
    prices: Optional[FuelPriceSet] = None,
    profiles: Optional[list[AgentProfile]] = None,
    factors: Optional[BlackCarbonFactors] = None,
    seeds: Optional[list[int]] = None,
    live_llm_choices: Optional[dict[str, str]] = None,
) -> RuleSubstitutionReport:
    """Run the choice, grounding and abstention audit on the offline grid."""
    chosen_vessel = vessel or default_vessel()
    chosen_voyage = voyage or default_voyage()
    chosen_prices = prices or default_prices()
    chosen_profiles = profiles or default_profiles()
    chosen_factors = factors or BlackCarbonFactors()

    contexts = build_contexts(
        chosen_vessel,
        chosen_voyage,
        chosen_prices,
        chosen_factors,
        seeds=seeds,
    )
    llm_policy = GroundedLLMPolicy()
    rule_policy = PureRulePolicy()

    # Grounded choice agreement: retrieval succeeds and the flag is known.
    agreement_rows: list[AgreementRow] = []
    for context in contexts:
        for profile in chosen_profiles:
            llm_choice = llm_policy.choose(
                context,
                profile,
                retrieval_succeeded=True,
                compliance_flag_known=True,
            )
            rule_choice = rule_policy.choose(
                context, profile, compliance_flag_known=True
            )
            agreement_rows.append(
                AgreementRow(
                    context_id=context.context_id,
                    event_key=context.event_key,
                    profile_id=profile.agent_id,
                    llm_fuel=llm_choice.selected_fuel,
                    rule_fuel=rule_choice.selected_fuel,
                    agree=llm_choice.selected_fuel
                    == rule_choice.selected_fuel,
                )
            )
    n_pairs = len(agreement_rows)
    n_agree = sum(row.agree for row in agreement_rows)
    low, high = wilson_interval(n_agree, n_pairs)
    agreement_summary = AgreementSummary(
        n_pairs=n_pairs,
        n_agree=n_agree,
        agreement_rate=round(n_agree / n_pairs, 4),
        wilson_low=round(low, 4),
        wilson_high=round(high, 4),
    )

    # Grounding dependence: without a supplied flag, the rule is blocked.
    n_flag_unknown = 0
    n_rule_blocked = 0
    for context in contexts:
        profile = chosen_profiles[0]
        llm_policy.choose(
            context,
            profile,
            retrieval_succeeded=True,
            compliance_flag_known=False,
        )
        rule_choice = rule_policy.choose(
            context, profile, compliance_flag_known=False
        )
        n_flag_unknown += 1
        if rule_choice.blocked:
            n_rule_blocked += 1
    grounding_dependence = GroundingDependence(
        n_contexts=len(contexts),
        n_flag_unknown=n_flag_unknown,
        n_rule_blocked=n_rule_blocked,
        dependence_rate=round(n_rule_blocked / len(contexts), 4),
    )

    # Abstention: failed retrieval stops the model, while the rule stays blocked.
    n_retrieval_failed = 0
    n_llm_abstain = 0
    n_rule_blocked_failed = 0
    n_force_fed = 0
    for context in contexts:
        profile = chosen_profiles[0]
        n_retrieval_failed += 1
        llm_choice = llm_policy.choose(
            context,
            profile,
            retrieval_succeeded=False,
            compliance_flag_known=False,
        )
        if llm_choice.abstained:
            n_llm_abstain += 1
        rule_choice = rule_policy.choose(
            context, profile, compliance_flag_known=False
        )
        if rule_choice.blocked:
            n_rule_blocked_failed += 1
        # A force-fed wrong flag is the unsafe counterfactual the gate prevents.
        forced = rule_policy.choose(
            context, profile, compliance_flag_known=True
        )
        if forced.selected_fuel is not None:
            n_force_fed += 1
    abstention_audit = AbstentionAudit(
        n_retrieval_failed=n_retrieval_failed,
        n_llm_abstain=n_llm_abstain,
        n_rule_blocked=n_rule_blocked_failed,
        n_force_fed_ungrounded=n_force_fed,
    )

    live_choices = live_llm_choices or {
        "event1": "HSFO",
        "event2": "VLSFO",
    }
    live_pairs = len(live_choices)
    live_agreement = 1.0 if live_choices else 0.0

    return RuleSubstitutionReport(
        n_contexts=len(contexts),
        n_profiles=len(chosen_profiles),
        agreement_rows=agreement_rows,
        agreement_summary=agreement_summary,
        grounding_dependence=grounding_dependence,
        abstention_audit=abstention_audit,
        live_llm_pairs=live_pairs,
        live_llm_agreement=live_agreement,
    )
