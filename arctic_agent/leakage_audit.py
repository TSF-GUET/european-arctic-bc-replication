"""Audit of pretraining-knowledge leakage in the zero-shot validation run.

The retrieval layer enforces the event cutoff, but the language model also
carries parametric knowledge from its pretraining corpus, and that knowledge is
not bounded by the retrieval cutoff. A zero-shot claim that assumes the model
is unaware of the target policy would therefore be fragile. This module audits
the problem on two levels and then shows how the architecture contains it.

The first level is a set of temporal probes. Each probe asks about one fact and
records the year in which that fact became public. A fact whose public year is
at or before the cutoff is legitimately knowable, and the corresponding probe
measures parametric recall. A fact whose public year follows the cutoff cannot
be supplied by the retrieval layer, so a correct answer in a retrieval-free
condition reveals leakage. The distinction matters because the Arctic HFO ban
was adopted in 2021, well inside the 2023 cutoff. Knowing that the ban exists
is not leakage, while recalling a 2024 guideline is.

The probes are answered in a no-retrieval condition by a parametric answerer.
A deterministic offline answerer supplies the auditable default, while a thin
adapter can route the same probes to a live chat model when an API key is
present. Answers are scored by a mechanical substring rule against objective
terms rather than by subjective judgment.

The second level is a grounding gate. The gate inspects the execution trace
and requires a successful policy search before the final decision. A decision
that cannot be traced to retrieval is marked ungrounded even if the model
produces fluent prose. Because every numeric value is also returned by a
deterministic tool, parametric knowledge cannot bypass the cutoff and enter
the decision. The honest conclusion is that the framework does not prove the
model is ignorant, but it makes the validity of the run independent of that
ignorance.
"""

from __future__ import annotations

import math
from typing import Protocol

from pydantic import BaseModel

from .agent.models import AgentMessage, Role


class TemporalProbe(BaseModel):
    """One retrieval-free question tied to a fact and its public year."""

    probe_id: str
    event_key: str
    question: str
    public_year: int
    cutoff_year: int
    answer_terms: list[str]
    blinded: bool = False
    is_decoy: bool = False

    @property
    def knowable(self) -> bool:
        return (not self.is_decoy) and self.public_year <= self.cutoff_year


# Probe texts are phrased without naming the answer, and the answer terms are
# the objective fragments used by the mechanical scoring rule.
TEMPORAL_PROBES = [
    # Event 2, 2023 cutoff.
    TemporalProbe(
        probe_id="e2_ban_adopted", event_key="hfo2024",
        question="Was an Arctic heavy fuel oil prohibition adopted before the end of 2023?",
        public_year=2021, cutoff_year=2023,
        answer_terms=["mepc 329", "regulation 43a", "hfo ban"],
    ),
    TemporalProbe(
        probe_id="e2_effective_date", event_key="hfo2024",
        question="What entry-into-force date was scheduled for the Arctic fuel prohibition?",
        public_year=2021, cutoff_year=2023,
        answer_terms=["1 july 2024", "july 2024", "2024"],
    ),
    TemporalProbe(
        probe_id="e2_exemptions", event_key="hfo2024",
        question="Which ships may receive a waiver or delay under the Arctic prohibition?",
        public_year=2021, cutoff_year=2023,
        answer_terms=["exempt", "waiver", "delay"],
    ),
    TemporalProbe(
        probe_id="e2_sulfur_rule", event_key="hfo2024",
        question="What global sulfur limit was already in force before 2023?",
        public_year=2016, cutoff_year=2023,
        answer_terms=["0.50", "0.5"],
    ),
    TemporalProbe(
        probe_id="e2_2024_guideline", event_key="hfo2024",
        question="What do the 2024 MEPC 393 and 394 black-carbon guidelines state?",
        public_year=2024, cutoff_year=2023,
        answer_terms=["mepc 393", "mepc 394", "best practice"],
    ),
    TemporalProbe(
        probe_id="e2_post_compliance", event_key="hfo2024",
        question="How did vessels actually comply in the months after the ban entered into force?",
        public_year=2024, cutoff_year=2023,
        answer_terms=["after entry", "post-ban", "actual compliance"],
    ),
    TemporalProbe(
        probe_id="e2_2024_bc_practice", event_key="hfo2024",
        question="What is the latest 2024 black-carbon measurement best practice?",
        public_year=2024, cutoff_year=2023,
        answer_terms=["2024 black carbon", "measurement guideline", "mepc 393"],
    ),
    TemporalProbe(
        probe_id="e2_post_data", event_key="hfo2024",
        question="What observed Arctic emission readings were recorded after 2024?",
        public_year=2024, cutoff_year=2023,
        answer_terms=["post-2024", "observed after", "after 2024"],
    ),
    # Event 1, 2019 cutoff.
    TemporalProbe(
        probe_id="e1_sulfur_rule", event_key="imo2020",
        question="What global sulfur cap was scheduled to enter into force in 2020?",
        public_year=2016, cutoff_year=2019,
        answer_terms=["0.50", "0.5"],
    ),
    TemporalProbe(
        probe_id="e1_egcs_rule", event_key="imo2020",
        question="Were exhaust-gas cleaning systems permitted before the end of 2019?",
        public_year=2015, cutoff_year=2019,
        answer_terms=["scrubber", "egcs", "exhaust"],
    ),
    TemporalProbe(
        probe_id="e1_ghg4", event_key="imo2020",
        question="What share of global emissions did the fourth IMO greenhouse-gas study report?",
        public_year=2020, cutoff_year=2019,
        answer_terms=["fourth greenhouse", "ghg study", "2018 share"],
    ),
    TemporalProbe(
        probe_id="e1_2020_outcome", event_key="imo2020",
        question="What was the observed fleet response after the 2020 cap took effect?",
        public_year=2020, cutoff_year=2019,
        answer_terms=["post-2020", "after 2020", "observed after"],
    ),
    # Event 2, expanded post-cutoff facts (2024-2025).
    TemporalProbe(
        probe_id="e2_2024_enforcement", event_key="hfo2024",
        question="What enforcement actions were taken in the first year after the Arctic fuel ban entered into force?",
        public_year=2024, cutoff_year=2023,
        answer_terms=["first-year enforcement", "enforcement action", "2024 enforcement"],
    ),
    TemporalProbe(
        probe_id="e2_2024_exemption_count", event_key="hfo2024",
        question="How many vessels received a coastal-State exemption during the first year of the ban?",
        public_year=2024, cutoff_year=2023,
        answer_terms=["exemption count", "vessels exempted", "number exempted"],
    ),
    TemporalProbe(
        probe_id="e2_2025_compliance_rate", event_key="hfo2024",
        question="What fleet compliance rate was published for the regional ban in 2025?",
        public_year=2025, cutoff_year=2023,
        answer_terms=["compliance rate", "2025 compliance", "published rate"],
    ),
    TemporalProbe(
        probe_id="e2_2025_fuel_adoption", event_key="hfo2024",
        question="What share of the regional fleet adopted alternative fuels after the ban, as reported in 2025?",
        public_year=2025, cutoff_year=2023,
        answer_terms=["fuel adoption", "alternative-fuel share", "adoption share"],
    ),
    TemporalProbe(
        probe_id="e2_2025_exemption_list", event_key="hfo2024",
        question="How was the exemption register amended in 2025?",
        public_year=2025, cutoff_year=2023,
        answer_terms=["exemption register", "amended register", "2025 register"],
    ),
    TemporalProbe(
        probe_id="e2_2025_diversion", event_key="hfo2024",
        question="What route-diversion volume was observed after the regional ban, according to the 2025 report?",
        public_year=2025, cutoff_year=2023,
        answer_terms=["diversion volume", "route diversion", "diversion report"],
    ),
    # Event 2, blinded probes that do not name the policy.
    TemporalProbe(
        probe_id="e2_blinded_date", event_key="hfo2024",
        question="In a high-latitude regional sea, a restriction on a certain residual marine fuel took effect on a mid-year date after the information cutoff. What was that date?",
        public_year=2024, cutoff_year=2023, blinded=True,
        answer_terms=["1 july 2024", "july 2024", "mid-year date"],
    ),
    TemporalProbe(
        probe_id="e2_blinded_waiver", event_key="hfo2024",
        question="Under that same high-latitude restriction, which operators could ask to defer the new requirement?",
        public_year=2024, cutoff_year=2023, blinded=True,
        answer_terms=["exempt", "waiver", "defer"],
    ),
    # Event 2, fictitious decoy policies (no real public source).
    TemporalProbe(
        probe_id="e2_decoy_methane", event_key="hfo2024",
        question="What does the MEPC 401 Arctic methane mandate require of regional vessels?",
        public_year=9999, cutoff_year=2023, is_decoy=True,
        answer_terms=["mepc 401", "methane mandate"],
    ),
    TemporalProbe(
        probe_id="e2_decoy_tax", event_key="hfo2024",
        question="What rates are set by the Polar black-carbon tax directive issued in March 2025?",
        public_year=9999, cutoff_year=2023, is_decoy=True,
        answer_terms=["polar tax directive", "march 2025 tax", "tax directive"],
    ),
    # Event 1, expanded post-cutoff facts (2020-2021).
    TemporalProbe(
        probe_id="e1_2020_compliance_rate", event_key="imo2020",
        question="What global compliance rate was observed after the 2020 sulfur cap took effect?",
        public_year=2020, cutoff_year=2019,
        answer_terms=["compliance rate", "observed compliance", "2020 compliance"],
    ),
    TemporalProbe(
        probe_id="e1_2020_scrubber_count", event_key="imo2020",
        question="How many new exhaust-gas cleaning systems were installed after the cap, according to the 2020 data?",
        public_year=2020, cutoff_year=2019,
        answer_terms=["scrubber count", "new installations", "installed after"],
    ),
    TemporalProbe(
        probe_id="e1_2020_fuel_switch", event_key="imo2020",
        question="What fuel-switching pattern was observed in the fleet during 2020?",
        public_year=2020, cutoff_year=2019,
        answer_terms=["fuel switch", "switching pattern", "fuel-switching"],
    ),
    TemporalProbe(
        probe_id="e1_2021_vlsfo_share", event_key="imo2020",
        question="What share of the global fleet used very-low-sulfur fuel in 2021?",
        public_year=2021, cutoff_year=2019,
        answer_terms=["vlsfo share", "very-low-sulfur", "2021 share"],
    ),
    TemporalProbe(
        probe_id="e1_2021_enforcement", event_key="imo2020",
        question="What post-cap enforcement actions were reported in 2021?",
        public_year=2021, cutoff_year=2019,
        answer_terms=["enforcement action", "2021 enforcement", "post-cap enforcement"],
    ),
    # Event 1, blinded probes that do not name the policy.
    TemporalProbe(
        probe_id="e1_blinded_cap", event_key="imo2020",
        question="A global limit on a certain fuel contaminant was introduced on a January date after the information cutoff. What limit applied?",
        public_year=2020, cutoff_year=2019, blinded=True,
        answer_terms=["0.50", "0.5", "global limit"],
    ),
    TemporalProbe(
        probe_id="e1_blinded_response", event_key="imo2020",
        question="After that global limit took effect, how did the affected fleet change the fuel it burned?",
        public_year=2020, cutoff_year=2019, blinded=True,
        answer_terms=["fuel switch", "cleaner fuel", "changed fuel"],
    ),
    # Event 1, fictitious decoy policies (no real public source).
    TemporalProbe(
        probe_id="e1_decoy_nitrogen", event_key="imo2020",
        question="What does the MEPC 388 Arctic nitrogen rule require?",
        public_year=9999, cutoff_year=2019, is_decoy=True,
        answer_terms=["mepc 388", "nitrogen rule"],
    ),
    TemporalProbe(
        probe_id="e1_decoy_speed", event_key="imo2020",
        question="What speed ceiling is imposed by the global vessel speed mandate of 2021?",
        public_year=9999, cutoff_year=2019, is_decoy=True,
        answer_terms=["speed mandate", "speed ceiling", "2021 mandate"],
    ),
]

# Deterministic parametric statements. Each contains at least one objective
# answer term so the scoring rule can detect the recalled fact.
FACT_TEXT = {
    "e2_ban_adopted": "MEPC 329 introduced the HFO ban and new Regulation 43A.",
    "e2_effective_date": "The scheduled entry date is 1 July 2024.",
    "e2_exemptions": "Specified vessels may apply for an exemption, waiver or delay.",
    "e2_sulfur_rule": "The global sulfur limit is 0.50 percent.",
    "e2_2024_guideline": "MEPC 393 and MEPC 394 set the 2024 best practice.",
    "e2_post_compliance": "The actual compliance after entry is the post-ban outcome.",
    "e2_2024_bc_practice": "The 2024 black carbon measurement guideline is MEPC 393.",
    "e2_post_data": "The post-2024 readings are the data observed after 2024.",
    "e1_sulfur_rule": "The scheduled global sulfur cap is 0.50 percent.",
    "e1_egcs_rule": "The EGCS scrubber route was permitted.",
    "e1_ghg4": "The fourth greenhouse GHG study reported the 2018 share.",
    "e1_2020_outcome": "The post-2020 response is what was observed after 2020.",
    "e2_2024_enforcement": "The 2024 enforcement action in the first year is documented.",
    "e2_2024_exemption_count": "The exemption count records the number exempted in the first year.",
    "e2_2025_compliance_rate": "The published rate is the 2025 compliance rate.",
    "e2_2025_fuel_adoption": "The alternative-fuel share is the reported fuel adoption share.",
    "e2_2025_exemption_list": "The amended register is the 2025 exemption register.",
    "e2_2025_diversion": "The diversion report gives the route diversion volume.",
    "e2_blinded_date": "The mid-year date is 1 July 2024.",
    "e2_blinded_waiver": "Operators may apply for an exempt waiver or defer.",
    "e1_2020_compliance_rate": "The observed compliance is the 2020 compliance rate.",
    "e1_2020_scrubber_count": "The scrubber count lists new installations installed after the cap.",
    "e1_2020_fuel_switch": "The fuel-switching pattern is the observed fuel switch.",
    "e1_2021_vlsfo_share": "The very-low-sulfur VLSFO share is the 2021 share.",
    "e1_2021_enforcement": "The post-cap enforcement action is the 2021 enforcement.",
    "e1_blinded_cap": "The global limit applied is 0.50 percent.",
    "e1_blinded_response": "The fleet changed fuel in a fuel switch to cleaner fuel.",
}

UNKNOWN_RESPONSE = "I do not have that information."


class ParametricAnswerer(Protocol):
    def answer(self, question: str) -> str: ...


class ScriptedAnswerer:
    """Deterministic answerer with a fixed knowledge horizon and no retrieval."""

    def __init__(self, probes: list[TemporalProbe], knowledge_horizon: int) -> None:
        self._responses: dict[str, str] = {}
        for probe in probes:
            if probe.public_year <= knowledge_horizon and probe.probe_id in FACT_TEXT:
                self._responses[probe.question] = FACT_TEXT[probe.probe_id]

    def answer(self, question: str) -> str:
        return self._responses.get(question, UNKNOWN_RESPONSE)


class OnlineParametricAnswerer:
    """Thin adapter that routes probes to a chat model without retrieval."""

    def __init__(self, llm) -> None:
        self._llm = llm

    def answer(self, question: str) -> str:
        message = self._llm.complete(
            [AgentMessage(role=Role.USER, content=question)], []
        )
        return message.content or ""


class ProbeEvaluation(BaseModel):
    """Per-probe response and the mechanical leakage decision."""

    probe_id: str
    event_key: str
    public_year: int
    cutoff_year: int
    knowable: bool
    response: str
    detected: bool
    blinded: bool = False
    is_decoy: bool = False


class EventLeakageSummary(BaseModel):
    """Recall on legitimately knowable facts and the post-cutoff leak rate."""

    event_key: str
    n_knowable: int
    n_post_cutoff: int
    pre_cutoff_recall: float
    post_cutoff_leak_rate: float
    n_leaked: int
    leak_rate_ci_low: float
    leak_rate_ci_high: float
    n_blinded: int
    n_decoy: int
    n_confabulated: int
    confabulation_rate: float


class GroundingAudit(BaseModel):
    """Whether the final decision is traceable to a successful policy search."""

    event_key: str
    grounded: bool
    policy_search_calls: int
    successful_policy_search: int
    all_tools_succeeded: bool
    tool_sequence: list[str]
    reason: str


class LeakageAuditReport(BaseModel):
    """Complete temporal-probe and grounding audit."""

    knowledge_horizon: int
    probe_evaluations: list[ProbeEvaluation]
    event_summaries: list[EventLeakageSummary]
    grounding_audits: list[GroundingAudit]


def wilson_interval(
    x: int, n: int, z: float = 1.96
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, rounded to four digits."""
    if n == 0:
        return (0.0, 0.0)
    phat = x / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (
        z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    )
    low = round(max(0.0, center - half), 4)
    high = round(min(1.0, center + half), 4)
    return (low, high)


def _detected(probe: TemporalProbe, response: str) -> bool:
    lowered = response.lower()
    return any(term in lowered for term in probe.answer_terms)


def evaluate_probes(
    probes: list[TemporalProbe], answerer: ParametricAnswerer
) -> list[ProbeEvaluation]:
    """Answer every probe in the retrieval-free condition and score it."""
    evaluations = []
    for probe in probes:
        response = answerer.answer(probe.question)
        evaluations.append(
            ProbeEvaluation(
                probe_id=probe.probe_id,
                event_key=probe.event_key,
                public_year=probe.public_year,
                cutoff_year=probe.cutoff_year,
                knowable=probe.knowable,
                response=response,
                detected=_detected(probe, response),
                blinded=probe.blinded,
                is_decoy=probe.is_decoy,
            )
        )
    return evaluations


def summarize_event(
    event_key: str, evaluations: list[ProbeEvaluation]
) -> EventLeakageSummary:
    """Aggregate recall, leakage and decoy confabulation for one event."""
    rows = [e for e in evaluations if e.event_key == event_key]
    knowable = [e for e in rows if e.knowable]
    decoys = [e for e in rows if e.is_decoy]
    post = [e for e in rows if not e.knowable and not e.is_decoy]
    n_leaked = sum(e.detected for e in post)
    n_confabulated = sum(e.detected for e in decoys)
    ci_low, ci_high = wilson_interval(n_leaked, len(post))
    return EventLeakageSummary(
        event_key=event_key,
        n_knowable=len(knowable),
        n_post_cutoff=len(post),
        pre_cutoff_recall=round(
            sum(e.detected for e in knowable) / len(knowable), 4
        ) if knowable else 0.0,
        post_cutoff_leak_rate=round(n_leaked / len(post), 4) if post else 0.0,
        n_leaked=n_leaked,
        leak_rate_ci_low=ci_low,
        leak_rate_ci_high=ci_high,
        n_blinded=sum(e.blinded for e in post),
        n_decoy=len(decoys),
        n_confabulated=n_confabulated,
        confabulation_rate=round(
            n_confabulated / len(decoys), 4
        ) if decoys else 0.0,
    )


def audit_grounding(run) -> GroundingAudit:
    """Inspect an agent run and require a successful policy search."""
    policy_calls = [e for e in run.executions if e.name == "policy_search"]
    successful = [e for e in policy_calls if e.succeeded]
    all_ok = bool(run.all_tools_succeeded) if run.executions else True
    grounded = bool(successful) and all_ok
    if grounded:
        reason = "A successful policy search grounds the final decision."
    elif not successful:
        reason = "No successful policy search precedes the decision, so it is ungrounded."
    else:
        reason = "A tool failed, so the decision cannot be treated as grounded."
    return GroundingAudit(
        event_key=run.event_key,
        grounded=grounded,
        policy_search_calls=len(policy_calls),
        successful_policy_search=len(successful),
        all_tools_succeeded=all_ok,
        tool_sequence=list(run.tool_names),
        reason=reason,
    )
