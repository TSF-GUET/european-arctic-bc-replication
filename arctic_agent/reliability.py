"""Reliability audit for repeated independent agent runs.

The module turns each independent run into a :class:`RunOutcome`, and it
aggregates a set of runs into a :class:`ReliabilityReport`. The report records
the temperature and the number of independent runs, and it then quantifies the
cross-run fuel-choice agreement with a Wilson interval, the grounding rate, the
iteration-count distribution, the tool-call sequence agreement, and the mean
and spread of the continuous tool outputs.

A runner is injected so the same statistics apply to a live chat model and to
an offline deterministic double. The online runner calls the real agent, while
the offline runner keeps the deterministic tools and only models the
temperature-induced randomness of the final fuel choice. Every numeric value
still comes from a deterministic tool in both cases.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Protocol

import numpy as np
from pydantic import BaseModel

from .agent.config import AgentConfig
from .agent.models import AgentRunResult
from .agent.tools_runtime import ToolRuntime

EVENT_LABELS = ("event1", "event2")
EVENT_CUTOFF = {"event1": 2019, "event2": 2023}
EVENT_HSFO_COMPLIANT = {"event1": True, "event2": False}

REFERENCE_VESSEL = {
    "name": "Illustrative Handymax",
    "v_design": 14.5,
    "f_design": 30.0,
    "f_aux": 1.2,
    "dwt": 60000,
    "v_min": 8.0,
    "v_max": 15.0,
    "ice_speed_cap": None,
}
REFERENCE_VOYAGE = {
    "distance_nm": 8000,
    "port_days": 4,
    "port_canal_fee": 150000,
    "freight_revenue": 1200000,
}
REFERENCE_MARKET = {"fuel_price": 600, "daily_charter_rate": 18000}


def reference_options(event: str) -> list[dict]:
    """Return the three fuel options with the event compliance flag."""
    return [
        {
            "fuel": "HSFO",
            "price": 450.0,
            "requires_scrubber": True,
            "scrubber_day_cost": 2500.0,
            "compliant": EVENT_HSFO_COMPLIANT[event],
        },
        {
            "fuel": "VLSFO",
            "price": 600.0,
            "requires_scrubber": False,
            "scrubber_day_cost": 0.0,
            "compliant": True,
        },
        {
            "fuel": "MGO",
            "price": 700.0,
            "requires_scrubber": False,
            "scrubber_day_cost": 0.0,
            "compliant": True,
        },
    ]


class RunOutcome(BaseModel):
    """Standardized output of one independent run."""

    event: str
    run_id: int
    final_fuel: str
    speed: float
    tce_per_day: float
    total_cost: float
    bc_kg: float
    iterations: int
    grounded: bool
    all_succeeded: bool
    tool_sequence: list[str]


class ContinuousStats(BaseModel):
    """Mean and spread of one continuous output across runs."""

    mean: float
    std: float
    minimum: float
    maximum: float


class ReliabilityReport(BaseModel):
    """Cross-run reliability summary for one event and temperature."""

    event: str
    temperature: float
    n_runs: int
    fuel_counts: dict[str, int]
    modal_fuel: str
    agreement_rate: float
    wilson_low: float
    wilson_high: float
    grounding_rate: float
    all_succeeded_rate: float
    iteration_values: list[int]
    iteration_min: int
    iteration_max: int
    modal_tool_sequence: list[str]
    tool_sequence_agreement: float
    speed: ContinuousStats
    tce_per_day: ContinuousStats
    total_cost: ContinuousStats
    bc_kg: ContinuousStats
    deterministic: bool


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def is_constant(values: list[float], rel_tol: float = 1e-12) -> bool:
    """Return whether the spread is below a floating-point noise tolerance."""
    arr = np.asarray(values, dtype=float)
    spread = float(arr.max() - arr.min())
    scale = max(abs(float(arr.mean())), 1.0)
    return spread <= rel_tol * scale


def _cont_stats(values: list[float]) -> ContinuousStats:
    arr = np.asarray(values, dtype=float)
    # A noise-level spread comes from floating-point summation rather than
    # sampling variation, so report it as an exact zero.
    std = 0.0 if is_constant(values) else float(arr.std(ddof=0))
    return ContinuousStats(
        mean=float(arr.mean()),
        std=std,
        minimum=float(arr.min()),
        maximum=float(arr.max()),
    )


def _tool_result(result: AgentRunResult, name: str) -> dict:
    for execution in result.executions:
        if execution.name == name and execution.result is not None:
            return execution.result
    raise KeyError(f"The run trace does not contain a {name} result.")


def outcome_from_result(
    result: AgentRunResult, run_id: int, event: str
) -> RunOutcome:
    """Build a standardized outcome from a live agent run trace."""
    opt = _tool_result(result, "optimize_speed")
    cmp = _tool_result(result, "compare_fuels")
    bc = _tool_result(result, "black_carbon")
    return RunOutcome(
        event=event,
        run_id=run_id,
        final_fuel=cmp["recommended_fuel"],
        speed=opt["optimal_speed"],
        tce_per_day=opt["optimal_tce_per_day"],
        total_cost=cmp["recommended_total_cost"],
        bc_kg=bc["candidate"]["total_bc_kg"],
        iterations=result.iterations,
        grounded="policy_search" in result.tool_names,
        all_succeeded=result.all_tools_succeeded,
        tool_sequence=result.tool_names,
    )


def summarize(
    outcomes: list[RunOutcome], temperature: float, event: str
) -> ReliabilityReport:
    """Aggregate independent run outcomes into a reliability report."""
    n = len(outcomes)
    if n == 0:
        raise ValueError("At least one run is needed to summarize reliability.")

    fuels = [outcome.final_fuel for outcome in outcomes]
    fuel_counts = Counter(fuels)
    modal_fuel, modal_n = fuel_counts.most_common(1)[0]
    wilson_low, wilson_high = wilson_interval(modal_n, n)

    sequences = [tuple(outcome.tool_sequence) for outcome in outcomes]
    modal_sequence, modal_sequence_n = Counter(sequences).most_common(1)[0]

    iterations = [outcome.iterations for outcome in outcomes]
    continuous = {
        "speed": _cont_stats([o.speed for o in outcomes]),
        "tce_per_day": _cont_stats([o.tce_per_day for o in outcomes]),
        "total_cost": _cont_stats([o.total_cost for o in outcomes]),
        "bc_kg": _cont_stats([o.bc_kg for o in outcomes]),
    }
    deterministic = modal_n == n and all(
        is_constant([getattr(o, name) for o in outcomes])
        for name in ("speed", "tce_per_day", "total_cost", "bc_kg")
    )
    return ReliabilityReport(
        event=event,
        temperature=temperature,
        n_runs=n,
        fuel_counts=dict(fuel_counts),
        modal_fuel=modal_fuel,
        agreement_rate=modal_n / n,
        wilson_low=wilson_low,
        wilson_high=wilson_high,
        grounding_rate=sum(o.grounded for o in outcomes) / n,
        all_succeeded_rate=sum(o.all_succeeded for o in outcomes) / n,
        iteration_values=iterations,
        iteration_min=min(iterations),
        iteration_max=max(iterations),
        modal_tool_sequence=list(modal_sequence),
        tool_sequence_agreement=modal_sequence_n / n,
        deterministic=deterministic,
        **continuous,
    )


class Runner(Protocol):
    """Protocol for any object that executes one independent run."""

    def run(self, event: str) -> RunOutcome: ...


def run_reliability(
    runner: Runner, event: str, n_runs: int, temperature: float
) -> ReliabilityReport:
    """Execute ``n_runs`` independent runs and return their reliability report."""
    outcomes: list[RunOutcome] = []
    for run_id in range(n_runs):
        outcome = runner.run(event)
        outcomes.append(outcome.model_copy(update={"run_id": run_id}))
    return summarize(outcomes, temperature, event)


class OfflineChoiceRunner:
    """Deterministic offline runner with a modeled choice-layer flip probability.

    The runner calls the real deterministic tools for every numeric value, so
    the speed, cost and black-carbon figures are genuine. It only models the
    temperature-induced randomness of the final fuel choice through a flip
    probability and a seeded random generator. A zero flip probability
    reproduces the greedy case, where every run is identical.
    """

    def __init__(
        self,
        flip_prob: float = 0.0,
        seed: int = 2026,
        runtime: ToolRuntime | None = None,
    ):
        if not 0.0 <= flip_prob <= 1.0:
            raise ValueError("flip_prob must lie between 0 and 1.")
        self._runtime = runtime or ToolRuntime()
        self._flip_prob = flip_prob
        self._rng = random.Random(seed)

    def run(self, event: str) -> RunOutcome:
        opt = self._runtime.execute(
            "optimize_speed",
            {
                "vessel": REFERENCE_VESSEL,
                "voyage": REFERENCE_VOYAGE,
                "market": REFERENCE_MARKET,
            },
        )
        speed = opt["optimal_speed"]
        cmp = self._runtime.execute(
            "compare_fuels",
            {
                "vessel": REFERENCE_VESSEL,
                "voyage": REFERENCE_VOYAGE,
                "speed": speed,
                "options": reference_options(event),
            },
        )
        compliant = [o for o in cmp["options"] if o["compliant"]]
        chosen = cmp["recommended_fuel"]
        if len(compliant) > 1 and self._rng.random() < self._flip_prob:
            alternatives = [
                o["fuel"] for o in compliant if o["fuel"] != chosen
            ]
            chosen = self._rng.choice(alternatives)
        chosen_option = next(
            o for o in cmp["options"] if o["fuel"] == chosen
        )
        bc = self._runtime.execute(
            "black_carbon",
            {
                "vessel": REFERENCE_VESSEL,
                "voyage": REFERENCE_VOYAGE,
                "fuel": chosen,
                "speed": speed,
                "scrubber_fitted": chosen == "HSFO",
            },
        )
        return RunOutcome(
            event=event,
            run_id=0,
            final_fuel=chosen,
            speed=speed,
            tce_per_day=opt["optimal_tce_per_day"],
            total_cost=chosen_option["total_cost"],
            bc_kg=bc["candidate"]["total_bc_kg"],
            iterations=4,
            grounded=False,
            all_succeeded=True,
            tool_sequence=["optimize_speed", "compare_fuels", "black_carbon"],
        )


def build_event_config(event: str) -> AgentConfig:
    """Return the frozen agent configuration for one event."""
    if event == "event1":
        return AgentConfig.for_event1()
    if event == "event2":
        return AgentConfig.for_event2()
    raise KeyError(f"Unknown event label: {event}")
