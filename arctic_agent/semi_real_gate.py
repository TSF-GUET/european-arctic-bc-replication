"""Semi-realistic validation gate on an anchored price-shock benchmark.

The real IMO 2020 gate blocks because the deterministic solver predicts almost
no speed change on a fixed fleet while the observed estimate is large. That
result is informative, but it leaves the gate demonstrated only on a purely
synthetic self-check on the passing side. This module therefore builds a
semi-realistic benchmark in which every nuisance parameter is anchored to the
real data while the policy mechanism is one the solver is designed to capture.

The benchmark uses a real bunker-price increase inside the observed historical
range. The solver independently predicts the speed response, and a separate
semi-realistic panel supplies the observed estimate. The panel reuses the real
control cells' fixed effects and the real residual dispersion, so its noise
scale is not chosen for convenience. A correctly specified independent
simulation should pass the frozen gate, while a misspecified simulation that
ignores the shock should block. The two outcomes together show that the gate
releases valid evidence and still rejects invalid evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .did.data import PanelData
from .did.estimator import estimate_twfe
from .gate import GateConfig, GateResult, evaluate_gate
from .schemas import MarketParams, VesselParams, VoyageParams
from .solver import optimize_speed


class SemiRealConfig(BaseModel):
    """Frozen settings for the semi-realistic price-shock benchmark."""

    pre_price: float = Field(500.0, gt=0)
    post_price: float = Field(700.0, gt=0)
    treated_fraction: float = Field(0.5, gt=0, lt=1)
    seed: int = 2026


def _real_nuisance(real_control: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Extract real control-cell fixed effects and the residual dispersion."""
    fixed_effects = real_control.groupby("unit_id")["y"].mean().sort_index()
    residual = real_control["y"] - real_control["unit_id"].map(fixed_effects)
    return fixed_effects.to_numpy(), float(residual.std())


def solver_speed_change(
    vessel: VesselParams,
    voyage: VoyageParams,
    config: SemiRealConfig,
) -> float:
    """Independent solver prediction of the speed change under the shock."""
    pre = optimize_speed(
        vessel, voyage, MarketParams(fuel_price=config.pre_price)
    ).optimal_speed
    post = optimize_speed(
        vessel, voyage, MarketParams(fuel_price=config.post_price)
    ).optimal_speed
    return post - pre


def build_semi_real_panel(
    real_control: pd.DataFrame,
    vessel: VesselParams,
    voyage: VoyageParams,
    config: SemiRealConfig,
) -> tuple[PanelData, float]:
    """Build the observed semi-realistic panel and return it with the truth."""
    fixed_effects, noise_sd = _real_nuisance(real_control)
    rng = np.random.default_rng(config.seed)
    n_units = len(fixed_effects)
    n_treated = int(round(n_units * config.treated_fraction))
    treated_flag = np.zeros(n_units, dtype=bool)
    treated_flag[:n_treated] = True
    rng.shuffle(treated_flag)

    true_effect = solver_speed_change(vessel, voyage, config)
    rows = []
    for unit_index in range(n_units):
        unit_id = f"cell{unit_index:03d}"
        base = fixed_effects[unit_index]
        is_treated = bool(treated_flag[unit_index])
        for time_index, post in enumerate((False, True)):
            shock = true_effect if is_treated and post else 0.0
            y = base + shock + rng.normal(0.0, noise_sd)
            rows.append(
                {
                    "unit_id": unit_id,
                    "time": time_index,
                    "y": y,
                    "treated": is_treated,
                    "post": post,
                }
            )
    panel = PanelData(pd.DataFrame(rows), event_time=1)
    return panel, true_effect


class SemiRealGateStudy(BaseModel):
    """Observed estimate, correct and misspecified gates, and anchor metadata."""

    pre_price: float
    post_price: float
    n_units: int
    anchored_residual_sd: float
    true_effect: float
    observed_att: float
    observed_se: float
    correct_gate: GateResult
    misspecified_gate: GateResult


def run_semi_real_gate(
    real_control: pd.DataFrame,
    vessel: VesselParams,
    voyage: VoyageParams,
    config: SemiRealConfig | None = None,
    gate_config: GateConfig | None = None,
) -> SemiRealGateStudy:
    """Build the anchored benchmark and evaluate both gate scenarios."""
    cfg = config or SemiRealConfig()
    chosen_gate = gate_config or GateConfig(tolerance=1.0)

    panel, true_effect = build_semi_real_panel(
        real_control, vessel, voyage, cfg
    )
    did = estimate_twfe(panel)
    _, anchored_sd = _real_nuisance(real_control)

    correct_gate = evaluate_gate(
        observed=did.att,
        observed_se=did.std_error,
        simulated=true_effect,
        config=chosen_gate,
    )
    # A misspecified agent misses the price shock and predicts no speed change.
    misspecified_gate = evaluate_gate(
        observed=did.att,
        observed_se=did.std_error,
        simulated=0.0,
        config=chosen_gate,
    )

    return SemiRealGateStudy(
        pre_price=cfg.pre_price,
        post_price=cfg.post_price,
        n_units=panel.n_units,
        anchored_residual_sd=round(anchored_sd, 4),
        true_effect=round(true_effect, 4),
        observed_att=round(did.att, 4),
        observed_se=round(did.std_error, 4),
        correct_gate=correct_gate,
        misspecified_gate=misspecified_gate,
    )
