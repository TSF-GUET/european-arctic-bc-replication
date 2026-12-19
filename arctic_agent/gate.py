"""Deterministic validation gate for the two-event design.

The gate is a mechanical release rule. It compares an independently produced
simulated effect with the observed causal estimate in standardized units, and
it returns a binary decision. The gate never constructs the simulated effect,
so the evidence cannot be reverse-engineered from the observed estimate. When
no independent simulation is available, the gate blocks release by default.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class GateConfig(BaseModel):
    """Frozen settings for the gate, fixed before the validation run."""

    # Tolerance in standardized units.
    tolerance: float = Field(1.0, gt=0)
    # Use the cluster-robust standard error as the scale when true. When false,
    # use the absolute observed effect.
    scale_with_standard_error: bool = True


class GateResult(BaseModel):
    """Inputs, standardized discrepancy and the binary release decision."""

    observed: float
    observed_se: float | None
    simulated: float | None
    scale: float
    standardized_discrepancy: float | None
    tolerance: float
    passed: bool
    reason: str


def evaluate_gate(
    observed: float,
    observed_se: float | None,
    simulated: float | None,
    config: GateConfig | None = None,
) -> GateResult:
    """Evaluate the gate for one observed and one simulated effect."""
    cfg = config or GateConfig()
    if cfg.scale_with_standard_error:
        if not observed_se or observed_se <= 0:
            raise ValueError(
                "A positive standard error is required for standard-error scaling."
            )
        scale = observed_se
    else:
        scale = abs(observed)
    if scale <= 0:
        raise ValueError("The gate scale must be positive.")

    if simulated is None:
        return GateResult(
            observed=observed,
            observed_se=observed_se,
            simulated=None,
            scale=scale,
            standardized_discrepancy=None,
            tolerance=cfg.tolerance,
            passed=False,
            reason=(
                "No independent simulated effect is available, so the gate "
                "blocks extrapolation by default."
            ),
        )

    discrepancy = abs(simulated - observed) / scale
    passed = discrepancy <= cfg.tolerance
    if passed:
        reason = (
            f"The standardized discrepancy of {discrepancy:.3f} is within the "
            f"frozen tolerance of {cfg.tolerance:.3f}, so the gate passes."
        )
    else:
        reason = (
            f"The standardized discrepancy of {discrepancy:.3f} exceeds the "
            f"frozen tolerance of {cfg.tolerance:.3f}, so the gate blocks."
        )
    return GateResult(
        observed=observed,
        observed_se=observed_se,
        simulated=simulated,
        scale=scale,
        standardized_discrepancy=discrepancy,
        tolerance=cfg.tolerance,
        passed=passed,
        reason=reason,
    )
