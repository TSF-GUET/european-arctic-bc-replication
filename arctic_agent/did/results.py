"""Result containers for DiD estimation and identification diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DIDResult:
    """Point estimate of the average treatment effect from a TWFE regression."""

    att: float
    std_error: float
    ci_low: float
    ci_high: float
    p_value: float
    n_obs: int
    n_units: int
    n_periods: int
    r_squared: float

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def summary(self) -> str:
        return (
            f"ATT = {self.att:.4f}  (SE {self.std_error:.4f}, "
            f"95% CI [{self.ci_low:.4f}, {self.ci_high:.4f}], "
            f"p = {self.p_value:.4f}; n={self.n_obs}, "
            f"units={self.n_units}, periods={self.n_periods})"
        )


@dataclass
class EventStudyResult:
    """Dynamic treatment effects over relative event time."""

    relative_times: list[int]
    coefficients: list[float]
    std_errors: list[float]
    ci_low: list[float]
    ci_high: list[float]
    baseline_time: int  # Omitted reference period, typically -1.
    # Calendar-month effects removed before the event study when seasonal
    # controls are requested. Keys are months 1..12 and the reference month is
    # zero by construction. It stays None for the unadjusted specification.
    month_effects: dict | None = None

    def at(self, relative_time: int) -> float:
        return self.coefficients[self.relative_times.index(relative_time)]

    @property
    def pre_times(self) -> list[int]:
        return [t for t in self.relative_times if t < self.baseline_time]

    @property
    def post_times(self) -> list[int]:
        return [t for t in self.relative_times if t > self.baseline_time]

    def pre_coefficients(self) -> list[float]:
        return [
            self.coefficients[self.relative_times.index(t)]
            for t in self.pre_times
        ]


@dataclass
class DiagnosticResult:
    """One identification check and its go/no-go verdict."""

    name: str
    passed: bool
    detail: str
    statistic: float | None = None
    p_value: float | None = None


@dataclass
class DiagnosticReport:
    """Aggregate verdict across all identification checks."""

    results: list[DiagnosticResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def add(self, result: DiagnosticResult) -> None:
        self.results.append(result)
