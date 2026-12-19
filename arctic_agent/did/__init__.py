"""Difference-in-differences baseline for the two-event causal design."""

from .data import (
    PanelData,
    attach_environment_controls,
    build_cell_environment,
    load_environment_controls,
    load_panel,
    load_panel_with_environment,
    make_cell_panel,
    make_synthetic_panel,
)
from .diagnostics import (
    placebo_lead_time,
    placebo_random_assignment,
    run_diagnostics,
    test_parallel_trends,
)
from .events import EVENT1, EVENT2, EventConfig, EVENTS
from .estimator import estimate_event_study, estimate_twfe
from .results import (
    DiagnosticReport,
    DiagnosticResult,
    DIDResult,
    EventStudyResult,
)

__all__ = [
    "PanelData",
    "attach_environment_controls",
    "build_cell_environment",
    "load_environment_controls",
    "load_panel",
    "load_panel_with_environment",
    "make_cell_panel",
    "make_synthetic_panel",
    "placebo_lead_time",
    "placebo_random_assignment",
    "run_diagnostics",
    "test_parallel_trends",
    "EVENT1",
    "EVENT2",
    "EventConfig",
    "EVENTS",
    "estimate_event_study",
    "estimate_twfe",
    "DiagnosticReport",
    "DiagnosticResult",
    "DIDResult",
    "EventStudyResult",
]
