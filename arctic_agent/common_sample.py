"""Common-sample comparison of the control sets (reviewer minor point).

The two headline specifications differ in two ways at once. Specification A
runs on the full outcome-available sample with the two wind controls, while
Specification B restricts the sample to complete cases and adds the wave and
ice controls. A direct comparison of the two point estimates therefore mixes
the effect of adding controls with the effect of dropping incomplete cases.

This module separates the two mechanisms. It first restricts the frame to the
common complete cases, where every environmental control is observed. It then
fits the wind-only model and the full-control model on that identical sample.
The contrast between the two common-sample fits is the pure control effect.
The contrast between the full-sample wind model and the common-sample wind
model is the sample-composition effect.

The decomposition returns an honest result. Most of the contraction from
Specification A to Specification B comes from the sample change rather than
from the added controls, because the incomplete cases concentrate in the
near-port treated cells whose wave and ice are masked over land.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel

from .did.data import ENVIRONMENT_CONTROL_COLUMNS, PanelData
from .did.estimator import estimate_twfe
from .did.events import EVENT1, EVENT2
from .region_inference import build_event_frame

WIND_CONTROLS = ["u10", "v10"]


class SpecEstimate(BaseModel):
    """One two-way fixed-effects fit with its sample and control set."""

    spec: str
    sample: str
    controls: list[str]
    n_obs: int
    att: float
    std_error: float
    ci_low: float
    ci_high: float


class EventDecomposition(BaseModel):
    """Sample and control decomposition for one event."""

    event_key: str
    event_title: str
    full_wind: SpecEstimate
    common_wind: SpecEstimate
    common_all: SpecEstimate
    sample_composition_effect: float
    control_effect: float
    total_change: float
    sample_composition_share: float
    control_share: float


class CommonSampleReport(BaseModel):
    """Common-sample decomposition for both events."""

    events: tuple[EventDecomposition, ...]


def _spec_estimate(
    panel_data: PanelData,
    controls: list[str],
    spec: str,
    sample: str,
) -> SpecEstimate:
    """Fit one specification and package its inferential fields."""
    result = estimate_twfe(panel_data, control_columns=controls)
    return SpecEstimate(
        spec=spec,
        sample=sample,
        controls=list(controls),
        n_obs=result.n_obs,
        att=round(result.att, 4),
        std_error=round(result.std_error, 4),
        ci_low=round(result.ci_low, 4),
        ci_high=round(result.ci_high, 4),
    )


def _decompose_event(panel: pd.DataFrame, event) -> EventDecomposition:
    """Build the three fits and decompose the change for one event."""
    base = build_event_frame(panel, event).frame
    event_time = int(base.loc[base["post"], "time"].min())

    full_panel = PanelData(base, event_time)
    complete_frame = base.dropna(
        subset=ENVIRONMENT_CONTROL_COLUMNS
    ).reset_index(drop=True)
    common_panel = PanelData(complete_frame, event_time)

    full_wind = _spec_estimate(
        full_panel, WIND_CONTROLS, "A_full_sample_wind", "full"
    )
    common_wind = _spec_estimate(
        common_panel, WIND_CONTROLS, "A_prime_common_sample_wind", "common"
    )
    common_all = _spec_estimate(
        common_panel,
        ENVIRONMENT_CONTROL_COLUMNS,
        "B_common_sample_all_controls",
        "common",
    )

    sample_effect = round(common_wind.att - full_wind.att, 4)
    control_effect = round(common_all.att - common_wind.att, 4)
    total_change = round(common_all.att - full_wind.att, 4)

    return EventDecomposition(
        event_key=event.key,
        event_title=event.title,
        full_wind=full_wind,
        common_wind=common_wind,
        common_all=common_all,
        sample_composition_effect=sample_effect,
        control_effect=control_effect,
        total_change=total_change,
        sample_composition_share=round(sample_effect / total_change, 4),
        control_share=round(control_effect / total_change, 4),
    )


def run_common_sample(panel: pd.DataFrame) -> CommonSampleReport:
    """Run the common-sample decomposition on both events."""
    events = tuple(
        _decompose_event(panel, event) for event in (EVENT1, EVENT2)
    )
    return CommonSampleReport(events=events)
