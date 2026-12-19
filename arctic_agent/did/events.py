"""Configuration of the two quasi-experimental events.

The two-event design is the backbone of the causal validation strategy. Event 1
(IMO 2020) is a clean, mandatory, global, no-exemption shock used for
calibration; Event 2 (the 2024 Arctic HFO ban) is a regional shock with
exemptions and delayed compliance, used for zero-shot external validation.

The ``cutoff_year`` is the hard information boundary fed to the RAG and the
agent: at a given event, the agent may only use information publicly knowable
by the end of that year.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EventConfig:
    """Static metadata describing one policy event."""

    key: str
    title: str
    event_date: str        # Entry into force (the treatment date).
    adoption_date: str     # Public adoption; drives the RAG known-year.
    cutoff_year: int       # Agent information boundary.
    is_regional: bool      # Regional policy has a geographic control group.
    has_exemptions: bool
    delayed_compliance: bool

    @property
    def event_year(self) -> int:
        return int(self.event_date[:4])


# Event 1: global 0.50% sulfur cap. Clean, mandatory, worldwide, no exemption.
# Because it is global, identification relies on exposure intensity rather than
# a geographic control group (handled as a continuous-treatment panel).
EVENT1 = EventConfig(
    key="imo2020",
    title="IMO 2020 global sulfur cap",
    event_date="2020-01-01",
    adoption_date="2016-10-28",
    cutoff_year=2019,
    is_regional=False,
    has_exemptions=False,
    delayed_compliance=False,
)

# Event 2: Arctic heavy fuel oil ban. Regional, with exemptions and a subset of
# vessels allowed to delay compliance until 2029, so treatment is not a hard,
# uniformly timed natural experiment.
EVENT2 = EventConfig(
    key="hfo2024",
    title="Arctic HFO ban",
    event_date="2024-07-01",
    adoption_date="2021-11-22",
    cutoff_year=2023,
    is_regional=True,
    has_exemptions=True,
    delayed_compliance=True,
)

EVENTS = (EVENT1, EVENT2)
