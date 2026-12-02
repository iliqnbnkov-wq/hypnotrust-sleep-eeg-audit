"""Frontend interfaces for review and respiratory presentation.

Times use seconds relative to the owning recording (or to a standalone fixture).
References, experimental candidates and technical intervals carry distinct provenance.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

import numpy as np

from hypnotrust.studio.findings import findings as collect_findings
from hypnotrust.studio.registry import Registry

from .fixtures import synthetic_respiratory_fixture
from .timeline import TimeWindow


class ReviewSource(Protocol):
    def findings(self, recording: dict) -> list[dict]: ...
    def events(self, recording_id: str, start: float, end: float) -> list[dict]: ...
    def save(self, event_id: str, status: str, notes: str) -> None: ...


@dataclass(frozen=True)
class RegistryReview:
    registry: Registry

    def findings(self, recording: dict) -> list[dict]:
        return collect_findings(self.registry, recording)

    def events(self, recording_id: str, start: float, end: float) -> list[dict]:
        return self.registry.window_events(recording_id, start, end)

    def save(self, event_id: str, status: str, notes: str) -> None:
        self.registry.review(event_id, status, notes)


def event_evidence(recording: dict, event: dict) -> dict:
    by_index = {channel["index"]: channel["label"] for channel in recording["channels"]}
    return event | {
        "recording": recording["id"],
        "channel_index": event["channel"],
        "channel": by_index.get(event["channel"], "stage_window"),
        "source": event["kind"],
    }


class RespiratorySignal(TypedDict):
    label: str
    kind: str
    unit: str
    fs: float
    time: np.ndarray
    values: np.ndarray


class RespiratoryEvent(TypedDict):
    id: str
    start: float
    end: float
    duration_s: float
    channel: str
    event_type: str
    origin: str
    desaturation_pct: float | None
    review_status: str
    limitations: str


class TechnicalInterval(TypedDict):
    start: float
    end: float
    channel: str


class RespiratoryView(TypedDict):
    signals: Sequence[RespiratorySignal]
    expert_events: Sequence[RespiratoryEvent]
    candidate_events: Sequence[RespiratoryEvent]
    technical_intervals: Sequence[TechnicalInterval]
    is_synthetic: bool


class RespiratorySource(Protocol):
    def read(self, window: TimeWindow) -> RespiratoryView: ...


class SyntheticRespiratorySource:
    def read(self, window: TimeWindow) -> RespiratoryView:
        return synthetic_respiratory_fixture(window.start, window.span)
