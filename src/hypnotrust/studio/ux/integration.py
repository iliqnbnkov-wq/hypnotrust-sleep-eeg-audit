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
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.review_contracts import (
    Hypnograms, RecordingContext, ReportFormat, ReportSelection, ReviewQueue, ReviewState, SignalSampling,
    WindowResponse,
)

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


@dataclass(frozen=True)
class NativeTrace:
    time: np.ndarray
    values: np.ndarray
    fs: float
    unit: str


@dataclass(frozen=True)
class WorkstationReview:
    backend: ReviewBackend
    context: RecordingContext

    @classmethod
    def capture(cls, registry: Registry, recording_id: str) -> "WorkstationReview":
        backend = ReviewBackend(registry)
        return cls(backend, backend.context(recording_id))

    def signal(self, window: TimeWindow, indices: tuple[int, ...], *,
               sampling: SignalSampling = "native") -> WindowResponse:
        return self.backend.signal({
            "recording": self.context["recording"],
            "recording_sha256": self.context["recording_sha256"],
            "start": window.start,
            "end": min(window.end, self.context["duration_s"]),
            "channel_indices": indices,
            "sampling": sampling,
        })

    def native_trace(self, window: TimeWindow, index: int) -> NativeTrace:
        trace = self.signal(window, (index,))["channels"][0]
        if not trace["sample_count"]:
            raise ValueError("no_measurable")
        return NativeTrace(np.asarray(trace["elapsed_s"], dtype=float), np.asarray(trace["values"], dtype=float),
                           trace["fs_hz"], trace["unit"])

    def hypnograms(self, window: TimeWindow | None = None) -> Hypnograms:
        if window is None:
            return self.backend.hypnograms(self.context)
        return self.backend.hypnograms(self.context, window.start, min(window.end, self.context["duration_s"]))

    def queue(self, budget: ReviewBudget, *, lane: str | None = None, offset: int = 0, limit: int = 25) -> ReviewQueue:
        return self.backend.queue(self.context, budget, lane=lane, offset=offset, limit=limit)

    def group(self, identifier: str) -> dict:
        return self.backend.group(self.context, identifier)

    def decide(self, identifier: str, status: ReviewState, *, expected_revision: int | None,
               notes: str, correction: str) -> int:
        return self.backend.decide(self.context, identifier, status, expected_revision=expected_revision,
                                   notes=notes, correction=correction)

    def report(self, format: ReportFormat, language: str, *, selection: ReportSelection | None = None) -> bytes:
        return self.backend.report(self.context, format, language, selection=selection)


def group_finding(group: dict) -> dict:
    """Present a review group without assigning it a synthetic physical measurement."""
    indices = [index for index in group["channel_indices"] if index >= 0]
    levels = {"high": "priority_high", "medium": "review", "low": "informational"}
    return {key: group[key] for key in ("id", "recording", "start", "end", "categories", "review_status")} | {
        "review_group": True,
        "category": group["categories"][0],
        "method": "finding_group",
        "source": "ux_consolidated_groups",
        "channel_index": indices[0] if indices else -1,
        "channel": ", ".join(group["channels"]),
        "value": None,
        "priority": levels[group["priority"]["level"]],
        "score": group["priority"]["value"],
    }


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
