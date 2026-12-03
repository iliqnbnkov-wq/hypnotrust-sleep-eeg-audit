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
from hypnotrust.studio.review_contracts import RecordingContext, ReportSelection, StageSeries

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


@dataclass(frozen=True)
class NativeTrace:
    time: np.ndarray
    values: np.ndarray
    fs: float
    unit: str
    native_unit: str


@dataclass(frozen=True)
class ReportSnapshot:
    context: RecordingContext
    selection: ReportSelection


class WorkstationReview:
    """Bind the frontend to one recording and its current backend revisions."""

    def __init__(self, registry: Registry, recording: dict):
        self.backend = ReviewBackend(registry)
        self.context = self.backend.context(recording["id"])
        self.synthetic = recording["dataset"] == "synthetic"

    def signals(self, start: float, end: float, channels: tuple[int, ...]) -> dict[int, NativeTrace]:
        if not channels:
            return {}
        response = self.backend.signal({
            "recording": self.context["recording"],
            "recording_sha256": self.context["recording_sha256"],
            "start": start,
            "end": min(end, self.context["duration_s"]),
            "channel_indices": channels,
            "sampling": "native",
        })
        return {
            trace["index"]: NativeTrace(
                np.asarray(trace["elapsed_s"], dtype=float), np.asarray(trace["values"], dtype=float),
                trace["fs_hz"], trace["unit"], trace["native_unit"],
            )
            for trace in response["channels"]
        }

    def stages(self) -> dict[str, StageSeries]:
        response = self.backend.hypnograms(self.context)
        return {
            series["source"]: series for series in (response["reference"], response["prediction"])
            if series is not None
        }

    def evidence(self, group: dict) -> dict:
        return {
            "id": group["id"], "recording": self.context["recording"], "start": group["start"], "end": group["end"],
            "channel_index": next((index for index in group["channel_indices"] if index >= 0), -1),
            "channel": ", ".join(group["channels"]) or "stage_window",
            "method": "review_lane_" + group["lane"], "source": group["grouping"]["revision"],
            "priority_score": group["priority"]["value"],
            "review_status": "review_state_" + group["review_status"],
            "group_review": True, "is_synthetic": self.synthetic,
            "evidence_revisions": dict(self.context["evidence_revisions"]),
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
