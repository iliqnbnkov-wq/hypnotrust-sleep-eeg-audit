"""Versioned contracts for local Scientific Review clients."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict


CONTRACT = "ht-review-integration/1"
CapabilityState = Literal["supported", "partial", "unavailable", "not_implemented"]
ReviewState = Literal["unreviewed", "artifact", "expected_variation", "interesting", "further", "unresolved"]


class RecordingContext(TypedDict):
    schema: Literal["ht-review-integration/1"]
    recording: str
    participant: str
    night: int | None
    recording_sha256: str
    duration_s: float
    time_base: Literal["elapsed_seconds"]
    channels: list[dict]
    evidence_revisions: dict[str, str]


class WindowRequest(TypedDict):
    recording: str
    recording_sha256: str
    start: float
    end: float
    channel_indices: tuple[int, ...]
    max_points: NotRequired[int]


class SignalTrace(TypedDict):
    index: int
    label: str
    unit: str
    fs_hz: float
    sample_count: int
    valid_fraction: float
    elapsed_s: list[float]
    values: list[float | None]
    spectrum: dict | None


class WindowResponse(TypedDict):
    schema: Literal["ht-window/1"]
    recording: str
    recording_sha256: str
    start: float
    end: float
    time_base: Literal["elapsed_seconds"]
    channels: list[SignalTrace]


class EvidenceEntry(TypedDict):
    id: str
    recording: str
    participant: str
    channel: str
    channel_index: int
    start: float
    end: float
    category: str
    method: str
    value: float | None
    unit: str | None
    score: float | None
    threshold: dict
    reference: dict
    analysis: str
    source: str
    analysis_config: NotRequired[dict]
    support_ids: NotRequired[tuple[str, ...]]


class Priority(TypedDict):
    value: float
    level: Literal["high", "medium", "low"]
    components: dict[str, float | None]
    weights: dict[str, float]
    factors: dict[str, float]
    quality: Literal["clear", "flagged", "unassessed"]
    conflicting: bool
    policy: dict


class ConsolidatedEvent(TypedDict):
    id: str
    recording: str
    participant: str
    start: float
    end: float
    lane: str
    stage_context: str
    categories: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    source_revisions: tuple[str, ...]
    channel_indices: tuple[int, ...]
    channels: tuple[str, ...]
    grouping: dict
    oversized: bool
    evidence: list[EvidenceEntry]
    review_status: ReviewState
    priority: NotRequired[Priority]


class ReviewDecision(TypedDict):
    id: int
    source_group: str
    status: ReviewState
    notes: str
    correction: str
    created: str


class BudgetConfiguration(TypedDict):
    kind: Literal["count", "percent", "minutes", "all"]
    amount: float
    scope: Literal["recording", "participant", "cohort"]


class Capability(TypedDict):
    status: CapabilityState
    reasons: list[str]
    channels: list[int]
    evidence: dict


class CapabilityAssessment(TypedDict):
    schema: Literal["ht-capabilities/1"]
    recording: str
    checks: dict[str, Capability]


class ReportSelection(TypedDict):
    schema: Literal["ht-review-selection/1"]
    recording: str
    revisions: dict[str, str]
    grouping: dict
    priority: dict
    filters: dict
    budget: dict
    selected_ids: list[str]


class LabNavigation(TypedDict):
    recording: str
    start: float
    end: float
    channel_index: int | None


class ReviewError(TypedDict):
    code: str
    retryable: bool


class RespiratoryEvent(TypedDict):
    id: str
    source: Literal["expert_reference", "experimental_candidate"]
    recording: str
    start: float
    end: float
    event_label: str
    uncertainty: float | None
    source_revision: str
    methods: dict
    channel_indices: tuple[int, ...]


class RespiratoryEvidence(TypedDict):
    schema: Literal["ht-respiratory-evidence/1"]
    recording: str
    recording_sha256: str
    time_base: Literal["elapsed_seconds"]
    alignment_verified: bool
    alignment_provenance: dict
    available_channels: tuple[int, ...]
    reference_revision: str | None
    expert_events: list[RespiratoryEvent]
    candidate_events: list[RespiratoryEvent]


def recording_context(recording: dict, revisions: dict[str, str]) -> RecordingContext:
    return {"schema": CONTRACT, "recording": recording["id"], "participant": recording["participant"],
            "night": recording.get("night"), "recording_sha256": recording["digest"],
            "duration_s": recording["duration"], "time_base": "elapsed_seconds", "channels": recording["channels"],
            "evidence_revisions": revisions}
