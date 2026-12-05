"""Versioned contracts for local Scientific Review clients."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Literal, NotRequired, TypedDict


CONTRACT = "ht-review-integration/1"
CapabilityState = Literal["supported", "partial", "unavailable", "not_implemented"]
ReviewState = Literal["unreviewed", "artifact", "expected_variation", "interesting", "further", "unresolved"]
SignalSampling = Literal["display", "native"]
ReportFormat = Literal["html", "pdf", "csv", "json"]


class ChannelContext(TypedDict):
    index: int
    label: str
    kind: str
    fs: float
    unit: str


class RecordingContext(TypedDict):
    schema: Literal["ht-review-integration/1"]
    recording: str
    participant: str
    night: int | None
    recording_sha256: str
    duration_s: float
    time_base: Literal["elapsed_seconds"]
    channels: list[ChannelContext]
    evidence_revisions: dict[str, str]
    analysis_revisions: NotRequired[dict[str, str]]
    annotation_revision: NotRequired[str | None]


class WindowRequest(TypedDict):
    recording: str
    recording_sha256: str
    start: float
    end: float
    channel_indices: tuple[int, ...]
    max_points: NotRequired[int]
    sampling: NotRequired[SignalSampling]


class WindowSpectrum(TypedDict):
    frequency_hz: list[float]
    power_uv2_per_hz: list[float]
    delta_uv2: float | None
    method: Literal["welch_native_review"]
    density_unit: Literal["µV²/Hz"]
    delta_unit: Literal["µV²"]
    delta_band_hz: tuple[float, float]


class SignalTrace(TypedDict):
    index: int
    label: str
    unit: str
    native_unit: str
    fs_hz: float
    sample_count: int
    valid_fraction: float | None
    elapsed_s: list[float]
    values: list[float | None]
    spectrum: WindowSpectrum | None


class WindowResponse(TypedDict):
    schema: Literal["ht-window/1"]
    recording: str
    recording_sha256: str
    start: float
    end: float
    time_base: Literal["elapsed_seconds"]
    sampling: SignalSampling
    channels: list[SignalTrace]


class StageEpoch(TypedDict):
    start: float
    stage: str
    confidence: NotRequired[float | None]
    entropy: NotRequired[float | None]
    margin: NotRequired[float | None]
    review: NotRequired[bool]


class StageSeries(TypedDict):
    source: Literal["annotated", "predicted"]
    epochs: list[StageEpoch]
    provenance: dict


class Hypnograms(TypedDict):
    schema: Literal["ht-hypnograms/1"]
    recording: str
    recording_sha256: str
    start: float
    end: float
    epoch_s: Literal[30]
    time_base: Literal["elapsed_seconds"]
    reference: StageSeries | None
    prediction: StageSeries | None


class SpectralSummary(TypedDict):
    schema: Literal["ht-spectral-summary/1"]
    source: Literal["measured"]
    recording: str
    recording_sha256: str
    analysis_revision: str
    created: str
    settings: dict
    result: dict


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


@dataclass(frozen=True, slots=True)
class ReportSnapshot:
    """A captured report whose renderers need no further registry reads."""

    _context: str
    _selection: str
    _prepared: str

    @classmethod
    def capture(cls, context: RecordingContext, selection: ReportSelection | None, prepared: dict) -> ReportSnapshot:
        return cls(
            json.dumps(context, ensure_ascii=False, allow_nan=False),
            json.dumps(selection, ensure_ascii=False, allow_nan=False),
            json.dumps(prepared, ensure_ascii=False, allow_nan=False),
        )

    @property
    def context(self) -> RecordingContext:
        return json.loads(self._context)

    @property
    def selection(self) -> ReportSelection | None:
        return json.loads(self._selection)

    def prepare(self, context: RecordingContext) -> dict:
        if context != self.context:
            raise ValueError("report_snapshot_context_mismatch")
        return json.loads(self._prepared)


class ReviewQueue(TypedDict):
    schema: Literal["ht-review-queue/1"]
    selection: ReportSelection
    groups: list[dict]
    offset: int
    limit: int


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
