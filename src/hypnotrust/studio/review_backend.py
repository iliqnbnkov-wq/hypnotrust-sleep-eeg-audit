"""Local, versioned data access for the scientific workstation clients."""

from __future__ import annotations

from dataclasses import asdict
import json

from .findings import REVIEW_KINDS
from .registry import Registry, now
from .report import build_report, render_report, with_report_provenance
from .review_budget import ReviewBudget, select_budget
from .review_contracts import (
    CONTRACT, Hypnograms, RecordingContext, ReportFormat, ReportSelection, ReportSnapshot, ReviewQueue, ReviewState,
    SpectralSummary, StageSeries, WindowRequest, WindowResponse, recording_context,
)
from .review_engine import LANES, GroupPolicy
from .review_priority import PriorityPolicy
from .review_signals import verified_review_source, window_response
from .review_store import (
    build_groups, check_review_recording, evidence_detail, group_history, ranked_groups, save_group_review,
    saved_group_reviews,
)
from .signal_io import annotated_epochs, open_edf
from .sleep import EPOCH_S


class ReviewBackend:
    def __init__(self, registry: Registry):
        self.registry = registry

    def _recording(self, identifier: str) -> dict:
        recording = self.registry.recording(identifier)
        check_review_recording(recording)
        return recording

    def _bound_recording(self, context: RecordingContext) -> dict:
        if context["schema"] != CONTRACT:
            raise ValueError("review_invalid_context")
        record = self._recording(context["recording"])
        if (context["recording_sha256"], context["participant"]) != (record["digest"], record["participant"]):
            raise ValueError("review_invalid_context")
        return record

    def context(self, identifier: str) -> RecordingContext:
        record = self._recording(identifier)
        with self.registry.connect() as db:
            db.execute("BEGIN")
            analyses = {row["kind"]: row["id"] for row in db.execute("""
                SELECT id,kind FROM (
                    SELECT id,kind,ROW_NUMBER() OVER (PARTITION BY kind ORDER BY created DESC,id DESC) pos
                    FROM analyses WHERE recording=? AND status='complete'
                ) WHERE pos=1
            """, (identifier,))}
            annotation = db.execute("SELECT id FROM annotations WHERE recording=? ORDER BY created DESC,id DESC LIMIT 1",
                                    (identifier,)).fetchone()
        evidence = {k: v for k, v in analyses.items() if k in REVIEW_KINDS}
        return recording_context(record, evidence) | {
            "analysis_revisions": analyses, "annotation_revision": annotation["id"] if annotation else None,
        }

    def signal(self, request: WindowRequest) -> WindowResponse:
        record = self._recording(request["recording"])
        if request["recording_sha256"] != record["digest"]:
            raise ValueError("review_invalid_context")
        return window_response(self.registry, record, request["start"], request["end"], request["channel_indices"],
                               max_points=request.get("max_points", 1200), sampling=request.get("sampling", "display"))

    def _reference(self, record, annotation, start, end) -> StageSeries | None:
        if annotation is None:
            edf = open_edf(verified_review_source(self.registry, record))
            epochs = annotated_epochs(edf)
            if not epochs:
                return None
            return {"source": "annotated", "provenance": {"origin": "annotations_embedded", "sha256": record["digest"]},
                    "epochs": [row for row in epochs if row["start"] < end and row["start"] + EPOCH_S > start]}
        with self.registry.connect() as db:
            entry = db.execute("SELECT id,digest,created FROM annotations WHERE id=? AND recording=?",
                               (annotation, record["id"])).fetchone()
            if entry is None:
                raise ValueError("review_invalid_revisions")
            epochs = [json.loads(row[0]) for row in db.execute("""
                SELECT e.value FROM annotations a, json_each(a.epochs) e
                WHERE a.id=? AND a.recording=?
                AND json_extract(e.value,'$.start') < ? AND json_extract(e.value,'$.start') + ? > ?
                ORDER BY CAST(e.key AS INTEGER)
            """, (annotation, record["id"], end, EPOCH_S, start))]
        return {"source": "annotated", "epochs": epochs, "provenance": {"origin": "annotations_companion",
                "revision": entry["id"], "sha256": entry["digest"], "created": entry["created"]}}

    def _prediction(self, record, revision, start, end) -> StageSeries | None:
        if revision is None:
            return None
        with self.registry.connect() as db:
            entry = db.execute("""
                SELECT created,json_extract(result,'$.provenance') provenance,
                    json_extract(result,'$.model') model,json_extract(result,'$.policy') policy,
                    json_extract(result,'$.model_artifacts') artifacts,
                    json_extract(result,'$.v3_input') v3_input
                FROM analyses
                WHERE id=? AND recording=? AND kind='staging' AND status='complete'
            """, (revision, record["id"])).fetchone()
            if entry is None:
                raise ValueError("review_invalid_revisions")
            epochs = [json.loads(row[0]) for row in db.execute("""
                SELECT e.value FROM analyses a, json_each(a.result,'$.epochs') e
                WHERE a.id=? AND a.recording=? AND a.kind='staging' AND a.status='complete'
                AND json_extract(e.value,'$.start') < ? AND json_extract(e.value,'$.start') + ? > ?
                ORDER BY CAST(e.key AS INTEGER)
            """, (revision, record["id"], end, EPOCH_S, start))]
        details = json.loads(entry["provenance"]) if entry["provenance"] else {}
        if entry["model"] is not None:
            details["model"] = entry["model"]
        if entry["policy"] is not None:
            details["policy"] = entry["policy"]
        if entry["artifacts"] is not None:
            details["model_artifacts"] = json.loads(entry["artifacts"])
        if entry["v3_input"] is not None:  # which segment the Temporal V3 research model staged
            details["v3_input"] = json.loads(entry["v3_input"])
        return {"source": "predicted", "epochs": epochs, "provenance": details | {
                "origin": "saved_staging", "revision": revision, "created": entry["created"]}}

    def hypnograms(self, context: RecordingContext, start: float = 0.0, end: float | None = None) -> Hypnograms:
        record = self._bound_recording(context)
        end = record["duration"] if end is None else end
        if not 0 <= start < end <= record["duration"]:
            raise ValueError("invalid_window")
        reference = self._reference(record, context.get("annotation_revision"), start, end)
        prediction = self._prediction(record, context["evidence_revisions"].get("staging"), start, end)
        return {"schema": "ht-hypnograms/1", "recording": record["id"], "recording_sha256": record["digest"],
                "start": start, "end": end, "epoch_s": EPOCH_S, "time_base": "elapsed_seconds",
                "reference": reference, "prediction": prediction}

    def spectral_summary(self, context: RecordingContext) -> SpectralSummary | None:
        record = self._bound_recording(context)
        revision = context.get("analysis_revisions", {}).get("spectral")
        if revision is None:
            return None
        with self.registry.connect() as db:
            entry = db.execute("""
                SELECT settings,result,created FROM analyses
                WHERE id=? AND recording=? AND kind='spectral' AND status='complete'
            """, (revision, record["id"])).fetchone()
        if entry is None:
            raise ValueError("review_invalid_revisions")
        return {"schema": "ht-spectral-summary/1", "source": "measured", "recording": record["id"],
                "recording_sha256": record["digest"], "analysis_revision": revision, "created": entry["created"],
                "settings": json.loads(entry["settings"]), "result": json.loads(entry["result"])}

    def queue(self, context: RecordingContext, budget: ReviewBudget = ReviewBudget(), *,
              grouping: GroupPolicy = GroupPolicy(), priority: PriorityPolicy = PriorityPolicy(),
              lane: str | None = None, offset: int = 0, limit: int = 25) -> ReviewQueue:
        if budget.scope != "recording" or lane is not None and lane not in LANES.values():
            raise ValueError("review_invalid_scope")
        if not isinstance(offset, int) or not isinstance(limit, int) or offset < 0 or not 1 <= limit <= 100:
            raise ValueError("review_invalid_page")
        record = self._bound_recording(context)
        revisions = context["evidence_revisions"]
        groups = build_groups(self.registry, record, grouping, revisions)
        if lane is not None:
            groups = [group for group in groups if group["lane"] == lane]
        groups = ranked_groups(groups, saved_group_reviews(self.registry, record["id"]), priority)
        chosen, summary = select_budget(groups, budget)
        selection = {"schema": "ht-review-selection/1", "recording": record["id"], "revisions": revisions,
                     "grouping": asdict(grouping), "priority": asdict(priority), "filters": {"lane": lane},
                     "budget": summary, "selected_ids": [group["id"] for group in chosen]}
        page = [{k: v for k, v in group.items() if k != "evidence"} for group in chosen[offset:offset + limit]]
        return {"schema": "ht-review-queue/1", "selection": selection, "groups": page, "offset": offset, "limit": limit}

    def _group(self, record, revisions, identifier, grouping):
        for group in build_groups(self.registry, record, grouping, revisions):
            if group["id"] == identifier:
                return group
        raise ValueError("review_invalid_snapshot")

    def group(self, context: RecordingContext, identifier: str, *, grouping: GroupPolicy = GroupPolicy(),
              priority: PriorityPolicy = PriorityPolicy()) -> dict:
        record = self._bound_recording(context)
        group = self._group(record, context["evidence_revisions"], identifier, grouping)
        history = group_history(self.registry, identifier)
        latest = {identifier: history[0] | {"revision": history[0]["id"]}} if history else {}
        ranked = ranked_groups([group], latest, priority)[0]
        return {"group": ranked | {"evidence": evidence_detail(self.registry, record, group)}, "history": history}

    def decide(self, context: RecordingContext, identifier: str, status: ReviewState, *, expected_revision: int | None,
               notes: str = "", correction: str = "", grouping: GroupPolicy = GroupPolicy(),
               require_current_evidence: bool = False, corrected_stage: str | None = None) -> int:
        record = self._bound_recording(context)
        group = self._group(record, context["evidence_revisions"], identifier, grouping)
        expected_evidence = context["evidence_revisions"] if require_current_evidence else None
        return save_group_review(self.registry, group, status, notes, correction, expected_revision=expected_revision,
                                 expected_evidence=expected_evidence, corrected_stage=corrected_stage)

    def prepare_report(self, context: RecordingContext, *, selection: ReportSelection | None = None,
                       snapshot: ReportSnapshot | None = None) -> dict:
        """Read the current review, or restore a captured report at its pinned context."""
        if snapshot is not None:
            if selection is not None:
                raise ValueError("report_snapshot_context_mismatch")
            return snapshot.prepare(context)
        record = self._bound_recording(context)
        if self.context(record["id"]) != context:
            raise ValueError("review_context_stale")
        reference_issue = None
        try:
            reference = self._reference(record, context.get("annotation_revision"), 0.0, record["duration"])
        except (ValueError, OSError) as error:
            reference_issue = str(error) if isinstance(error, ValueError) else "review_source_unverified"
            if reference_issue not in {"recording_missing", "review_source_unverified", "corrupt_edf",
                                       "discontinuous_edf"}:
                raise
            reference = None
        result = build_report(self.registry, record, reference, review_selection=selection,
                              reference_issue=reference_issue)
        if self.context(record["id"]) != context:
            raise ValueError("review_context_stale")
        return result

    def capture_report(self, context: RecordingContext, *, selection: ReportSelection | None = None) -> ReportSnapshot:
        """Freeze the resolved evidence, decisions and derived metrics at capture."""
        prepared = self.prepare_report(context, selection=selection)
        frozen = with_report_provenance(prepared, captured_at=now())
        return ReportSnapshot.capture(context, selection, frozen)

    def report(self, context: RecordingContext, format: ReportFormat, language: str, *,
               selection: ReportSelection | None = None, snapshot: ReportSnapshot | None = None,
               reproducible_pdf: bool = False, expected_report_id: str | None = None) -> bytes:
        prepared = self.prepare_report(context, selection=selection, snapshot=snapshot)
        return render_report(prepared, format, language, reproducible_pdf=reproducible_pdf,
                             expected_report_id=expected_report_id)
