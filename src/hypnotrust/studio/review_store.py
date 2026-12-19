"""Pinned evidence projections and append-only group adjudication."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import json

from .cohort_analysis import QualityMask
from .datasets import check_scope, is_secondary
from .findings import REVIEW_KINDS, findings
from .registry import Registry, now
from .review_engine import GroupPolicy, REVIEW_STATES, consolidate, group_identifier, group_namespace
from .review_priority import PriorityPolicy, prioritize_group, ranking_key
from .sleep_edf import approved_night

_UNCHECKED_REVISION = object()


def check_review_recording(recording: dict):
    check_scope(recording["participant"], recording.get("source_key") or "",
                secondary=is_secondary(recording.get("dataset")))
    if recording["dataset"] == "sleep_edf" and not approved_night(recording):
        raise ValueError("outside_development")


def evidence_revisions(registry: Registry, recording: str) -> dict[str, str]:
    with registry.connect() as db:
        return _evidence_revisions(db, recording)


def _evidence_revisions(db, recording: str) -> dict[str, str]:
    return {r["kind"]: r["id"] for r in db.execute("""
        SELECT id,kind FROM (
            SELECT id,kind,ROW_NUMBER() OVER (PARTITION BY kind ORDER BY created DESC,id) AS pos
            FROM analyses WHERE recording=? AND status='complete'
            AND kind IN ('quality','deviations','staging','observations')
        ) WHERE pos=1 ORDER BY kind
    """, (recording,))}


def validate_evidence_revisions(registry: Registry, recording: str, revisions: dict[str, str]) -> None:
    if not set(revisions).issubset(REVIEW_KINDS):
        raise ValueError("review_invalid_revisions")
    if revisions:
        with registry.connect() as db:
            rows = db.execute("""
                SELECT kind,id FROM analyses WHERE recording=? AND status='complete'
                AND id IN (SELECT value FROM json_each(?))
            """, (recording, json.dumps(list(revisions.values()))))
            if {r["kind"]: r["id"] for r in rows} != revisions:
                raise ValueError("review_invalid_revisions")


def quality_context(registry: Registry, revision: str | None) -> QualityMask:
    if revision is None:
        return QualityMask(None, [])
    with registry.connect() as db:
        item = db.execute("""
            SELECT json_extract(settings,'$.channel_ids') AS channels,
                   COALESCE(json_extract(settings,'$.coverage.scan_start'),
                            json_extract(result,'$.scan_start')) AS start,
                   COALESCE(json_extract(settings,'$.coverage.scan_end'),
                            json_extract(result,'$.scan_end')) AS end
            FROM analyses WHERE id=? AND kind='quality' AND status='complete'
        """, (revision,)).fetchone()
        if not item or item["start"] is None or item["end"] is None or item["channels"] is None:
            return QualityMask(None, [])
    return QualityMask({"start": item["start"], "end": item["end"], "channels": json.loads(item["channels"])},
                       registry.events(revision))


def _epochs(registry, revision):
    if not revision:
        return {}
    with registry.connect() as db:
        row = db.execute("SELECT json_extract(result,'$.epochs') FROM analyses WHERE id=? AND kind='staging'",
                         (revision,)).fetchone()
    return {entry["start"]: entry for entry in json.loads(row[0])} if row and row[0] else {}


def _interval_quality(mask: QualityMask, index: int, start: float, end: float) -> str:
    state = mask.status(index, start, end)
    if state == "unassessed" and mask.coverage:
        left, right = max(start, mask.coverage["start"]), min(end, mask.coverage["end"])
        if left < right and mask.status(index, left, right) == "flagged":
            return "flagged"
    return state


def build_groups(registry: Registry, recording: dict, policy: GroupPolicy = GroupPolicy(),
                 revisions: dict[str, str] | None = None, *, detailed: bool = False) -> list[dict]:
    check_review_recording(recording)
    if revisions is None:
        revisions = evidence_revisions(registry, recording["id"])
    else:
        validate_evidence_revisions(registry, recording["id"], revisions)
    if not revisions:
        return []
    items = findings(registry, recording, revisions, include_config=detailed)
    predictions = _epochs(registry, revisions.get("staging"))
    channel_kinds = {(recording["id"], ch["index"]): ch["kind"] for ch in recording["channels"]}
    eeg = [index for (_, index), kind in channel_kinds.items() if kind == "EEG"]
    for row in items:
        if row["category"] == "stage_uncertainty" and (epoch := predictions.get(row["start"])):
            row.update(stage_context="model:" + epoch["stage"], entropy=epoch.get("entropy"), margin=epoch.get("margin"))
    groups = consolidate(items, policy, channel_kinds)
    mask = quality_context(registry, revisions.get("quality"))
    for group in groups:
        channels = [i for i in group["channel_indices"] if i >= 0]
        states = {_interval_quality(mask, index, group["start"], group["end"]) for index in channels or eeg}
        quality = "flagged" if "flagged" in states else "clear" if states == {"clear"} else "unassessed"
        group.update(quality=quality, quality_revision=revisions.get("quality"),
                     eeg_comparable=bool(channels) and all(i in eeg for i in channels))
    return groups


def evidence_detail(registry: Registry, recording: dict, group: dict) -> list[dict]:
    check_review_recording(recording)
    if (group["recording"], group["participant"]) != (recording["id"], recording["participant"]):
        raise ValueError("review_invalid_snapshot")
    pinned = {row["source"]: row["analysis"] for row in group["evidence"] if row["source"] in REVIEW_KINDS}
    validate_evidence_revisions(registry, recording["id"], pinned)
    rows = findings(registry, recording, pinned, event_ids=group["evidence_ids"])
    if tuple(sorted(row["id"] for row in rows)) != group["evidence_ids"]:
        raise ValueError("review_invalid_snapshot")
    return rows


CORRECTABLE_STAGES = ("Wake", "N1", "N2", "N3", "REM")


def save_group_review(registry: Registry, group: dict, status: str, notes: str = "", correction: str = "", *,
                      expected_revision=_UNCHECKED_REVISION,
                      expected_evidence: dict[str, str] | None = None,
                      corrected_stage: str | None = None) -> int:
    """Append one decision. ``corrected_stage`` is the expert's stage for a stage-uncertainty group."""
    if status not in REVIEW_STATES or len(notes) > 4000 or len(correction) > 4000:
        raise ValueError("invalid_review")
    if corrected_stage is not None and (corrected_stage not in CORRECTABLE_STAGES
                                        or "stage_uncertainty" not in group.get("categories", ())):
        raise ValueError("invalid_stage_correction")
    check_scope(notes, correction)
    check_scope(group["participant"], secondary=is_secondary(registry.recording(group["recording"])["dataset"]))
    snapshot = {key: group[key] for key in ("id", "recording", "participant", "start", "end", "evidence_ids",
                                           "source_revisions", "grouping", "lane", "categories", "channels")}
    ids = tuple(group["evidence_ids"])
    definition = asdict(GroupPolicy(**group["grouping"]))
    if (not ids or ids != tuple(sorted(set(ids))) or group["id"] !=
            group_identifier(group_namespace(definition), group["participant"], group["recording"], ids)):
        raise ValueError("review_invalid_snapshot")
    payload = json.dumps(snapshot, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with registry.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if expected_evidence is not None and _evidence_revisions(db, group["recording"]) != expected_evidence:
            raise ValueError("review_context_stale")
        stored = db.execute("""
            SELECT r.participant FROM recordings r WHERE r.id=?
        """, (group["recording"],)).fetchone()
        if not stored or stored["participant"] != group["participant"]:
            raise ValueError("review_invalid_snapshot")
        matched = db.execute("""
            SELECT e.start,e.end,e.analysis FROM events e JOIN analyses a ON a.id=e.analysis
            WHERE a.recording=? AND a.status='complete' AND e.id IN (SELECT value FROM json_each(?))
        """, (group["recording"], json.dumps(ids))).fetchall()
        if (len(matched) != len(ids) or set(group["source_revisions"]) != {r["analysis"] for r in matched}
                or group["start"] != min(r["start"] for r in matched)
                or group["end"] != max(r["end"] for r in matched)):
            raise ValueError("review_invalid_snapshot")
        db.execute("INSERT OR IGNORE INTO review_groups VALUES (?,?,?)", (group["id"], group["recording"], payload))
        old = db.execute("SELECT snapshot FROM review_groups WHERE id=?", (group["id"],)).fetchone()[0]
        if old != payload:
            raise ValueError("review_invalid_snapshot")
        if expected_revision is not _UNCHECKED_REVISION:
            current = db.execute("SELECT MAX(id) FROM group_reviews WHERE source_group=?",
                                 (group["id"],)).fetchone()[0]
            if current != expected_revision:
                raise ValueError("review_conflict")
        result = db.execute("INSERT INTO group_reviews(source_group,status,notes,correction,created) VALUES (?,?,?,?,?)",
                            (group["id"], status, notes.strip(), correction.strip(), now()))
        if corrected_stage is not None:
            db.execute("INSERT INTO stage_corrections(review,stage) VALUES (?,?)", (result.lastrowid, corrected_stage))
        return result.lastrowid


def group_history(registry: Registry, group_id: str) -> list[dict]:
    with registry.connect() as db:
        return [dict(row) for row in db.execute("""
            SELECT r.*,c.stage AS corrected_stage FROM group_reviews r
            LEFT JOIN stage_corrections c ON c.review=r.id
            WHERE r.source_group=? ORDER BY r.id DESC""", (group_id,))]


def saved_group_reviews(registry: Registry, record_id: str) -> dict[str, dict]:
    with registry.connect() as db:
        rows = db.execute("""
            SELECT g.id,g.snapshot,r.id AS revision,r.status,r.notes,r.correction,r.created,
                   c.stage AS corrected_stage
            FROM review_groups g JOIN group_reviews r
            ON r.id=(SELECT MAX(id) FROM group_reviews WHERE source_group=g.id)
            LEFT JOIN stage_corrections c ON c.review=r.id
            WHERE g.recording=? ORDER BY r.id DESC
        """, (record_id,))
        return {r["id"]: dict(r) | {"snapshot": json.loads(r["snapshot"])} for r in rows}


def review_mapping(groups: list[dict], history: dict[str, dict]) -> dict[str, list[dict]]:
    by_evidence = defaultdict(set)
    for identifier, prior in history.items():
        by_participant = prior["snapshot"]["participant"], prior["snapshot"]["recording"]
        for evidence_id in prior["snapshot"]["evidence_ids"]:
            by_evidence[(*by_participant, evidence_id)].add(identifier)
    result = {}
    for group in groups:
        current = set(group["evidence_ids"])
        identity = group["participant"], group["recording"]
        related = set().union(*(by_evidence.get((*identity, identifier), set()) for identifier in current))
        related.discard(group["id"])
        if related:
            mappings = []
            for prior in sorted(related):
                old = set(history[prior]["snapshot"]["evidence_ids"])
                mappings.append({"id": prior, "status": history[prior]["status"],
                                 "created": history[prior]["created"], "shared_count": len(current & old),
                                 "mapping": "review_exact_membership" if current == old else "review_ambiguous"})
            result[group["id"]] = mappings
    return result


def ranked_groups(groups: list[dict], history: dict[str, dict], policy: PriorityPolicy = PriorityPolicy()) -> list[dict]:
    definition = asdict(policy)
    ranked = []
    for group in groups:
        review = history.get(group["id"], {})
        if (not review and group.get("review_status") == "unreviewed"
                and group.get("priority", {}).get("policy") == definition):
            ranked.append(group)
            continue
        human = {k: v for k, v in review.items() if k != "snapshot"} or None
        ranked.append(prioritize_group(group | {"review_status": review.get("status", "unreviewed"),
                                                "human_review": human}, policy))
    return sorted(ranked, key=ranking_key)
