"""Local persistent recording and review services with a private raw file store."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from uuid import UUID, uuid4, uuid5

from .datasets import (
    CHANNEL_KINDS, SECONDARY_COHORT, V3_SECONDARY_PARTICIPANTS, check_identifier, check_scope, check_upload,
    is_secondary, validate_mapping,
)
from .scientific_integrity import analysis_coverage, fitting_membership
from .signal_io import companion_epochs, inspect_edf
from .sleep_edf import COHORT, NIGHTS_BY_KEY, Night

MAX_UPLOAD = 512 * 1024 * 1024
MAX_ANNOTATIONS = 8 * 1024 * 1024
REVIEW_STATES = ("unreviewed", "reviewed", "artifact", "variation", "expert")
ANALYSIS_KINDS = ("spectral", "staging", "quality", "deviations", "transitions", "observations")
RECORDING_QUERY = (
    "SELECT r.*, p.cohort, s.source_key, s.night FROM recordings r "
    "JOIN participants p ON p.id=r.participant LEFT JOIN development_sources s ON s.recording=r.id"
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
    id TEXT PRIMARY KEY, cohort TEXT NOT NULL, notes TEXT NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY,
    participant TEXT NOT NULL REFERENCES participants(id),
    dataset TEXT NOT NULL, digest TEXT NOT NULL UNIQUE,
    duration REAL NOT NULL, channels TEXT NOT NULL,
    notes TEXT NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS development_sources (
    recording TEXT PRIMARY KEY REFERENCES recordings(id) ON DELETE CASCADE,
    source_key TEXT NOT NULL UNIQUE,
    night INTEGER NOT NULL CHECK(night IN (1, 2))
);
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    recording TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, status TEXT NOT NULL, settings TEXT NOT NULL,
    result TEXT NOT NULL, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS recent_analyses ON analyses(recording, kind, created DESC);
CREATE TABLE IF NOT EXISTS annotations (
    id TEXT PRIMARY KEY,
    recording TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    digest TEXT NOT NULL, epochs TEXT NOT NULL, created TEXT NOT NULL,
    UNIQUE(recording, digest)
);
CREATE INDEX IF NOT EXISTS recent_annotations ON annotations(recording, created DESC);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    analysis TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    channel INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL, method TEXT NOT NULL,
    value REAL, threshold TEXT NOT NULL, severity TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS analysis_events ON events(analysis, start);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY,
    event TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    status TEXT NOT NULL, notes TEXT NOT NULL, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS event_reviews ON reviews(event, id DESC);
CREATE TABLE IF NOT EXISTS review_groups (
    id TEXT PRIMARY KEY, recording TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    snapshot TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS review_groups_recording ON review_groups(recording);
CREATE TABLE IF NOT EXISTS group_reviews (
    id INTEGER PRIMARY KEY,
    source_group TEXT NOT NULL REFERENCES review_groups(id) ON DELETE CASCADE,
    status TEXT NOT NULL, notes TEXT NOT NULL, correction TEXT NOT NULL, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS group_reviews_latest ON group_reviews(source_group,id DESC);
CREATE TABLE IF NOT EXISTS stage_corrections (
    review INTEGER PRIMARY KEY REFERENCES group_reviews(id) ON DELETE CASCADE,
    stage TEXT NOT NULL CHECK (stage IN ('Wake','N1','N2','N3','REM'))
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _recording_row(row: sqlite3.Row) -> dict:
    try:
        channels = json.loads(row["channels"])
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_recording_metadata") from error
    duration = row["duration"]
    if type(duration) not in (int, float) or not 0 < duration < float("inf") or not isinstance(channels, list):
        raise ValueError("invalid_recording_metadata")
    if not channels or any(
        not isinstance(channel, dict) or type(channel.get("index")) is not int or channel["index"] != index
        or type(channel.get("fs")) not in (int, float) or not 0 < channel["fs"] < float("inf")
        or channel.get("kind") not in CHANNEL_KINDS
        or not isinstance(channel.get("label"), str) or not isinstance(channel.get("unit"), str)
        for index, channel in enumerate(channels)
    ):
        raise ValueError("invalid_recording_metadata")
    return dict(row) | {"channels": channels}


def default_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
    return Path(os.environ.get("HYPNOTRUST_STUDIO_DATA") or base / "HypnoTrust" / "ResearchStudio")


class Registry:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        if any((folder / ".git").exists() for folder in (self.root, *self.root.parents)):
            raise ValueError("registry_inside_git")
        self.raw = (self.root / "recordings").resolve()
        if self.raw.parent != self.root:
            raise ValueError("registry_storage")
        self.raw.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "studio.sqlite3"
        if self.database.is_symlink():
            raise ValueError("registry_storage")
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=8)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, participant: str, cohort: str = "", notes: str = "") -> str:
        # SC410–SC419 may be registered only in the external cohort (the labelled V3 secondary set).
        secondary = (participant.strip().upper() in V3_SECONDARY_PARTICIPANTS
                     and cohort.strip() == SECONDARY_COHORT)
        identifier = check_identifier(participant, secondary=secondary)
        check_scope(cohort, notes)
        with self.connect() as db:
            try:
                db.execute("INSERT INTO participants VALUES (?, ?, ?, ?)",
                           (identifier, cohort.strip(), notes.strip(), now()))
            except sqlite3.IntegrityError as error:
                raise ValueError("duplicate_participant") from error
        return identifier

    def participants(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM participants ORDER BY id")]

    def _raw_path(self, identifier: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("unknown_recording")
        path = self.raw / (identifier + ".edf")
        if path.is_symlink():
            raise ValueError("registry_storage")
        return path

    def raw_path(self, identifier: str) -> Path:
        path = self._raw_path(identifier)
        if not path.is_file():
            raise ValueError("recording_missing")
        return path

    @contextmanager
    def _staged_edf(self, source: BinaryIO, limit: int):
        temp = None
        try:
            digest = sha256()
            with NamedTemporaryFile(dir=self.raw, suffix=".edf", delete=False) as staged:
                temp = Path(staged.name)
                size = 0
                while data := source.read(1024 * 1024):
                    size += len(data)
                    if size > limit:
                        raise ValueError("upload_too_large")
                    digest.update(data)
                    staged.write(data)
            yield temp, digest.hexdigest()
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def import_recording(self, participant: str, name: str, source: BinaryIO,
                         dataset: str, notes: str = "", *, night: Night | None = None) -> str:
        check_upload(name, dataset, participant)
        check_scope(notes)
        if dataset == "sleep_edf" and night is None:
            night = next((item for item in NIGHTS_BY_KEY.values()
                          if item.psg.name == name and item.participant == participant), None)
            if night is None:
                raise ValueError("outside_development")
        if night and (NIGHTS_BY_KEY.get(night.key) != night or dataset != "sleep_edf"
                      or participant != night.participant or name != night.psg.name):
            raise ValueError("outside_development")
        identifier = uuid4().hex
        target = self._raw_path(identifier)
        mapping = self.setting(f"mapping:{dataset}", {})
        moved = False
        try:
            with self._staged_edf(source, MAX_UPLOAD) as (temp, digest):
                if night and digest != night.psg.digest:
                    raise ValueError("checksum_mismatch")
                duration, channels = inspect_edf(temp, mapping)
                with self.connect() as db:
                    db.execute("BEGIN IMMEDIATE")
                    if night:
                        matched = db.execute(
                            "SELECT recording FROM development_sources WHERE source_key=?", (night.key,)
                        ).fetchone()
                        if matched:
                            self.raw_path(matched["recording"])
                            return matched["recording"]
                    duplicate = db.execute(
                        "SELECT id,participant,dataset FROM recordings WHERE digest=?", (digest,)
                    ).fetchone()
                    if duplicate:
                        if night:
                            raise ValueError("existing_unclassified")
                        raise ValueError("duplicate_recording")
                    person = db.execute("SELECT cohort FROM participants WHERE id=?", (participant,)).fetchone()
                    if night and person is None:
                        db.execute("INSERT INTO participants VALUES (?, ?, ?, ?)", (participant, COHORT, "", now()))
                    elif night and person["cohort"] != COHORT:
                        raise ValueError("cohort_conflict")
                    elif person is None:
                        raise ValueError("unknown_participant")
                    elif is_secondary(dataset) and person["cohort"] != SECONDARY_COHORT:
                        raise ValueError("cohort_conflict")
                    os.replace(temp, target)
                    moved = True
                    db.execute("INSERT INTO recordings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                               (identifier, participant, dataset, digest, duration,
                                _json(channels), notes.strip(), now()))
                    if night:
                        db.execute("INSERT INTO development_sources VALUES (?, ?, ?)",
                                   (identifier, night.key, night.night))
            return identifier
        except BaseException:
            if moved:
                target.unlink(missing_ok=True)
            raise

    def attach_annotations(self, recording: str, name: str, source: BinaryIO, *, confirmed=False,
                           night: Night | None = None) -> str:
        if not confirmed:
            raise ValueError("confirm_annotation")
        with self.connect() as db:
            rec = db.execute(
                "SELECT dataset,participant,source_key FROM recordings r LEFT JOIN development_sources s "
                "ON s.recording=r.id WHERE r.id=?", (recording,)
            ).fetchone()
        if rec is None:
            raise ValueError("unknown_recording")
        check_upload(name, rec["dataset"], rec["participant"], annotations=True)
        if rec["dataset"] == "sleep_edf" and night is None:
            night = NIGHTS_BY_KEY.get(rec["source_key"])
            if night is None:
                raise ValueError("outside_development")
        if night and (NIGHTS_BY_KEY.get(night.key) != night or night.key != rec["source_key"]
                      or name != night.hypnogram.name):
            raise ValueError("outside_development")
        path = self.raw_path(recording)
        with self._staged_edf(source, MAX_ANNOTATIONS) as (temp, digest):
            if night and digest != night.hypnogram.digest:
                raise ValueError("checksum_mismatch")
            epochs = companion_epochs(path, temp)
        identifier = uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM recordings WHERE id=?", (recording,)).fetchone():
                raise ValueError("unknown_recording")
            if night:
                current = db.execute(
                    "SELECT id,digest FROM annotations WHERE recording=? ORDER BY created DESC,id LIMIT 1",
                    (recording,),
                ).fetchone()
                if current:
                    if current["digest"] == digest:
                        return current["id"]
                    raise ValueError("annotation_conflict")
            if db.execute("SELECT 1 FROM annotations WHERE recording=? AND digest=?",
                          (recording, digest)).fetchone():
                raise ValueError("duplicate_annotations")
            db.execute("INSERT INTO annotations VALUES (?, ?, ?, ?, ?)",
                       (identifier, recording, digest, _json(epochs), now()))
        return identifier

    def latest_annotations(self, recording: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM annotations WHERE recording=? ORDER BY created DESC,id LIMIT 1",
                             (recording,)).fetchone()
            return (dict(row) | {"epochs": json.loads(row["epochs"])}) if row else None

    def annotation_digests(self) -> dict[str, str]:
        with self.connect() as db:
            return {row["recording"]: row["digest"] for row in db.execute(
                "SELECT recording,digest FROM (SELECT recording,digest,ROW_NUMBER() OVER "
                "(PARTITION BY recording ORDER BY created DESC,id) AS position FROM annotations) WHERE position=1"
            )}

    def recordings(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(RECORDING_QUERY + " ORDER BY r.created DESC")
            return [_recording_row(row) for row in rows]

    def recording(self, identifier: str) -> dict:
        check_scope(identifier)
        with self.connect() as db:
            row = db.execute(RECORDING_QUERY + " WHERE r.id=?", (identifier,)).fetchone()
        if row is None:
            raise ValueError("unknown_recording")
        return _recording_row(row)

    def remove_recording(self, identifier: str, *, confirmed: bool = False) -> None:
        if not confirmed:
            raise ValueError("confirm_remove")
        raw = self._raw_path(identifier)
        # Keep the new path within the same Windows path-length budget as the EDF.
        tombstone = self.raw / (uuid4().hex + ".del")
        moved = False
        try:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                if raw.is_file():
                    os.rename(raw, tombstone)
                    moved = True
                if not db.execute("DELETE FROM recordings WHERE id=?", (identifier,)).rowcount:
                    raise ValueError("unknown_recording")
        except BaseException:
            if moved:
                os.rename(tombstone, raw)
            raise
        if moved:
            tombstone.unlink()

    def notes(self, recording: str, text: str) -> None:
        check_scope(text)
        with self.connect() as db:
            if not db.execute("UPDATE recordings SET notes=? WHERE id=?", (text.strip(), recording)).rowcount:
                raise ValueError("unknown_recording")

    def save_analysis(self, recording: str, kind: str, settings: dict, result: dict,
                      events: list[dict] | None = None, status: str = "complete") -> str:
        identifier = uuid4().hex
        with self.connect() as db:
            self.insert_analysis(db, identifier, recording, kind, settings, result, events, status)
        return identifier

    @staticmethod
    def insert_analysis(db, identifier, recording, kind, settings, result, events=None, status="complete"):
        if kind not in ANALYSIS_KINDS or status not in {"complete", "failed"}:
            raise ValueError("invalid_analysis")
        if kind == "staging" and status == "complete":
            digest = settings.get("recording_sha256") or settings.get("psg_sha256")
            result = result | {"fitting_membership": fitting_membership(digest)}
        db.execute("INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (identifier, recording, kind, status, _json(settings), _json(result), now()))
        namespace = UUID(identifier)
        db.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            (uuid5(namespace, _json([event[k] for k in ("channel", "start", "end", "method")])).hex,
             identifier, event["channel"], event["start"], event["end"], event["method"],
             event.get("value"), _json(event["threshold"]), event["severity"])
            for event in events or ()
        ))

    def analysis(self, identifier: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM analyses WHERE id=?", (identifier,)).fetchone()
            return dict(row) | {k: json.loads(row[k]) for k in ("settings", "result")} if row else None

    def history(self, recording: str | None = None, limit: int = 100) -> list[dict]:
        query = "SELECT * FROM analyses"
        params = ()
        if recording is not None:
            query += " WHERE recording=?"
            params = (recording,)
        with self.connect() as db:
            rows = db.execute(query + " ORDER BY created DESC, id LIMIT ?", (*params, limit))
            return [dict(row) | {k: json.loads(row[k]) for k in ("settings", "result")} for row in rows]

    def latest(self, recording: str, kind: str | None = None, *, report_projection: bool = False) -> dict[str, dict]:
        fields = ("id,recording,kind,status,settings,created,CASE kind "
                  "WHEN 'quality' THEN json_remove(result,'$.features') "
                  "WHEN 'staging' THEN json_remove(result,'$.probabilities','$.variants') ELSE result END AS result"
                  if report_projection else "*")
        with self.connect() as db:
            rows = db.execute(
                "SELECT " + fields + " FROM analyses WHERE id IN ("
                "SELECT id FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY kind ORDER BY created DESC,id) AS pos "
                "FROM analyses WHERE recording=? AND status='complete' AND (? IS NULL OR kind=?)) WHERE pos=1)",
                (recording, kind, kind),
            )
            return {row["kind"]: dict(row) | {k: json.loads(row[k]) for k in ("settings", "result")} for row in rows}

    def progress(self) -> dict[str, dict]:
        """Summarize actual coverage of the latest quality and staging revisions."""
        with self.connect() as db:
            rows = db.execute("""
                WITH recent AS (
                    SELECT id, recording, kind, status,
                        ROW_NUMBER() OVER(PARTITION BY recording,kind ORDER BY created DESC,id) AS position
                    FROM analyses
                ), pending AS (
                    SELECT e.analysis, COUNT(*) AS count
                    FROM recent a JOIN events e ON e.analysis=a.id
                    LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE event=e.id)
                    WHERE a.position=1 AND COALESCE(r.status,'unreviewed') IN ('unreviewed','expert')
                    GROUP BY e.analysis
                )
                SELECT a.recording,a.kind,a.status,rec.duration,
                    revision.settings,
                    CASE a.kind WHEN 'quality' THEN json_remove(revision.result,'$.features')
                                WHEN 'staging' THEN json_object('epochs',json(COALESCE(json_extract(revision.result,'$.epochs'),'[]')))
                                WHEN 'spectral' THEN revision.result ELSE '{}' END AS result,
                    COALESCE(p.count, 0) AS pending
                FROM recent a
                JOIN analyses revision ON revision.id=a.id
                JOIN recordings rec ON rec.id=a.recording
                LEFT JOIN pending p ON p.analysis=a.id
                WHERE a.position=1
            """)
            result = {}
            for row in rows:
                status = result.setdefault(row["recording"], {"kinds": {}, "coverage": {}, "pending": 0})
                kind, state = row["kind"], row["status"]
                if kind in ("spectral", "quality", "staging"):
                    entry = {"status": state, "result": json.loads(row["result"]), "settings": json.loads(row["settings"])}
                    support = analysis_coverage({kind: entry}, {"duration": row["duration"]})
                    details = [d for d in support["details"] if d["kind"] == kind]
                    status.setdefault("details", []).extend(details)
                    status.setdefault("intervals", []).extend(support["intervals"])
                    if state == "complete":
                        status["coverage"][kind] = support["coverage_percent"] / 100
                        states = {d["status"] for d in details}
                        state = states.pop() if len(states) == 1 else "partial"
                status["kinds"][kind] = state
                status["pending"] += row["pending"]
            return result

    def window_events(self, recording: str, start: float, end: float,
                      *, pending_only: bool = False, limit: int = 150) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("""
                WITH recent AS (
                    SELECT id,kind,ROW_NUMBER() OVER(PARTITION BY kind ORDER BY created DESC,id) AS position
                    FROM analyses WHERE recording=? AND status='complete'
                        AND kind IN ('quality','deviations','staging')
                )
                SELECT e.*,a.kind,COALESCE(r.status,'unreviewed') review_status,r.notes review_notes
                FROM recent a JOIN events e ON e.analysis=a.id
                LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE event=e.id)
                WHERE a.position=1 AND e.start < ? AND e.end > ?
                    AND (?=0 OR COALESCE(r.status,'unreviewed') IN ('unreviewed','expert'))
                ORDER BY e.start,e.channel,e.method,e.id LIMIT ?
            """, (recording, end, start, pending_only, limit))
            return [dict(row) | {"threshold": json.loads(row["threshold"])} for row in rows]

    def events(self, analysis: str, event_ids: tuple[str, ...] | None = None) -> list[dict]:
        if event_ids == ():
            return []
        constraint = ""
        parameters = (analysis,)
        if event_ids is not None:
            constraint = " AND e.id IN (SELECT value FROM json_each(?))"
            parameters = (analysis, _json(event_ids))
        with self.connect() as db:
            rows = db.execute(
                "SELECT e.*, COALESCE(r.status, 'unreviewed') review_status, r.notes review_notes, "
                "r.id AS review_revision "
                "FROM events e LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE event=e.id) "
                "WHERE e.analysis=?" + constraint + " ORDER BY e.start, e.channel, e.method", parameters
            )
            return [dict(row) | {"threshold": json.loads(row["threshold"])} for row in rows]

    def review(self, event: str, status: str, notes: str = "") -> None:
        if status not in REVIEW_STATES:
            raise ValueError("invalid_review")
        check_scope(notes)
        with self.connect() as db:
            db.execute("INSERT INTO reviews (event,status,notes,created) VALUES (?, ?, ?, ?)",
                       (event, status, notes.strip(), now()))

    def review_history(self, event: str) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM reviews WHERE event=? ORDER BY id DESC", (event,))]

    def setting(self, key: str, default=None):
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
            return json.loads(row["value"]) if row else default

    def set_setting(self, key: str, value):
        if key.startswith("mapping:"):
            value = validate_mapping(value)
        with self.connect() as db:
            db.execute("INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (key, _json(value)))
