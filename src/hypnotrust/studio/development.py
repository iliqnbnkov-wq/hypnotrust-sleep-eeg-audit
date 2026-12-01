"""Discovery, idempotent imports and bounded analysis of approved nights."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from .quality import DEFAULT_QUALITY, scan
from .registry import Registry
from .signal_io import open_edf
from .sleep import model_status, stage_record, uncertainty_events
from .sleep_edf import COHORT, DEVELOPMENT_NIGHTS, NIGHTS_BY_KEY, local_files, verified_file


def inventory(registry: Registry, roots: list[Path], records: list[dict] | None = None) -> list[dict]:
    records = registry.recordings() if records is None else records
    registered = {rec["source_key"]: rec for rec in records if rec["source_key"]}
    annotation_digests = registry.annotation_digests()
    progress = registry.progress()
    result = []
    for night in DEVELOPMENT_NIGHTS:
        rec = registered.get(night.key)
        record_id = rec["id"] if rec else None
        stored, size = False, 0
        if record_id:
            try:
                path = registry.raw_path(record_id)
                size = path.stat().st_size
                stored = True
            except (OSError, ValueError):
                pass
        status = progress.get(record_id, {"kinds": {}, "pending": 0})
        result.append({
            "key": night.key, "participant": night.participant, "night": night.night,
            "psg": night.psg.name, "hypnogram": night.hypnogram.name, "cohort": COHORT,
            "local_psg": bool(local_files(roots, night.psg)),
            "local_hypnogram": bool(local_files(roots, night.hypnogram)),
            "recording": record_id, "stored": stored, "bytes": size,
            "verified_hypnogram": annotation_digests.get(record_id) == night.hypnogram.digest,
            "quality": status["kinds"].get("quality", "pending"),
            "staging": status["kinds"].get("staging", "pending"),
            "reviews_pending": status["pending"],
        })
    return result


def import_development(registry: Registry, roots: list[Path], progress=None) -> list[dict]:
    registered = {rec["source_key"]: rec["id"] for rec in registry.recordings() if rec["source_key"]}
    digests = registry.annotation_digests()
    rows = []
    for night in DEVELOPMENT_NIGHTS:
        rec = registered.get(night.key)
        result = {"participant": night.participant, "night": night.night,
                  "recording_status": "already_imported", "annotation_status": "not_local"}
        try:
            if rec is None:
                paths = local_files(roots, night.psg)
                path = verified_file(paths, night.psg)
                if path is None:
                    result["recording_status"] = "checksum_mismatch" if paths else "not_local"
                else:
                    with path.open("rb") as source:
                        rec = registry.import_recording(night.participant, night.psg.name,
                                                        source, "sleep_edf", night=night)
                    result["recording_status"] = "imported"
            else:
                registry.raw_path(rec)
        except (OSError, sqlite3.Error):
            result["recording_status"] = "operation_failed"
            rec = None
        except ValueError as error:
            result["recording_status"] = str(error)
            rec = None

        if rec is not None:
            result["recording"] = rec
            try:
                if digests.get(rec) == night.hypnogram.digest:
                    result["annotation_status"] = "already_imported"
                elif rec in digests:
                    result["annotation_status"] = "annotation_conflict"
                else:
                    paths = local_files(roots, night.hypnogram)
                    path = verified_file(paths, night.hypnogram)
                    if paths and path is None:
                        result["annotation_status"] = "checksum_mismatch"
                    if path is not None:
                        with path.open("rb") as source:
                            registry.attach_annotations(rec, night.hypnogram.name, source, confirmed=True, night=night)
                        result["annotation_status"] = "imported"
            except (OSError, sqlite3.Error):
                result["annotation_status"] = "operation_failed"
            except ValueError as error:
                result["annotation_status"] = str(error)
        rows.append(result)
        if progress is not None:
            progress(result)
    return rows


def batch_analyze(registry: Registry, kind: str, *, seconds=300.0, record_ids=None, progress=None) -> list[dict]:
    if kind not in {"quality", "staging"}:
        raise ValueError("invalid_analysis")
    if kind == "quality" and not 5 <= seconds <= 7200:
        raise ValueError("invalid_window")
    rows = []
    for rec in registry.recordings():
        night = NIGHTS_BY_KEY.get(rec["source_key"])
        if (night is None or rec["dataset"] != "sleep_edf" or rec["cohort"] != COHORT
                or rec["participant"] != night.participant or rec["digest"] != night.psg.digest
                or (record_ids is not None and rec["id"] not in record_ids)):
            continue
        result = {"participant": rec["participant"], "night": rec["night"], "kind": kind}
        settings = {"origin": "development_batch", "recording_sha256": rec["digest"], "source_key": night.key}
        try:
            path = registry.raw_path(rec["id"])
            # Check the managed copy before running an automatic scientific operation.
            if verified_file([path], night.psg) is None:
                raise ValueError("checksum_mismatch")
            if kind == "quality":
                channels = [ch for ch in rec["channels"] if ch["kind"] == "EEG"][:2]
                if not channels:
                    raise ValueError("no_common_bandwidth")
                quality = registry.setting("quality_defaults", DEFAULT_QUALITY)
                end = min(float(seconds), rec["duration"])
                settings.update(quality, channel_ids=[ch["index"] for ch in channels], start=0.0, end=end)
            else:
                settings.update(calibration=False, review_fraction=0.20, epoch_length_s=30)
            latest = registry.latest(rec["id"], kind).get(kind)
            if latest and latest["settings"] == settings:
                result["status"] = "already_analyzed"
            else:
                if kind == "quality":
                    computed, events = scan(open_edf(path), channels, 0, end, quality)
                else:
                    if model_status() != "model_available":
                        raise ValueError(model_status())
                    computed = stage_record(path, rec["channels"], 0.20)
                    events = uncertainty_events(computed)
                registry.save_analysis(rec["id"], kind, settings, computed, events)
                result["status"] = "complete"
        except (OSError, sqlite3.Error):
            result["status"] = "operation_failed"
        except ValueError as error:
            result["status"] = str(error)
        rows.append(result)
        if progress is not None:
            progress(result)
    return rows
