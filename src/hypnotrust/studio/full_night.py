"""Persistent, resumable in-place analysis of verified Sleep-EDF development nights."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time
from uuid import NAMESPACE_URL, uuid5
import zlib

import numpy as np

from .scientific_integrity import measured_channels
from .quality import DEFAULT_QUALITY, deviations, mains_coverage, measure_block, quality_flags, validate_quality, window_count
from .registry import Registry, default_root, now
from .signal_io import open_edf
from .sleep import uncertainty_events
from .sleep_edf import approved_night
from .spectral import DEFAULT_BANDS, valid_bands
from .staging_cache import approved_path, cached_stage_versions, staging_signature

METHOD = "studio-full-night/1"
ERRORS = (OSError, RuntimeError, ValueError, ArithmeticError, MemoryError, zlib.error)
SCHEMA = """
CREATE TABLE IF NOT EXISTS night_jobs (
    id TEXT PRIMARY KEY, recording TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    config TEXT NOT NULL, state TEXT NOT NULL, next_window INTEGER NOT NULL DEFAULT 0,
    elapsed REAL NOT NULL DEFAULT 0, cancellation INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '{}', error TEXT, updated TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS recent_night_jobs ON night_jobs(recording, updated DESC);
CREATE TABLE IF NOT EXISTS night_chunks (
    job TEXT NOT NULL REFERENCES night_jobs(id) ON DELETE CASCADE,
    first_window INTEGER NOT NULL, payload BLOB NOT NULL,
    PRIMARY KEY (job, first_window)
);
"""


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


@contextmanager
def _worker_lock(root: Path):
    """The OS releases the lease when a worker is killed or the host restarts."""
    path = root / "night-worker.lock"
    if path.is_symlink():
        raise ValueError("registry_storage")
    with path.open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("worker_busy") from error
        yield


def _spectral_summary(rows: list[dict], bands: dict) -> dict:
    by_channel = defaultdict(list)
    for row in rows:
        by_channel[row["channel"]].append(row)
    summary = []
    for channel, features in by_channel.items():
        for band, limits in bands.items():
            for kind, unit in (("band_power", f"{features[0]['unit']}²"), ("relative_power", "fraction")):
                values = [value for row in features if (value := row.get(kind, {}).get(band)) is not None]
                summary.append({"channel": channel, "band": band, "metric": kind, "unit": unit,
                                "low_hz": limits[0], "high_hz": limits[1], "windows": len(values),
                                "median": float(np.median(values)) if values else None,
                                "mean": float(np.mean(values)) if values else None})
    return {"bands": summary, "method": "Welch, Hann, 4 s segments (shorter when necessary), 50% overlap",
            "relative_denominator_hz": [0.5, 45], "filtering": "unfiltered native-rate EEG"}


class NightJobs:
    def __init__(self, registry: Registry):
        self.registry = registry
        with registry.connect() as db:
            db.executescript(SCHEMA)

    def enqueue(self, recording: dict, *, start=0.0, end=None, chunk_windows=180,
                quality=None, bands=None, threshold=4.5, review_fraction=0.2) -> str:
        # Never construct a filesystem path for a recording outside the allowlist.
        approved_path(self.registry, recording)
        duration = float(recording["duration"])
        start, end = float(start), duration if end is None else float(end)
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration:
            raise ValueError("invalid_window")
        if not isinstance(chunk_windows, int) or not 1 <= chunk_windows <= 600:
            raise ValueError("invalid_window")
        if not math.isfinite(threshold) or threshold <= 0 or not 0 <= review_fraction <= 1:
            raise ValueError("invalid_thresholds")
        quality = validate_quality(quality if quality is not None else
                                   self.registry.setting("quality_defaults", DEFAULT_QUALITY))
        bands = valid_bands(bands if bands is not None else self.registry.setting("bands", DEFAULT_BANDS))
        count = window_count(start, end, quality["window"])
        if not count:
            raise ValueError("short_window")
        channels = [ch for ch in recording["channels"] if ch["kind"] == "EEG"]
        if not channels:
            raise ValueError("no_common_bandwidth")
        settings = {"method": METHOD, "recording_sha256": recording["digest"], "source_key": recording["source_key"],
                    "start": start, "end": end, "duration": duration,
                    "windows": count, "quality": quality, "bands": bands, "channels": channels,
                    "chunk_windows": chunk_windows, "deviation_threshold": threshold, "review_fraction": review_fraction,
                    "runtime": {p: version(p) for p in ("scipy", "numpy", "edfio")},
                    "staging": staging_signature()}
        encoded = _encode(settings)
        key = sha256(f"{recording['id']}:{encoded}".encode()).hexdigest()
        with self.registry.connect() as db:
            db.execute("INSERT OR IGNORE INTO night_jobs (id,recording,config,state,updated) VALUES (?,?,?,?,?)",
                       (key, recording["id"], encoded, "pending", now()))
        return key

    def status(self, identifier=None) -> list[dict]:
        with self.registry.connect() as db:
            rows = db.execute(
                "SELECT j.*, r.participant, s.night FROM night_jobs j JOIN recordings r ON r.id=j.recording "
                "LEFT JOIN development_sources s ON s.recording=j.recording "
                "WHERE (? IS NULL OR j.id=?) ORDER BY r.participant,s.night,j.updated DESC", (identifier, identifier))
            result = []
            for row in rows:
                config = json.loads(row["config"])
                summary = json.loads(row["summary"])
                seconds = row["next_window"] * config["quality"]["window"]
                result.append({k: row[k] for k in ("id", "recording", "participant", "night", "state",
                                                    "elapsed", "error", "updated", "cancellation")} |
                              {"config": config, "summary": summary, "analyzed_seconds": seconds,
                               "coverage": min(1.0, seconds / config["duration"]),
                               "interval_progress": row["next_window"] / config["windows"]})
            return result

    def cancel(self, identifier: str) -> None:
        with self.registry.connect() as db:
            db.execute("""UPDATE night_jobs SET cancellation=1,
                       state=CASE WHEN state='running' THEN state ELSE 'canceled' END, updated=?
                       WHERE id=? AND state IN ('pending','running','interrupted','failed')""",
                       (now(), identifier))

    def resume(self, identifier: str) -> None:
        with self.registry.connect() as db:
            db.execute("""UPDATE night_jobs SET cancellation=0,error=NULL,state='pending',updated=?
                       WHERE id=? AND state IN ('canceled','interrupted','failed')""", (now(), identifier))

    def work(self, progress=None) -> None:
        with _worker_lock(self.registry.root):
            with self.registry.connect() as db:
                db.execute("""UPDATE night_jobs SET state=CASE WHEN cancellation=1 THEN 'canceled'
                           ELSE 'interrupted' END,updated=? WHERE state='running'""", (now(),))
            recordings = {rec["id"]: rec for rec in self.registry.recordings() if approved_night(rec)}
            while True:
                with self.registry.connect() as db:
                    db.execute("BEGIN IMMEDIATE")
                    job = db.execute("""SELECT * FROM night_jobs WHERE state IN ('pending','interrupted')
                                      AND cancellation=0 ORDER BY updated,id LIMIT 1""").fetchone()
                    if not job:
                        return
                    db.execute("UPDATE night_jobs SET state='running',updated=? WHERE id=?", (now(), job["id"]))
                tick = time.monotonic()
                try:
                    recording = recordings.get(job["recording"])
                    if recording is None:
                        raise ValueError("outside_development")
                    self._compute(job, recording)
                except KeyboardInterrupt:
                    self._finish_attempt(job, tick, "interrupted", "interrupted")
                    raise
                except ERRORS as error:
                    self._finish_attempt(job, tick, "failed",
                                         str(error) if isinstance(error, ValueError) and str(error).isidentifier()
                                         else type(error).__name__)
                if progress is not None:
                    progress(self.status(job["id"])[0])

    def _finish_attempt(self, job, tick: float, state: str, error: str):
        stored = self.status(job["id"])[0]["elapsed"] - job["elapsed"]
        self._finish(job["id"], state, max(0.0, time.monotonic() - tick - stored), error)

    def _finish(self, job: str, state: str, elapsed: float, error: str | None = None):
        with self.registry.connect() as db:
            db.execute("""UPDATE night_jobs SET state=CASE WHEN cancellation=1 THEN 'canceled' ELSE ? END,
                       elapsed=elapsed+?,error=?,updated=? WHERE id=?""", (state, elapsed, error, now(), job))

    def _compute(self, job, recording):
        identifier = job["id"]
        config = json.loads(job["config"])
        if config["method"] != METHOD or config["recording_sha256"] != recording["digest"]:
            raise ValueError("configuration_changed")
        if (config["staging"] != staging_signature() or config["runtime"] !=
                {p: version(p) for p in config["runtime"]}):
            raise ValueError("configuration_changed")
        tick = time.monotonic()
        path = approved_path(self.registry, recording)
        edf = open_edf(path)
        if edf.duration != config["duration"] or config["channels"] != [
                ch for ch in recording["channels"] if ch["kind"] == "EEG"]:
            raise ValueError("configuration_changed")
        quality = config["quality"]
        span = quality["window"]
        for first in range(job["next_window"], config["windows"], config["chunk_windows"]):
            count = min(config["chunk_windows"], config["windows"] - first)
            rows = measure_block(edf, config["channels"], config["start"], span, first, count,
                                 quality["line_hz"], config["bands"])
            payload = zlib.compress(_encode(rows).encode(), 3)
            with self.registry.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT cancellation FROM night_jobs WHERE id=?", (identifier,)).fetchone()[0]:
                    db.execute("UPDATE night_jobs SET state='canceled',elapsed=elapsed+?,updated=? WHERE id=?",
                               (time.monotonic() - tick, now(), identifier))
                    return
                db.execute("INSERT INTO night_chunks VALUES (?,?,?)", (identifier, first, payload))
                db.execute("UPDATE night_jobs SET next_window=?,elapsed=elapsed+?,updated=? WHERE id=?",
                           (first + count, time.monotonic() - tick, now(), identifier))
            tick = time.monotonic()
        del edf
        if self.status(identifier)[0]["cancellation"]:
            self._finish(identifier, "canceled", time.monotonic() - tick)
            return
        with self.registry.connect() as db:
            rows = [row for chunk in db.execute(
                "SELECT payload FROM night_chunks WHERE job=? ORDER BY first_window", (identifier,))
                    for row in json.loads(zlib.decompress(chunk["payload"]))]
        if len(rows) != config["windows"] * len(config["channels"]):
            raise ValueError("checkpoint_incomplete")
        rows.sort(key=lambda row: (row["channel"], row["start"]))
        start, stop = config["start"], config["end"]
        flags = quality_flags(rows, quality)
        excluded = {(e["channel"], e["start"], e["end"]) for e in flags}
        deviation, deviation_events = deviations(rows, config["deviation_threshold"], artifact_windows=excluded)
        seconds = config["windows"] * span
        scan_end = float(round(start + seconds, 9))
        # Per-window bands are retained in the spectral summary and checkpoint while needed.
        spectral = _spectral_summary(rows, config["bands"])
        spectral["measured_intervals_by_channel"] = measured_channels(
            [row for row in rows if any(v is not None for v in row.get("band_power", {}).values())], config["duration"])
        for row in rows:
            row.pop("band_power", None)
            row.pop("relative_power", None)
        coverage = {"recording_seconds": config["duration"], "requested_start": start, "requested_end": stop,
                    "analyzed_seconds": seconds, "scan_start": start, "scan_end": scan_end,
                    "unmeasured_tail_seconds": max(0.0, stop - scan_end),
                    "recording_coverage": min(1.0, seconds / config["duration"]),
                    "method": METHOD, "filtering": "none for native-rate signal analyses",
                    "baseline_scope": "recording" if start == 0 and stop == config["duration"] else "interval"}
        provenance = {"origin": "full_night", "job": identifier, "coverage": coverage, **config,
                      "channel_ids": [ch["index"] for ch in config["channels"]]}
        products = {
            "quality": (coverage | {"measured_intervals_by_channel": measured_channels(rows, config["duration"]),
                                    "features": rows, "window_count": len(rows), "flag_count": len(flags),
                                    "mains_coverage": mains_coverage(rows, quality)}, flags),
            "deviations": (deviation | {"coverage": coverage}, deviation_events),
            "spectral": (spectral | {"coverage": coverage}, []),
        }
        problems = {}
        staging_args = {"start": start, "end": stop, "review_fraction": config["review_fraction"]}
        try:
            variants = cached_stage_versions(self.registry, recording, **staging_args)
        except (RuntimeError, ValueError) as error:
            if str(error) != "calibrator_missing":
                problems["staging"] = str(error) if str(error).isidentifier() else type(error).__name__
                variants = {}
            else:
                problems["v3b"] = "calibrator_missing"
                try:
                    variants = cached_stage_versions(self.registry, recording, calibration=False, **staging_args)
                except (RuntimeError, ValueError) as fallback_error:
                    variants = {}
                    problems["staging"] = type(fallback_error).__name__
        staged_seconds = 0
        if "v2" in variants:
            primary = variants["v2"]
            staged_seconds = len(primary["epochs"]) * 30
            products["staging"] = (primary | {"variants": variants, "coverage": coverage |
                {"staged_seconds": staged_seconds, "epoch_s": 30, "boundary_policy": "complete 30 s epochs only"}},
                uncertainty_events(primary))
        approved_path(self.registry, recording)
        state = ("complete" if start == 0 and scan_end == stop == config["duration"]
                 and staged_seconds == config["duration"] and not problems else "partial")
        summary = coverage | {"analyses": {}, "problems": problems, "staged_seconds": staged_seconds,
                              "flags": len(flags), "deviations": len(deviation_events)}
        with self.registry.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT cancellation FROM night_jobs WHERE id=?", (identifier,)).fetchone()[0]:
                state = "canceled"
                summary = {}
            else:
                for kind, (result, events) in products.items():
                    revision = uuid5(NAMESPACE_URL, f"night-analysis:{identifier}:{kind}").hex
                    self.registry.insert_analysis(db, revision, recording["id"], kind, provenance, result, events)
                    summary["analyses"][kind] = revision
                db.execute("DELETE FROM night_chunks WHERE job=?", (identifier,))
            db.execute("""UPDATE night_jobs SET state=?,summary=?,elapsed=elapsed+?,updated=? WHERE id=?""",
                       (state, _encode(summary), time.monotonic() - tick, now(), identifier))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root())
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "enqueue"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--start", type=float, default=0.0)
        cmd.add_argument("--end", type=float)
        cmd.add_argument("--chunk-windows", type=int, default=180)
        cmd.add_argument("--record", action="append", help="Canonical source key or local recording ID (repeatable)")
    commands.add_parser("work")
    commands.add_parser("status")
    for name in ("cancel", "resume"):
        commands.add_parser(name).add_argument("job")
    args = parser.parse_args(argv)
    registry = Registry(args.root)
    jobs = NightJobs(registry)

    def show(job):
        print(_encode({k: v for k, v in job.items() if k != "config"}), flush=True)

    def work():
        try:
            jobs.work(show)
        except ValueError as error:
            if str(error) != "worker_busy":
                raise
            print("worker_busy", flush=True)

    if args.command in {"run", "enqueue"}:
        selected = sorted((rec for rec in registry.recordings() if approved_night(rec) and
                           (not args.record or {rec["source_key"], rec["id"]}.intersection(args.record))),
                          key=lambda rec: (rec["participant"], rec["night"]))
        if not selected:
            parser.error("No verified development recording selected")
        failure = False
        for rec in selected:
            try:
                identifier = jobs.enqueue(rec, start=args.start, end=args.end, chunk_windows=args.chunk_windows)
            except ValueError as error:
                print(_encode({"participant": rec["participant"], "night": rec["night"], "error": str(error)}))
                failure = True
                continue
            show(jobs.status(identifier)[0])
        if args.command == "run":
            work()
        if failure or any(job["state"] == "failed" for job in jobs.status()
                          if job["recording"] in {rec["id"] for rec in selected}):
            return 1
    elif args.command == "cancel":
        jobs.cancel(args.job)
    elif args.command == "resume":
        jobs.resume(args.job)
        work()
    elif args.command == "work":
        work()
    else:
        for job in jobs.status():
            show(job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
