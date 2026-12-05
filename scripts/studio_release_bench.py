"""Measure Studio with generated EEG or an explicitly supplied development registry."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from statistics import median
import sys
import tempfile
from time import perf_counter

import edfio
import numpy as np

from hypnotrust.studio.full_night import _spectral_summary
from hypnotrust.studio.quality import DEFAULT_QUALITY, deviations, measure_block, quality_flags
from hypnotrust.studio.registry import RECORDING_QUERY, Registry
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.signal_io import open_edf
from hypnotrust.studio.sleep_edf import DEVELOPMENT_NIGHTS, approved_night, verified_file
from hypnotrust.studio.spectral import DEFAULT_BANDS
from hypnotrust.studio.ux.integration import WorkstationReview


FORMATS = ("json", "csv", "html", "pdf")
INTERACTIVE_REPEATS = 3


def peak_rss_mib() -> float:
    if os.name == "nt":
        from ctypes import POINTER, Structure, WinDLL, WinError, byref, c_size_t, sizeof
        from ctypes.wintypes import DWORD, HANDLE

        class Counters(Structure):
            _fields_ = [("size", DWORD), ("page_faults", DWORD), ("peak_working_set", c_size_t),
                        ("other_counters", c_size_t * 7)]

        process_handle = WinDLL("kernel32").GetCurrentProcess
        process_handle.restype = HANDLE
        counters = Counters()
        counters.size = sizeof(counters)
        memory_info = WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        memory_info.argtypes = (HANDLE, POINTER(Counters), DWORD)
        if not memory_info(process_handle(), byref(counters), counters.size):
            raise WinError()
        return counters.peak_working_set / 1024**2

    import resource

    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum / (1024**2 if sys.platform == "darwin" else 1024)


def prepare_synthetic(registry: Registry, hours: int) -> str:
    seconds, frequency = hours * 3600, 100
    samples = np.arange(5 * frequency) / frequency
    rng = np.random.default_rng(42)
    signals = []
    for label, alpha in (("EEG Fpz-Cz", 10), ("EEG Pz-Oz", 9)):
        epoch = 23 * np.sin(2 * np.pi * 2 * samples) + 10 * np.sin(2 * np.pi * alpha * samples)
        windows = seconds // 5
        amplitudes = rng.uniform(0.7, 1.3, windows)
        amplitudes[::179] = 0  # Flat windows for technical evidence.
        amplitudes[89::179] = 2.8
        signals.append(edfio.EdfSignal((amplitudes[:, None] * epoch).ravel(), frequency, label=label,
                                       physical_dimension="uV", physical_range=(-690, 690)))
    annotations = [edfio.EdfAnnotation(start, 3600, f"Sleep stage {2 + i % 2}")
                   for i, start in enumerate(range(0, seconds, 3600))]
    fixture = registry.root / "fixture.edf"
    edfio.Edf(signals, data_record_duration=1, annotations=annotations).write(fixture)
    participant = registry.register("SIM-RELEASE", "synthetic")
    with fixture.open("rb") as source:
        return registry.import_recording(participant, fixture.name, source, "synthetic")


def analyze_synthetic(registry: Registry, recording: dict) -> dict:
    duration = recording["duration"]
    span = DEFAULT_QUALITY["window"]
    count = int(duration // span)
    channels = [ch for ch in recording["channels"] if ch["kind"] == "EEG"]
    start = perf_counter()
    edf = open_edf(registry.raw_path(recording["id"]))
    rows = [row for first in range(0, count, 180) for row in measure_block(
        edf, channels, 0, span, first, min(180, count - first), DEFAULT_QUALITY["line_hz"], DEFAULT_BANDS)]
    del edf
    if len(rows) != count * len(channels) or not all(row["unit"] == "µV" for row in rows):
        raise RuntimeError("Unexpected synthetic EEG coverage or unit")
    flags = quality_flags(rows, DEFAULT_QUALITY)
    excluded = {(entry["channel"], entry["start"], entry["end"]) for entry in flags}
    deviation, more_flags = deviations(rows, 4.5, artifact_windows=excluded)
    spectrum = _spectral_summary(rows, DEFAULT_BANDS)
    for row in rows:
        row.pop("band_power")
        row.pop("relative_power")
    coverage = {"scan_start": 0.0, "scan_end": duration, "analyzed_seconds": duration}
    settings = {"origin": "synthetic release benchmark", "window": span, "coverage": coverage,
                "recording_sha256": recording["digest"], "channel_ids": [ch["index"] for ch in channels]}
    registry.save_analysis(recording["id"], "quality", settings, coverage | {"features": rows}, flags)
    registry.save_analysis(recording["id"], "deviations", settings, deviation | {"coverage": coverage}, more_flags)
    registry.save_analysis(recording["id"], "spectral", settings, spectrum | {"coverage": coverage})
    return {"analyze_and_save_seconds": round(perf_counter() - start, 4),
            "measured_seconds": duration, "windows_per_channel": count, "channel_windows": len(rows),
            "quality_entries": len(flags), "deviation_entries": len(more_flags)}


def copy_development(source: Path, target: Registry) -> tuple[list[str], list[str]]:
    """Clone approved, hash-verified nights and their latest saved results without writing to source."""
    source = source.expanduser().resolve(strict=True)
    database, raw = source / "studio.sqlite3", source / "recordings"
    if database.is_symlink() or raw.is_symlink() or raw.is_junction() or not database.is_file():
        raise ValueError("Expected a regular database and recordings directory")

    def fingerprint() -> tuple:
        for suffix in ("-wal", "-journal"):
            sidecar = database.with_name(database.name + suffix)
            if sidecar.exists() and sidecar.stat().st_size:
                raise ValueError("Close Studio before benchmarking this registry")
        info = database.stat()
        return info.st_size, info.st_mtime_ns

    before = fingerprint()
    copied, missing = [], []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as src:
        src.row_factory = sqlite3.Row
        src.execute("PRAGMA query_only=ON")
        with target.connect() as dst:
            for night in DEVELOPMENT_NIGHTS:
                record = src.execute(RECORDING_QUERY + """
                    WHERE s.source_key=? AND s.night=? AND r.participant=? AND r.digest=?
                          AND r.dataset='sleep_edf' AND p.cohort='development'
                    """, (night.key, night.night, night.participant, night.psg.digest)).fetchone()
                if record is None:
                    missing.append(f"{night.participant} night {night.night}: no authorized entry")
                    continue
                recording = record["id"]
                if not re.fullmatch(r"[a-f0-9]{32}", recording):
                    raise ValueError("Invalid authorized recording identifier")
                edf = raw / (recording + ".edf")
                if verified_file([edf], night.psg) is None:
                    missing.append(f"{night.participant} night {night.night}: missing or invalid PSG copy")
                    continue
                dest_edf = target.raw / edf.name
                shutil.copyfile(edf, dest_edf)
                with dest_edf.open("rb") as reader:
                    if file_digest(reader, "sha256").hexdigest() != night.psg.digest:
                        raise ValueError("Source PSG changed during copy")
                created = src.execute("SELECT created FROM participants WHERE id=?", (night.participant,)).fetchone()[0]
                dst.execute("INSERT OR IGNORE INTO participants VALUES (?, 'development', '', ?)",
                            (night.participant, created))
                dst.execute("INSERT INTO recordings VALUES (?, ?, ?, ?, ?, ?, '', ?)",
                            tuple(record[k] for k in ("id", "participant", "dataset", "digest", "duration",
                                                     "channels", "created")))
                dst.execute("INSERT INTO development_sources VALUES (?, ?, ?)", (recording, night.key, night.night))
                refs = src.execute("SELECT id,recording,digest,epochs,created FROM annotations WHERE recording=? AND digest=?",
                                   (recording, night.hypnogram.digest))
                dst.executemany("INSERT INTO annotations VALUES (?, ?, ?, ?, ?)", refs)
                analyses = src.execute("""
                    SELECT * FROM analyses WHERE id IN (
                        SELECT id FROM (
                            SELECT id, ROW_NUMBER() OVER (PARTITION BY kind ORDER BY created DESC,id DESC) pos
                            FROM analyses WHERE recording=? AND status='complete'
                        ) WHERE pos=1
                    )
                    """, (recording,))
                for analysis in analyses:
                    dst.execute("INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?, ?)", analysis)
                    events = src.execute("SELECT * FROM events WHERE analysis=?", (analysis["id"],))
                    dst.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", events)
                copied.append(recording)
    if before != fingerprint():
        raise ValueError("Source registry changed during copy")
    return copied, missing


def elapsed(function) -> tuple[object, float]:
    start = perf_counter()
    result = function()
    return result, round(perf_counter() - start, 4)


def measure_recording(registry: Registry, record: dict) -> dict:
    review, context_seconds = elapsed(lambda: WorkstationReview(registry, record))
    channels = tuple(ch["index"] for ch in record["channels"] if ch["kind"] == "EEG")
    start = min(3600.0, max(0.0, record["duration"] - 30))
    end = min(start + 30.0, record["duration"])
    window_seconds = []
    for _ in range(INTERACTIVE_REPEATS):
        window, seconds = elapsed(lambda: review.signals(start, end, channels))
        if set(window) != set(channels) or not window or any(trace.unit != "µV" for trace in window.values()):
            raise RuntimeError("Could not verify native EEG units")
        window_seconds.append(seconds)
    queue_seconds = []
    for _ in range(INTERACTIVE_REPEATS):
        queue, seconds = elapsed(lambda: review.backend.queue(review.context, ReviewBudget("count", 25)))
        queue_seconds.append(seconds)
    formats = {}
    for kind in FORMATS:
        data, seconds = elapsed(lambda: review.backend.report(review.context, kind, "en", selection=queue["selection"]))
        if not data:
            raise RuntimeError(f"Empty {kind} report")
        formats[kind] = {"seconds": seconds, "bytes": len(data)}
    return {"participant": record["participant"], "night": record.get("night"), "duration_s": record["duration"],
            "context_s": context_seconds, "native_window_s": window_seconds, "queue_s": queue_seconds,
            "native_window_median_s": median(window_seconds), "queue_median_s": median(queue_seconds),
            "budget": queue["selection"]["budget"], "reports": formats}


def measure(root: Path, identifiers: list[str], synthetic: bool) -> dict:
    registry = Registry(root)
    records = [registry.recording(identifier) for identifier in identifiers]
    if synthetic:
        if len(records) != 1 or records[0]["dataset"] != "synthetic":
            raise ValueError("Expected one synthetic recording")
        result = {"synthetic_analysis": analyze_synthetic(registry, records[0])}
    else:
        if not all(approved_night(record) for record in records):
            raise ValueError("Unapproved development recording")
        result = {}
    result["recordings"] = [measure_recording(registry, record) for record in records]
    result["peak_process_rss_mib"] = round(peak_rss_mib(), 2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic-hours", type=int, choices=range(1, 25), metavar="1–24")
    mode.add_argument("--development-source", type=Path, help="Closed local development registry, read-only")
    args = parser.parse_args()
    synthetic = args.synthetic_hours is not None
    with tempfile.TemporaryDirectory(prefix="ht-release-bench-") as directory:
        root = Path(directory)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(root / "matplotlib"), _MNE_FAKE_HOME_DIR=str(root))
        registry = Registry(root / "registry")
        if synthetic:
            identifier, seconds = elapsed(lambda: prepare_synthetic(registry, args.synthetic_hours))
            identifiers, missing = [identifier], []
        else:
            (identifiers, missing), seconds = elapsed(lambda: copy_development(args.development_source, registry))
        if not identifiers:
            parser.exit(1, "\n".join(missing) + "\n")
        with ProcessPoolExecutor(max_workers=1) as pool:
            result = pool.submit(measure, registry.root, identifiers, synthetic).result()
        result.update(preparation_seconds=seconds, unavailable_nights=missing, python=sys.version.split()[0],
                      scope="synthetic" if synthetic else "saved development evidence, descriptive in-sample")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
