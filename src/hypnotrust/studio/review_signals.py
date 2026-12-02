"""Verified bounded signal access for specialist review and integration clients."""

from __future__ import annotations

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import numpy as np

from .review_contracts import WindowResponse
from .review_store import check_review_recording
from .signal_io import MAX_WINDOW_S, MAX_WINDOW_SAMPLES, open_edf, read_interval
from .spectral import band_power, display_indices, welch


def source_fingerprint(registry, recording) -> tuple[str, str, int, int]:
    check_review_recording(recording)
    path = registry.raw_path(recording["id"])
    stat = path.stat()
    return str(path), recording["digest"], stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=32)
def _check_fingerprint(key: tuple[str, str, int, int]) -> bool:
    path, digest, mtime, length = key
    with Path(path).open("rb") as stream:
        measured = file_digest(stream, "sha256").hexdigest()
    stat = Path(path).stat()
    return measured == digest and stat.st_mtime_ns == mtime and stat.st_size == length


def verified_review_source(registry, recording, fingerprint=None) -> Path:
    current = source_fingerprint(registry, recording)
    if current != (fingerprint or current) or not _check_fingerprint(current):
        raise ValueError("review_source_unverified")
    return Path(current[0])


def window_response(registry, recording, start: float, end: float, indices: tuple[int, ...], *,
                    fingerprint=None, max_points=1200, sampling="display") -> WindowResponse:
    by_id = {ch["index"]: ch for ch in recording["channels"]}
    if (not indices or len(indices) > 8 or len(set(indices)) != len(indices)
            or not set(indices).issubset(by_id) or not 0 <= start < end <= recording["duration"]
            or end - start > MAX_WINDOW_S or sampling not in {"display", "native"}
            or not isinstance(max_points, int) or not 32 <= max_points <= 5000):
        raise ValueError("invalid_window")
    key = fingerprint or source_fingerprint(registry, recording)
    path = verified_review_source(registry, recording, key)
    edf = open_edf(path)
    traces = []
    sample_total = 0
    for index in indices:
        channel = by_id[index]
        signal = read_interval(edf, channel, start, end, inside=True)
        sample_total += len(signal.values)
        if sampling == "native" and sample_total > MAX_WINDOW_SAMPLES:
            raise ValueError("invalid_window")
        valid = np.isfinite(signal.values)
        times, values = signal.time, signal.values
        if sampling == "display" and len(values) > max_points:
            points = display_indices(len(values), max_points)
            times, values = times[points], values[points]
        spectrum = None
        if channel["kind"] == "EEG" and signal.unit == "µV" and signal.fs > 8 and valid.all() and len(valid) >= 8:
            frequency, power = welch(signal.values, signal.fs)
            spectrum = {"frequency_hz": frequency.tolist(), "power_uv2_per_hz": power.tolist(),
                        "delta_uv2": band_power(frequency, power, 0.5, 4), "method": "welch_native_review",
                        "density_unit": "µV²/Hz", "delta_unit": "µV²", "delta_band_hz": (0.5, 4.0)}
        traces.append({"index": index, "label": channel["label"], "unit": signal.unit,
                       "native_unit": signal.native_unit, "fs_hz": signal.fs,
                       "sample_count": len(valid), "valid_fraction": float(np.mean(valid)) if len(valid) else None,
                       "elapsed_s": times.tolist(), "values": (values.tolist() if valid.all() else
                           [float(value) if finite else None for value, finite in zip(values, np.isfinite(values))]),
                       "spectrum": spectrum})
    if source_fingerprint(registry, recording) != key:
        raise ValueError("review_source_unverified")
    return {"schema": "ht-window/1", "recording": recording["id"], "recording_sha256": recording["digest"],
            "start": start, "end": end, "time_base": "elapsed_seconds", "sampling": sampling, "channels": traces}
