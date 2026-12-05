"""Participant-level summaries and exploratory respiratory/cognitive features."""

from __future__ import annotations

from collections import defaultdict
from statistics import median, mean, stdev

import numpy as np
from scipy import signal

from .spectral import DEFAULT_BANDS, describe, valid_bands


def participant_summary(rows: list[dict], metrics: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """One equally weighted contribution per participant, recording averages first."""
    by_participant = defaultdict(list)
    for row in rows:
        by_participant[row["participant"]].append(row)
    summaries = []
    for participant, group in sorted(by_participant.items()):
        row = {"participant": participant, "recordings": len({r["recording"] for r in group})}
        for metric in metrics:
            numbers = [g[metric] for g in group if g.get(metric) is not None]
            row[metric] = mean(numbers) if numbers else None
        summaries.append(row)
    cohort = []
    for metric in metrics:
        numbers = [row[metric] for row in summaries if row[metric] is not None]
        cohort.append({
            "metric": metric,
            "participants": len(numbers),
            "mean": mean(numbers) if numbers else None,
            "median": median(numbers) if numbers else None,
            "sd": stdev(numbers) if len(numbers) > 1 else None,
        })
    return summaries, cohort


def participant_trajectory(rows: list[dict]) -> list[dict]:
    # First average repeated events of the same direction within a recording.
    recording_values = defaultdict(list)
    for row in rows:
        if row["power"] is not None:
            key = row["participant"], row["recording"], row["direction"], row["relative_s"]
            recording_values[key].append(row["power"])
    participant_values = defaultdict(list)
    for (participant, _, direction, time), values in recording_values.items():
        participant_values[participant, direction, time].append(mean(values))
    return [
        {"participant": p, "direction": d, "relative_s": time, "power": mean(values)}
        for (p, d, time), values in sorted(participant_values.items())
    ]


def oxygen_summary(values, unit: str) -> dict | None:
    if unit.strip().casefold() not in {"%", "percent"}:
        return None
    samples = np.asarray(values, dtype=float)
    accepted = samples[np.isfinite(samples) & (samples >= 0) & (samples <= 100)]
    if not accepted.size:
        return None
    return {"valid_samples": int(accepted.size), "excluded_samples": int(samples.size - accepted.size),
            "median_percent": float(np.median(accepted)), "minimum_percent": float(np.min(accepted)),
            "fraction_below_90": float(np.mean(accepted < 90))}


def cognitive_features(values, fs: float, bands=None) -> dict:
    bands = valid_bands(bands if bands is not None else DEFAULT_BANDS)
    measurements, f, density = describe(values, fs, bands)
    p = measurements["band_power"]
    weights = measurements["relative_power"]
    complete = all(p[name] is not None for name in ("delta", "theta", "alpha", "beta"))
    faster = p["alpha"] + p["beta"] if complete else None
    centered = np.asarray(values) - np.mean(values)
    power = float(np.var(centered))
    derivative = float(np.var(np.diff(centered)))
    alpha = (f >= bands["alpha"][0]) & (f < bands["alpha"][1])
    return {
        "relative_delta": weights["delta"],
        "relative_theta": weights["theta"],
        "relative_alpha": weights["alpha"],
        "alpha_peak_hz": float(f[alpha][np.argmax(density[alpha])]) if np.any(density[alpha] > 0) else None,
        "spectral_slowing_ratio": (p["delta"] + p["theta"]) / faster if faster else None,
        "spectral_entropy": measurements["spectral_entropy"],
        "hjorth_complexity": float(np.sqrt(np.var(np.diff(centered, n=2)) * power) / derivative) if derivative and power else None,
    }


def coherence(first, second, fs: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(first)
    b = np.asarray(second)
    if (a.shape != b.shape or len(a) < max(8, round(fs * 8))
        or not np.isfinite(a).all() or not np.isfinite(b).all()
        or not np.var(a) or not np.var(b)):
        raise ValueError("coherence_unavailable")
    points = max(8, round(fs * 2))
    f, values = signal.coherence(a, b, fs=fs, nperseg=points, noverlap=points // 2, window="hann")
    if not np.isfinite(values).all():
        raise ValueError("coherence_unavailable")
    return f, values
