"""Measurements on inclusive, unfiltered sample intervals."""

import numpy as np


def measure_interval(time, values, a, b, *, fs=None):
    if len(time) != len(values) or not (0 <= a < len(values) and 0 <= b < len(values)):
        raise ValueError("Invalid sample interval")
    first, last = sorted((a, b))
    segment = np.asarray(values[first:last + 1], dtype=float)
    if not np.all(np.isfinite(segment)) or not np.isfinite([time[a], time[b]]).all():
        raise ValueError("Missing signal samples")
    amplitude_a, amplitude_b = float(values[a]), float(values[b])
    peak = float(np.max(np.abs(segment)))
    rms = peak * float(np.sqrt(np.mean((segment / peak) ** 2))) if peak else 0.0
    delta_t = (b - a) / fs if fs else float(time[b] - time[a])
    return {
        "A (s)": float(time[a]), "B (s)": float(time[b]), "Δt (s)": delta_t,
        "A": amplitude_a, "B": amplitude_b, "ΔV": amplitude_b - amplitude_a, "|peak|": peak,
        "peak-to-peak": float(np.ptp(segment)), "RMS": rms,
    }
