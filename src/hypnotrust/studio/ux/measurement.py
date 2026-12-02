"""Measurements on inclusive, unfiltered sample intervals."""
import numpy as np


def measure_interval(time, values, a, b):
    if not 0 <= a <= b < len(values) or len(time) != len(values):
        raise ValueError("Invalid sample interval")
    segment = np.asarray(values[a:b + 1], dtype=float)
    if not np.all(np.isfinite(segment)):
        raise ValueError("Missing signal samples")
    dt = float(time[b] - time[a])
    return {
        "A (s)": float(time[a]), "B (s)": float(time[b]), "Δt (s)": dt,
        "A": float(segment[0]), "B": float(segment[-1]),
        "ΔV": float(segment[-1] - segment[0]), "|peak|": float(np.max(np.abs(segment))),
        "peak-to-peak": float(np.ptp(segment)), "RMS": float(np.sqrt(np.mean(segment ** 2))),
    }
