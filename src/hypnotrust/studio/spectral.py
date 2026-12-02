"""Exploratory spectral methods. The frozen staging pipeline is independent."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal


DEFAULT_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def valid_bands(bands: object) -> dict[str, tuple[float, float]]:
    if not isinstance(bands, dict) or set(bands) != set(DEFAULT_BANDS):
        raise ValueError("invalid_bands")
    result = {}
    last = 0.0
    for name in DEFAULT_BANDS:
        try:
            low, high = map(float, bands[name])
        except (ValueError, TypeError) as error:
            raise ValueError("invalid_bands") from error
        if not (math.isfinite(high) and 0 < low < high <= 150 and low >= last):
            raise ValueError("invalid_bands")
        result[name] = (low, high)
        last = high
    return result


def _validate(values, fs: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("invalid_sampling")
    if values.ndim != 1 or len(values) < 8:
        raise ValueError("short_window")
    if not np.isfinite(values).all():
        raise ValueError("invalid_signal")
    return values


def process(values, fs: float, bandpass: tuple[float, float] | None = None,
            notch: float | None = None) -> np.ndarray:
    if bandpass is None and notch is None:
        return np.asarray(values)
    result = _validate(values, fs)
    sections = []
    if bandpass is not None:
        low, high = bandpass
        if not (0 < low < high < fs / 2):
            raise ValueError("filter_nyquist")
        sections.append(signal.butter(4, bandpass, btype="bandpass", fs=fs, output="sos"))
    if notch is not None:
        if not (0 < notch < fs / 2):
            raise ValueError("filter_nyquist")
        b, a = signal.iirnotch(notch, 30, fs=fs)
        sections.append(signal.tf2sos(b, a))
    try:
        return signal.sosfiltfilt(np.concatenate(sections), result)
    except ValueError as error:
        raise ValueError("filter_too_short") from error


def fft(values, fs: float) -> tuple[np.ndarray, np.ndarray]:
    values = _validate(values, fs)
    taper = signal.get_window("hann", len(values))
    amplitude = np.abs(np.fft.rfft(signal.detrend(values, type="constant") * taper)) / taper.sum()
    amplitude[1: -1 if len(values) % 2 == 0 else None] *= 2
    return np.fft.rfftfreq(len(values), 1 / fs), amplitude


def welch(values, fs: float) -> tuple[np.ndarray, np.ndarray]:
    values = _validate(values, fs)
    return welch_rows(values, fs)


def welch_rows(values: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Same Welch estimator independently along the last axis."""
    nperseg = min(values.shape[-1], max(8, round(4 * fs)))
    return signal.welch(values, fs=fs, window="hann", nperseg=nperseg,
                        noverlap=nperseg // 2, scaling="density", detrend="constant")


def spectrogram(values, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = _validate(values, fs)
    nperseg = min(len(values), max(8, round(2 * fs)))
    f, t, density = signal.spectrogram(values, fs=fs, window="hann", nperseg=nperseg,
                                      noverlap=nperseg // 2, scaling="density",
                                      detrend="constant", mode="psd")
    return f, t, density


def band_power(f: np.ndarray, density: np.ndarray, low: float, high: float) -> float | None:
    if not (len(f) >= 2 and f[0] <= low < high <= f[-1] + 1e-10):
        return None
    left, right = f.searchsorted((low, high))
    if right < len(f) and f[left] == low and f[right] == high:
        # Exact bins have the same endpoints as interpolation without copying the grid.
        return float(np.trapezoid(density[left:right + 1], f[left:right + 1]))
    inner = (f > low) & (f < high)
    grid = np.r_[low, f[inner], high]
    values = np.r_[np.interp(low, f, density), density[inner], np.interp(high, f, density)]
    return float(np.trapezoid(values, grid))


def spectral_entropy(f: np.ndarray, density: np.ndarray, low: float, high: float) -> float | None:
    within = density[(f >= low) & (f <= high)]
    if within.size < 2 or not (within.sum() > 0):
        return None
    probabilities = within[within > 0] / within.sum()
    return float(-np.sum(probabilities * np.log(probabilities)) / np.log(within.size))


def describe(values, fs: float, bands=None) -> tuple[dict, np.ndarray, np.ndarray]:
    values = _validate(values, fs)
    settings = valid_bands(bands if bands is not None else DEFAULT_BANDS)
    f, density = welch(values, fs)
    ceiling = min(45.0, float(f[-1]))
    reference = band_power(f, density, 0.5, ceiling)
    valid = (f >= 0.5) & (f <= ceiling)
    positive_peak = bool(np.any(density[valid] > 0))
    stats = {
        "samples": len(values),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "rms": float(np.sqrt(np.mean(values ** 2))),
        "dominant_hz": float(f[valid][np.argmax(density[valid])]) if positive_peak else None,
        "spectral_entropy": spectral_entropy(f, density, 0.5, ceiling),
        "reference_hz": [0.5, ceiling] if reference is not None else None,
        "band_power": {},
        "relative_power": {},
    }
    for name, (low, high) in settings.items():
        power = band_power(f, density, low, high)
        stats["band_power"][name] = power
        stats["relative_power"][name] = (
            power / reference if reference and power is not None and low >= 0.5 and high <= ceiling else None
        )
    return stats, f, density


def display_indices(size: int, limit: int = 4500) -> np.ndarray:
    """Limit plotted points without altering any analysis samples."""
    if size <= limit:
        return np.arange(size)
    return np.linspace(0, size - 1, limit, dtype=int)
