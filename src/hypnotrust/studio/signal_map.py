"""Signal Map: where each recorded channel sits on a 10-20 head schematic, what it measures,
and per-epoch quality and band powers.

Everything is derived from the EDF channel labels and header (sampling rate, physical range),
so other montages arrange themselves. Bipolar derivations are pairs of electrodes, drawn as
lines, never as one point. No topographic interpolation is made: two EEG derivations cannot
support a scalp map. Research tool, not a clinical montage review.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .quality import DEFAULT_QUALITY, measure_window
from .signal_io import read_window

EPOCH_S = 30
# Same relative band-power definition as the staging models' Baseline v1 features
# (core.feature_extraction.BANDS and _relative_bandpowers: Welch, 4 s segments, total 0.5-30 Hz).
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0), "sigma": (12.0, 16.0), "beta": (16.0, 30.0)}
MIN_BAND_FS = 2 * BANDS["beta"][1]  # Nyquist must exceed the 30 Hz upper edge

# Schematic top view, nose up, head radius 1. Positions follow the 10-20 layout qualitatively.
POSITIONS: dict[str, tuple[float, float]] = {
    "Fp1": (-0.29, 0.88), "Fpz": (0.0, 0.92), "Fp2": (0.29, 0.88),
    "F7": (-0.74, 0.54), "F3": (-0.38, 0.47), "Fz": (0.0, 0.46), "F4": (0.38, 0.47), "F8": (0.74, 0.54),
    "T3": (-0.92, 0.0), "C3": (-0.46, 0.0), "Cz": (0.0, 0.0), "C4": (0.46, 0.0), "T4": (0.92, 0.0),
    "T5": (-0.74, -0.54), "P3": (-0.38, -0.47), "Pz": (0.0, -0.46), "P4": (0.38, -0.47), "T6": (0.74, -0.54),
    "O1": (-0.29, -0.88), "Oz": (0.0, -0.92), "O2": (0.29, -0.88),
    "M1": (-1.12, -0.28), "M2": (1.12, -0.28),
    "E1": (-0.55, 1.22), "E2": (0.55, 1.22), "Chin": (0.0, 1.45),
}
ON_SCALP = tuple(name for name in POSITIONS if name not in ("M1", "M2", "E1", "E2", "Chin"))
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6", "A1": "M1", "A2": "M2", "LOC": "E1", "ROC": "E2",
           "FPZ": "Fpz", "FP1": "Fp1", "FP2": "Fp2"}
_CANON = {name.upper(): name for name in POSITIONS} | {k.upper(): v for k, v in ALIASES.items()}


def electrodes(label: str, kind: str) -> tuple[str, ...]:
    """Electrodes of a channel from its EDF label: two for a bipolar derivation, one for a single site."""
    text = re.sub(r"^(EEG|EOG|EMG|ECG)\s+", "", label.strip(), flags=re.I)
    parts = [p.strip().upper() for p in re.split(r"\s*[-–]\s*", text) if p.strip()]
    found = tuple(_CANON[p] for p in parts if p in _CANON)
    if len(found) == len(parts) and found:
        return found
    if kind == "EOG" and re.search(r"horiz", label, re.I):
        return ("E1", "E2")
    if kind == "EMG" and re.search(r"chin|submental|ment", label, re.I):
        return ("Chin",)
    return ()


def _region(names: tuple[str, ...]) -> set[str]:
    return {re.sub(r"[0-9z]+$", "", name) for name in names if name in ON_SCALP}


def describe_channel(channel: dict) -> dict:
    """What the channel measures and which sleep features it shows best (textbook knowledge, keys for i18n)."""
    kind, fs = channel["kind"], float(channel["fs"])
    sites = electrodes(channel["label"], kind)
    if kind == "EEG":
        regions = _region(sites)
        features = []
        if regions & {"Fp", "F"}:
            features += ["sm_feature_slow_waves", "sm_feature_k_complexes"]
        if "C" in regions:
            features += ["sm_feature_spindles", "sm_feature_k_complexes"]
        if regions & {"O", "P"}:
            features += ["sm_feature_alpha"]
        if "P" in regions:  # fast spindles are centro-parietal
            features += ["sm_feature_spindles"]
        measures = "sm_measures_eeg_bipolar" if len(sites) == 2 else "sm_measures_eeg"
    elif kind == "EOG":
        features, measures = ["sm_feature_rem", "sm_feature_sem", "sm_feature_blinks"], "sm_measures_eog"
    elif kind == "EMG":
        features = ["sm_feature_atonia"]
        measures = "sm_measures_emg_envelope" if fs < 20 else "sm_measures_emg"
    else:
        features, measures = [], "sm_measures_other"
    bands_ok = kind in ("EEG", "EOG") and fs > MIN_BAND_FS
    return {"label": channel["label"], "kind": kind, "fs": fs, "unit": channel.get("unit", ""),
            "electrodes": list(sites), "bipolar": len(sites) == 2, "measures": measures,
            "features": list(dict.fromkeys(features)), "band_powers": bands_ok,
            "band_note": None if bands_ok or kind not in ("EEG", "EOG", "EMG") else "sm_band_low_rate"}


def relative_band_powers(values: np.ndarray, fs: float) -> dict[str, float] | None:
    """Relative power per band, as core.feature_extraction._relative_bandpowers computes it."""
    from scipy.signal import welch

    values = np.asarray(values, dtype=float)
    if fs <= MIN_BAND_FS or values.size < 4 * fs or not np.isfinite(values).all():
        return None
    f, psd = welch(values, fs=fs, nperseg=min(values.size, int(4 * fs)))
    total_mask = (f >= 0.5) & (f <= 30.0)
    total = np.trapezoid(psd[total_mask], f[total_mask])
    if not total > 0:
        return None
    out = {}
    for name, (low, high) in BANDS.items():
        mask = (f >= low) & (f < high)
        out[name] = float(np.trapezoid(psd[mask], f[mask]) / total)
    return out


def quality_flag(row: dict, kind: str, fs: float, config: dict = DEFAULT_QUALITY) -> str:
    """good / flat / clipped / noisy / unavailable / not_assessed, with the Studio's default quality thresholds."""
    if kind not in ("EEG", "EOG", "EMG"):
        return "not_assessed"
    if row.get("range") is None or row.get("invalid_fraction", 1) > 0:
        return "unavailable"
    if row["range"] < config["flat_uv"] and kind in ("EEG", "EOG"):
        return "flat"
    if row["range"] == 0:
        return "flat"
    if (row.get("clipped_fraction") or 0) > config["clipped_fraction"]:
        return "clipped"
    if kind in ("EEG", "EOG") and (
            (row.get("peak") or 0) > config["amplitude_uv"] or (row.get("jump") or 0) > config["jump_uv"]
            or (row.get("hf_fraction") or 0) > config["hf_fraction"]
            or (row.get("line_fraction") or 0) > config["line_fraction"]):
        return "noisy"
    return "good"


def epoch_snapshot(edf, channels: list[dict], start: float) -> list[dict]:
    """Quality flag and relative band powers of every channel in the 30 s epoch at ``start``."""
    rows = []
    for channel in channels:
        card = describe_channel(channel)
        if not math.isfinite(start) or start < 0 or start + EPOCH_S > edf.duration + 1e-9:
            raise ValueError("invalid_window")
        window = read_window(edf, channel, start, EPOCH_S)
        measured = measure_window(window.values, window.fs, window.physical_limits, DEFAULT_QUALITY["line_hz"])
        rows.append({"label": channel["label"], "kind": card["kind"], "fs": window.fs,
                     "quality": quality_flag(measured, card["kind"], window.fs),
                     "range": measured.get("range"), "rms": measured.get("rms"),
                     "bands": relative_band_powers(window.values, window.fs) if card["band_powers"] else None})
    return rows
