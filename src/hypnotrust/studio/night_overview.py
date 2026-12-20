"""Night at a glance: hypnodensity, whole-night multitaper spectrogram and AASM night metrics.

Display and derived numbers only. The stage probabilities come from the frozen models as they
already are (Temporal V2 raw, V3b calibrated, Temporal V3 temperature-scaled HGB before HMM);
nothing is fitted, decoded again or re-evaluated here. Research use; not clinically validated.
"""

from __future__ import annotations

import math

import numpy as np

EPOCH_S = 30.0
# Top to bottom, as in the hypnogram.
UI_STAGES = ("Wake", "REM", "N1", "N2", "N3")
SLEEP = ("N1", "N2", "N3", "REM")
# R&K (Sleep-EDF) and short codes onto AASM names. S3 and S4 merge into N3; MT and "?" are Unknown.
STAGE_NAMES = {
    "W": "Wake", "WAKE": "Wake", "SLEEP-S0": "Wake", "S0": "Wake",
    "N1": "N1", "S1": "N1", "SLEEP-S1": "N1",
    "N2": "N2", "S2": "N2", "SLEEP-S2": "N2",
    "N3": "N3", "S3": "N3", "S4": "N3", "SLEEP-S3": "N3", "SLEEP-S4": "N3",
    "R": "REM", "REM": "REM", "SLEEP-REM": "REM",
}
PERSISTENT_EPOCHS = 20  # 10 consecutive minutes of sleep
SPECTROGRAM_REVISION = "night-multitaper/1"
METRICS_REVISION = "night-metrics-aasm/1"


def aasm_stage(label) -> str:
    """AASM stage name for a label; anything unscorable (MT, ?, missing) is ``Unknown``."""
    if label is None:
        return "Unknown"
    return STAGE_NAMES.get(str(label).strip().upper(), "Unknown")


def hypnodensity(epochs: list[dict], probabilities, stage_order, source: str | None = None) -> dict:
    """Per-epoch stage probabilities in UI order on a 30 s grid; missing epochs stay empty (None)."""
    matrix = np.asarray(probabilities, dtype=float)
    order = [aasm_stage(name) for name in stage_order]
    if (matrix.ndim != 2 or len(matrix) != len(epochs) or matrix.shape[1] != len(order) or not len(epochs)
            or not np.isfinite(matrix).all() or np.abs(matrix.sum(axis=1) - 1).max() > 1e-6
            or sorted(order) != sorted(UI_STAGES)):
        raise ValueError("hypnodensity_invalid")
    starts = [float(epoch["start"]) for epoch in epochs]
    first, last = min(starts), max(starts)
    grid = [first + EPOCH_S * i for i in range(int(round((last - first) / EPOCH_S)) + 1)]
    slot = {int(round((start - first) / EPOCH_S)): row for row, start in enumerate(starts)}
    p = {stage: [None] * len(grid) for stage in UI_STAGES}
    stage, confidence = [None] * len(grid), [None] * len(grid)
    for index, row in slot.items():
        for column, name in enumerate(order):
            p[name][index] = float(matrix[row, column])
        stage[index] = epochs[row].get("stage")
        confidence[index] = epochs[row].get("confidence")
    return {"start": grid, "stage_order": list(UI_STAGES), "p": p, "stage": stage, "confidence": confidence,
            "source": source}


def _dpss(n: int, nw: float, k: int) -> np.ndarray:
    from scipy.signal.windows import dpss

    return np.atleast_2d(dpss(n, nw, k))


def night_spectrogram(values, fs: float, *, window_s: float = 30.0, step_s: float = 30.0, fmax: float = 25.0,
                      nw: float = 3.0, chunk: int = 256):
    """Multitaper power in dB re 1 unit²/Hz: one column per window, windows start at 0, step_s apart.

    DPSS tapers with time-bandwidth ``nw`` and K = 2·nw − 1, each window's mean removed, the K
    taper periodograms averaged (one-sided density).
    """
    values = np.asarray(values, dtype=float)
    n = int(round(window_s * fs))
    step = int(round(step_s * fs))
    if n <= 0 or step <= 0 or len(values) < n:
        raise ValueError("short_window")
    k = int(2 * nw - 1)
    tapers = _dpss(n, nw, k)
    frequencies = np.fft.rfftfreq(n, 1 / fs)
    keep = frequencies <= fmax
    windows = np.lib.stride_tricks.sliding_window_view(values, n)[::step]
    power = np.empty((len(windows), int(keep.sum())))
    for begin in range(0, len(windows), chunk):
        block = windows[begin:begin + chunk]
        block = block - block.mean(axis=1, keepdims=True)
        spectrum = np.fft.rfft(block[:, None, :] * tapers[None, :, :], axis=-1)[..., keep]
        density = (np.abs(spectrum) ** 2).mean(axis=1) / fs
        density[:, 1:] *= 2  # one-sided; DC is not doubled (Nyquist is above fmax)
        power[begin:begin + chunk] = density
    starts = np.arange(len(windows)) * step / fs
    with np.errstate(divide="ignore"):
        decibels = 10 * np.log10(np.maximum(power, 1e-12))
    return starts, frequencies[keep], decibels.T


def decimate_columns(decibels: np.ndarray, starts: np.ndarray, limit: int = 1500):
    """Average adjacent columns (in power) so the image has at most ``limit`` columns; display only."""
    columns = decibels.shape[1]
    if columns <= limit:
        return starts, decibels
    factor = math.ceil(columns / limit)
    usable = columns // factor * factor
    power = 10 ** (decibels[:, :usable] / 10)
    merged = power.reshape(decibels.shape[0], -1, factor).mean(axis=2)
    return starts[:usable:factor], 10 * np.log10(merged)


def colour_limits(decibels: np.ndarray, low: float = 2, high: float = 98) -> tuple[float, float]:
    finite = decibels[np.isfinite(decibels)]
    return (float(np.percentile(finite, low)), float(np.percentile(finite, high))) if finite.size else (0.0, 1.0)


def whole_channel(path, channel: dict):
    """The whole channel in physical units (electrical channels in µV) with its sampling rate and unit."""
    from .signal_io import _unit_pair, open_edf

    from pathlib import Path

    edf = open_edf(Path(path))
    signal = edf.signals[channel["index"]]
    unit, scale = _unit_pair(signal.physical_dimension, channel["kind"])
    return np.asarray(signal.data, dtype=float) * scale, float(signal.sampling_frequency), unit


def model_key(settings: dict) -> str:
    """Which frozen model produced a saved staging run: ``t3``, ``v3b`` or ``v2``."""
    return "t3" if settings.get("model") == "t3" else "v3b" if settings.get("calibration") else "v2"


def saved_probabilities(history: list[dict]) -> dict[str, dict]:
    """Latest complete staging run per model that kept its probabilities (history is newest first)."""
    found = {}
    for row in history:
        result = row.get("result") or {}
        if row.get("kind") != "staging" or row.get("status") != "complete" or "probabilities" not in result:
            continue
        found.setdefault(model_key(row.get("settings") or {}), row)
    return found


def _period(epochs: list[dict], lights, epoch_s: float) -> tuple[str, float, float]:
    if lights is not None:
        return "lights", float(lights[0]), float(lights[1])
    staged = [float(e["start"]) for e in epochs if aasm_stage(e.get("stage")) != "Unknown"]
    if not staged:
        raise ValueError("no_staged_epochs")
    return "recording", min(staged), max(staged) + epoch_s


def common_period(series: list[list[dict]], epoch_s: float = EPOCH_S) -> tuple[float, float] | None:
    """The stretch every series staged (first to last staged epoch of each, intersected)."""
    spans = [_period(epochs, None, epoch_s)[1:] for epochs in series if epochs]
    if not spans:
        return None
    begin, end = max(s[0] for s in spans), min(s[1] for s in spans)
    return (begin, end) if end > begin else None


def _runs(flags: list[bool]) -> int:
    return sum(1 for i, flag in enumerate(flags) if flag and (i == 0 or not flags[i - 1]))


def _label_metrics(stages: list[str], epoch_s: float) -> dict:
    minutes = epoch_s / 60
    sleep = [s in SLEEP for s in stages]
    tib = len(stages) * minutes
    tst = sum(sleep) * minutes
    out = {"tib_min": tib, "tst_min": tst, "se_pct": 100 * tst / tib if tib else None,
           "unknown_epochs": stages.count("Unknown"), "unknown_min": stages.count("Unknown") * minutes,
           "sol_min": None, "persistent_sol_min": None, "waso_min": None, "rem_latency_min": None,
           "awakenings": 0}
    for stage in SLEEP:
        out[f"{stage.lower()}_min"] = stages.count(stage) * minutes
        out[f"{stage.lower()}_pct_tst"] = 100 * stages.count(stage) * minutes / tst if tst else None
    known = [s for s in stages if s != "Unknown"]
    out["stage_shifts"] = sum(1 for a, b in zip(known, known[1:]) if a != b)
    if not any(sleep):
        return out
    onset = sleep.index(True)
    final = len(sleep) - 1 - sleep[::-1].index(True)
    out["sol_min"] = onset * minutes
    persistent = next((i for i in range(len(sleep) - PERSISTENT_EPOCHS + 1)
                       if all(sleep[i:i + PERSISTENT_EPOCHS])), None)
    out["persistent_sol_min"] = None if persistent is None else persistent * minutes
    after = stages[onset:final + 1]
    out["waso_min"] = after.count("Wake") * minutes
    out["awakenings"] = _runs([s == "Wake" for s in after])
    if "REM" in stages[onset:]:
        out["rem_latency_min"] = (stages.index("REM", onset) - onset) * minutes
    return out


def _probability_metrics(rows: list[dict | None], epoch_s: float) -> dict:
    minutes = epoch_s / 60
    present = [row for row in rows if row is not None]
    tib = len(rows) * minutes
    out = {"covered_epochs": len(present), "tib_min": tib}
    if not present:
        return out
    tst = sum(1 - row["Wake"] for row in present) * minutes
    out |= {"tst_min": tst, "se_pct": 100 * tst / tib if tib else None}
    for stage in SLEEP:
        expected = sum(row[stage] for row in present) * minutes
        out[f"{stage.lower()}_min"] = expected
        out[f"{stage.lower()}_pct_tst"] = 100 * expected / tst if tst else None
    asleep = [row is not None and 1 - row["Wake"] > 0.5 for row in rows]
    if any(asleep):
        onset = asleep.index(True)
        final = len(asleep) - 1 - asleep[::-1].index(True)
        out["sol_min"] = onset * minutes
        out["waso_min"] = sum(row["Wake"] for row in rows[onset:final + 1] if row is not None) * minutes
    return out


def night_metrics(epochs: list[dict], hypnodensity: dict | None = None, *, lights=None,
                  epoch_s: float = EPOCH_S, period_label: str | None = None) -> dict:
    """AASM summary over the analysis period, from hard labels and (optionally) from probabilities.

    Period: lights-off → lights-on when given, else first → last staged epoch. Epochs inside the
    period with no label (not staged, MT, ?) count as Unknown: in TIB, never in TST.
    """
    period, begin, end = _period(epochs, lights, epoch_s)
    period = period_label or period
    slots = max(0, int(round((end - begin) / epoch_s)))
    by_start = {int(round((float(e["start"]) - begin) / epoch_s)): aasm_stage(e.get("stage")) for e in epochs}
    stages = [by_start.get(i, "Unknown") for i in range(slots)]
    result = {"revision": METRICS_REVISION, "period": period, "period_s": [begin, end], "epoch_s": epoch_s,
              "labels": _label_metrics(stages, epoch_s),
              "rules": {"tst": "N1+N2+N3+REM epochs", "sol": "period start to first epoch of any sleep stage",
                        "persistent_sol": "period start to first 10 consecutive minutes of sleep",
                        "waso": "Wake from sleep onset to final awakening",
                        "se": "TST / TIB x 100", "rem_latency": "sleep onset to first REM epoch",
                        "rk_mapping": "R&K S3 and S4 merged into N3; MT and ? are Unknown, outside TST",
                        "probabilities": "expected minutes = sum p(stage) x epoch; expected TST = sum (1 - p(Wake)) "
                                         "x epoch; sleep onset = first epoch with p(sleep) > 0.5"}}
    if hypnodensity is not None:
        first = hypnodensity["start"][0] if hypnodensity["start"] else 0.0
        index = {int(round((s - first) / epoch_s)): i for i, s in enumerate(hypnodensity["start"])}
        rows = []
        for slot in range(slots):
            i = index.get(int(round((begin + slot * epoch_s - first) / epoch_s)))
            row = None if i is None else {stage: hypnodensity["p"][stage][i] for stage in UI_STAGES}
            rows.append(None if row is None or row["Wake"] is None else row)
        result["probabilities"] = _probability_metrics(rows, epoch_s)
    return result


METRIC_ROWS = (("tib_min", "nag_m_tib", None), ("tst_min", "nag_m_tst", None), ("sol_min", "nag_m_sol", None),
               ("persistent_sol_min", "nag_m_persistent_sol", None), ("waso_min", "nag_m_waso", None),
               ("se_pct", "nag_m_se", None), ("rem_latency_min", "nag_m_rem_latency", None),
               ("n1_min", "nag_m_n1", "n1_pct_tst"), ("n2_min", "nag_m_n2", "n2_pct_tst"),
               ("n3_min", "nag_m_n3", "n3_pct_tst"), ("rem_min", "nag_m_rem", "rem_pct_tst"),
               ("awakenings", "nag_m_awakenings", None), ("stage_shifts", "nag_m_shifts", None),
               ("unknown_min", "nag_m_unknown", None))
SOURCE_ORDER = ("expert", "v2", "v3b", "t3")
SPECTROGRAM_PARAMETERS = {"revision": SPECTROGRAM_REVISION, "method": "multitaper, DPSS", "nw": 3, "tapers": 5,
                          "window_s": 30.0, "step_s": 30.0, "fmax_hz": 25.0, "resolution_hz": 0.2,
                          "unit": "dB re 1 uV^2/Hz", "colour_limits": "2nd-98th percentile of the night"}
RESEARCH_LABEL = "Research result. Not clinically validated and not for diagnosis."


def compare_sources(expert: list[dict] | None, runs: dict[str, dict]) -> dict:
    """Night metrics for the expert hypnogram and each saved model run, over one shared period.

    Lights-off/on from a V3 lights run when there is one; otherwise, with more than one source, the
    stretch every source staged (so the columns compare the same epochs); otherwise that source's own
    first-to-last staged epoch.
    """
    lights, label = None, None
    lit = [saved["settings"]["v3_lights_s"] for saved in runs.values() if (saved.get("settings") or {}).get("v3_lights_s")]
    if lit:
        lights = (float(lit[0][0]), float(lit[0][1]))
    elif len(runs) + bool(expert) > 1:
        lights = common_period([expert or []] + [saved["result"]["epochs"] for saved in runs.values()])
        label = "common" if lights else None
    sources, densities = {}, {}
    if expert:
        sources["expert"] = night_metrics(expert, lights=lights, period_label=label)
    for key in SOURCE_ORDER[1:]:
        if key not in runs:
            continue
        result = runs[key]["result"]
        densities[key] = hypnodensity(result["epochs"], result["probabilities"], result["stage_order"], key)
        sources[key] = night_metrics(result["epochs"], densities[key], lights=lights, period_label=label)
    period = next(iter(sources.values()))["period"] if sources else None
    return {"sources": sources, "densities": densities, "period": period,
            "period_s": next(iter(sources.values()))["period_s"] if sources else None}


def night_report(history: list[dict], expert: list[dict] | None) -> dict | None:
    """The report section: metrics per source, provenance, spectrogram parameters and one hypnodensity."""
    runs = saved_probabilities(history)
    if not runs and not expert:
        return None
    compared = compare_sources(expert, runs)
    provenance = {}
    for key, saved in runs.items():
        result = saved["result"]
        provenance[key] = {"model": result.get("model"), "model_artifacts": result.get("model_artifacts"),
                           "research_only": bool(result.get("research_only")), "analysis": saved.get("id"),
                           "created": saved.get("created"), "v3_input": result.get("v3_input"),
                           "probabilities": ("temperature-scaled HGB, before HMM decoding" if key == "t3"
                                             else "calibrated (V3b)" if key == "v3b" else "Temporal V2 raw")}
    shown = next((key for key in ("t3", "v3b", "v2") if key in compared["densities"]), None)
    density = None
    if shown:
        raw = compared["densities"][shown]
        density = {"source": shown, "start": raw["start"],
                   "p": {s: [None if v is None else round(v, 3) for v in raw["p"][s]] for s in UI_STAGES}}
    return {"revision": METRICS_REVISION, "research_label": RESEARCH_LABEL, "period": compared["period"],
            "period_s": compared["period_s"], "metrics": compared["sources"], "provenance": provenance,
            "spectrogram": SPECTROGRAM_PARAMETERS, "hypnodensity": density,
            "rk_mapping": "Sleep-EDF is scored by R&K; S3 and S4 are merged into N3; MT and ? are Unknown, outside TST"}