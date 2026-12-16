"""Interpretable window features, quality flags and recording-specific deviations."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import math

import numpy as np

from .scientific_integrity import measured_channels
from .signal_io import MAX_WINDOW_S, MAX_WINDOW_SAMPLES, read_interval
from .spectral import band_power, spectral_entropy, welch, welch_rows

DEFAULT_QUALITY = {
    "window": 5.0,
    "flat_uv": 0.4,
    "clipped_fraction": 0.04,
    "amplitude_uv": 500.0,
    "jump_uv": 150.0,
    "hf_fraction": 0.55,
    "line_fraction": 0.22,
    "line_hz": 50.0,
    "variance_ratio": 12.0,
}
METRICS = ("rms", "relative_delta", "band_entropy", "variance")
MAX_WINDOWS = 24_000
MIN_BASELINE = 10
SAMPLE_ROUNDING = "nearest-ties-to-even-half-open-v1"


def validate_quality(config: dict) -> dict:
    try:
        values = {key: float(config[key]) for key in DEFAULT_QUALITY}
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError("invalid_thresholds") from error
    if not all(math.isfinite(x) and x > 0 for x in values.values()):
        raise ValueError("invalid_thresholds")
    if (not 1 <= values["window"] <= 30 or values["line_hz"] not in (50, 60)
        or any(values[key] > 1 for key in ("clipped_fraction", "hf_fraction", "line_fraction"))
        or values["variance_ratio"] <= 1):
        raise ValueError("invalid_thresholds")
    return values


def _ratio(f, psd, low, high, total):
    power = band_power(f, psd, low, high)
    return power / total if power is not None and total else None


def measure_window(values, fs: float, limits: tuple[float, float], line_hz: float,
                   *, spectrum=None, bands: dict | None = None) -> dict:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    available = values[finite]
    row = {
        "invalid_fraction": float(1 - finite.mean()) if finite.size else 1.0,
        "range": None, "clipped_fraction": None, "peak": None, "jump": None,
        "variance": None, "rms": None, "hf_fraction": None, "line_fraction": None,
        "relative_delta": None, "band_entropy": None,
        "mains_unavailable_reason": "mains_invalid_samples" if not finite.all() else "mains_short_window",
    }
    if not available.size:
        return row
    lower, upper = limits
    tolerance = (upper - lower) / 65535
    row.update({
        "range": float(np.ptp(available)),
        "clipped_fraction": float(np.mean((available <= lower + tolerance) | (available >= upper - tolerance))),
        "peak": float(np.max(np.abs(available))),
        "variance": float(available.var()),
        "rms": float(np.sqrt(np.mean(available ** 2))),
    })
    if len(values) > 1 and (finite[1:] & finite[:-1]).any():
        valid_jumps = finite[1:] & finite[:-1]
        row["jump"] = float(np.max(np.abs(values[1:][valid_jumps] - values[:-1][valid_jumps])))
    if len(values) >= 8 and finite.all():
        f, psd = welch(values, fs) if spectrum is None else spectrum
        fmax = float(f[-1])
        limit = min(45.0, fmax)
        reference = band_power(f, psd, 0.5, limit)
        row["relative_delta"] = _ratio(f, psd, 0.5, 4, reference)
        row["band_entropy"] = spectral_entropy(f, psd, 0.5, limit)
        if bands:
            row["band_power"] = {name: band_power(f, psd, low, high) for name, (low, high) in bands.items()}
            row["relative_power"] = {
                name: (row["band_power"][name] / reference if reference and row["band_power"][name] is not None
                       and 0.5 <= low < high <= limit else None)
                for name, (low, high) in bands.items()
            }
        if limit >= 35:
            row["hf_fraction"] = _ratio(f, psd, 25, limit, reference)
        if line_hz + 1 <= fmax:
            total = band_power(f, psd, 0.5, min(line_hz + 5, fmax))
            row["line_fraction"] = _ratio(f, psd, line_hz - 1, line_hz + 1, total)
            row["mains_unavailable_reason"] = "mains_no_reference_power" if row["line_fraction"] is None else None
        else:
            row["mains_unavailable_reason"] = "mains_band_unavailable"
    return row


def _event(row: dict, method: str, value: float, threshold: dict, severity: str = "review") -> dict:
    if "sample_support" in row:
        threshold = threshold | {"sample_support": row["sample_support"]}
    return {k: row[k] for k in ("channel", "start", "end")} | {
        "method": method, "value": float(value), "threshold": threshold, "severity": severity,
    }


def window_count(start: float, stop: float, span: float) -> int:
    return int((Decimal(str(stop)) - Decimal(str(start))) // Decimal(str(span)))


def measure_block(edf, channels: list[dict], start: float, span: float, first: int, count: int,
                  line_hz: float, bands: dict | None = None) -> list[dict]:
    """Measure exact, non-overlapping native-rate windows on one common grid."""
    rows = []
    grid_start, grid_span = Decimal(str(start)), Decimal(str(span))
    for channel in channels:
        fs = channel["fs"]
        per_read = min(int(MAX_WINDOW_S // span), int(MAX_WINDOW_SAMPLES / (span * fs)))
        if per_read < 1:
            raise ValueError("invalid_window")
        for i in range(first, first + count, per_read):
            n = min(per_read, first + count - i)
            times = [float(grid_start + j * grid_span) for j in range(i, i + n + 1)]
            reading = read_interval(edf, channel, times[0], times[-1])
            origin = round(reading.time[0] * fs)
            edges = [round(x * fs) - origin for x in times]
            if edges[0] != 0 or edges[-1] != len(reading.values):
                raise ValueError("invalid_window")
            lengths = set(b - a for a, b in zip(edges, edges[1:]))
            spectra = None
            if len(lengths) == 1 and (samples := next(iter(lengths))) >= 8:
                block = reading.values[edges[0]:edges[-1]]
                if len(block) == n * samples and np.isfinite(block).all():
                    f, densities = welch_rows(block.reshape(n, samples), fs)
                    spectra = f, densities
            for j, (left, right) in enumerate(zip(edges, edges[1:])):
                spectrum = (spectra[0], spectra[1][j]) if spectra is not None else None
                features = measure_window(reading.values[left:right], fs, reading.physical_limits,
                                          line_hz, spectrum=spectrum, bands=bands)
                first_index, stop_index = origin + left, origin + right
                sample_support = {
                    "requested_start_s": times[j], "requested_end_s": times[j + 1],
                    "sample_start_s": first_index / fs, "sample_end_s": stop_index / fs,
                    "sample_start_index": first_index, "sample_end_index_exclusive": stop_index,
                    "sampling_frequency_hz": fs, "rounding": SAMPLE_ROUNDING,
                }
                rows.append(features | {"channel": channel["index"], "start": times[j],
                                         "end": times[j + 1], "unit": reading.unit, "sample_support": sample_support})
    return rows


def quality_flags(rows: list[dict], config: dict) -> list[dict]:
    """Apply one baseline per channel over the entire requested interval."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["channel"]].append(row)
    flags = []
    for group in groups.values():
        variance = [row["variance"] for row in group if row["variance"] is not None and row["invalid_fraction"] == 0]
        median = float(np.median(variance)) if len(variance) >= MIN_BASELINE else None
        for row in group:
            if row["invalid_fraction"] > 0:
                flags.append(_event(row, "invalid", row["invalid_fraction"], {"limit": 0, "unit": "fraction"}))
            if row["unit"] != "µV":
                continue
            if row["range"] is not None and row["range"] <= config["flat_uv"]:
                flags.append(_event(row, "flatline", row["range"], {"limit": config["flat_uv"], "unit": "µV"}))
            measures = (
                ("clipping", "clipped_fraction", "clipped_fraction", "fraction"),
                ("amplitude", "peak", "amplitude_uv", "µV"),
                ("jump", "jump", "jump_uv", "µV"),
                ("high_frequency", "hf_fraction", "hf_fraction", "fraction"),
                ("mains", "line_fraction", "line_fraction", "fraction"),
            )
            for method, metric, limit, unit in measures:
                if row[metric] is not None and row[metric] > config[limit]:
                    detail = {"limit": config[limit], "unit": unit}
                    if method == "mains":
                        detail["frequency_hz"] = config["line_hz"]
                    flags.append(_event(row, method, row[metric], detail))
            if median and row["variance"] is not None and row["variance"] / median > config["variance_ratio"]:
                flags.append(_event(row, "variance", row["variance"] / median,
                                    {"limit": config["variance_ratio"], "unit": "ratio", "baseline": median}))
    return flags


def mains_coverage(rows: list[dict], config: dict) -> list[dict]:
    """Summarize availability at the frequency assessed in this QC revision."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["channel"]].append(row)
    coverage = []
    for channel, group in sorted(groups.items()):
        measurements = [row["line_fraction"] for row in group if row["line_fraction"] is not None]
        reasons = Counter(row.get("mains_unavailable_reason") or "mains_coverage_unrecorded"
                          for row in group if row["line_fraction"] is None)
        above = sum(value > config["line_fraction"] for value in measurements)
        coverage.append({
            "channel": channel, "frequency_hz": config["line_hz"], "threshold_fraction": config["line_fraction"],
            "windows": len(group), "assessed_windows": len(measurements), "above_threshold_windows": above,
            "at_or_below_threshold_windows": len(measurements) - above,
            "unavailable_windows": sum(reasons.values()), "unavailable_reasons": dict(reasons),
        })
    return coverage


def scan(edf, channels: list[dict], start: float, stop: float, config: dict) -> tuple[dict, list[dict]]:
    config = validate_quality(config)
    span = config["window"]
    if not channels or not math.isfinite(start) or not math.isfinite(stop) or not 0 <= start < stop <= edf.duration:
        raise ValueError("invalid_window")
    count = window_count(start, stop, span)
    if count < 1:
        raise ValueError("short_window")
    if count * len(channels) > MAX_WINDOWS:
        raise ValueError("scan_size")
    rows = measure_block(edf, channels, start, span, 0, count, config["line_hz"])
    flags = quality_flags(rows, config)
    return {"measured_intervals_by_channel": measured_channels(rows, edf.duration),
            "features": rows, "scan_start": start, "scan_end": start + count * span,
            "requested_start": start, "requested_end": stop,
            "window_count": len(rows), "flag_count": len(flags), "mains_coverage": mains_coverage(rows, config)}, flags


def deviations(rows: list[dict], threshold: float, stages: list[dict] | None = None,
               min_confidence: float = 0.6, artifact_windows: set | None = None) -> tuple[dict, list[dict]]:
    if not math.isfinite(threshold) or threshold <= 0 or not 0 <= min_confidence <= 1:
        raise ValueError("invalid_thresholds")
    groups = defaultdict(list)
    epochs = {epoch["start"]: epoch for epoch in stages or ()}
    excluded = 0
    for row in rows:
        stage = "all"
        if stages is not None:
            start = math.floor(row["start"] / 30) * 30
            epoch = epochs.get(start)
            if (not epoch or row["end"] > start + 30 or epoch["stage"] == "Unknown"
                or epoch.get("confidence", 1) < min_confidence):
                excluded += 1
                continue
            stage = epoch["stage"]
        if row["invalid_fraction"] == 0:
            groups[(row["channel"], stage)].append(row)
        else:
            excluded += 1
    flags = []
    baselines = []
    artifact_windows = artifact_windows or set()
    for (channel, stage), windows in groups.items():
        for metric in METRICS:
            eligible = [row for row in windows if row[metric] is not None]
            reference = [row[metric] for row in eligible
                         if (row["channel"], row["start"], row["end"]) not in artifact_windows]
            if len(reference) < MIN_BASELINE:
                baselines.append({"channel": channel, "stage": stage, "metric": metric,
                                  "n": len(reference), "status": "insufficient"})
                continue
            median = float(np.median(reference))
            mad = float(np.median(np.abs(np.asarray(reference) - median)))
            baselines.append({"channel": channel, "stage": stage, "metric": metric,
                              "n": len(reference), "median": median, "mad": mad,
                              "status": "ok" if mad > 0 else "zero_mad"})
            if mad == 0:
                continue
            for row in eligible:
                if (row["channel"], row["start"], row["end"]) in artifact_windows:
                    continue
                z = (row[metric] - median) / (1.4826 * mad)
                if math.isfinite(z) and abs(z) > threshold:
                    flags.append(_event(row, f"deviation_{metric}", z,
                                        {"limit": threshold, "unit": "robust z", "measured": row[metric],
                                         "median": median, "mad": mad, "stage": stage,
                                         "measured_unit": row["unit"] if metric == "rms" else
                                         (f"{row['unit']}²" if metric == "variance" else "fraction")}))
    return {"baselines": baselines, "excluded_windows": excluded,
            "artifact_windows": len(artifact_windows), "flag_count": len(flags)}, flags
