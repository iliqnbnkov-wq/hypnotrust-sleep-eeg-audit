"""Bounded, native-rate reads from continuous EDF and EDF+ recordings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
import math
import warnings

import edfio
import numpy as np

from .datasets import channel_kind

MAX_WINDOW_S = 300.0
MAX_WINDOW_SAMPLES = 600_000
ELECTRICAL_KINDS = {"EEG", "EOG", "EMG", "ECG"}
VOLTAGE_TO_UV = {"V": 1e6, "mV": 1e3, "uV": 1.0, "nV": 1e-3}
STAGE_ANNOTATIONS = {
    "Sleep stage W": "Wake", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
    "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM",
    "Sleep stage N1": "N1", "Sleep stage N2": "N2", "Sleep stage N3": "N3",
    "Sleep stage REM": "REM",
}


@dataclass(frozen=True)
class SignalWindow:
    time: np.ndarray
    values: np.ndarray
    fs: float
    unit: str
    native_unit: str
    physical_limits: tuple[float, float]


def _unit_pair(unit: str, kind: str) -> tuple[str, float]:
    native = unit.strip().replace("µ", "u").replace("μ", "u")
    if kind in ELECTRICAL_KINDS and native in VOLTAGE_TO_UV:
        return "µV", VOLTAGE_TO_UV[native]
    return unit.strip(), 1.0


def _header(path: Path) -> bytes:
    with path.open("rb") as source:
        header = source.read(256)
    if len(header) != 256 or header[:8].strip() != b"0":
        raise ValueError("corrupt_edf")
    if header[192:236].strip().startswith(b"EDF+D"):
        raise ValueError("discontinuous_edf")
    return header


def _read_edf(path: Path, header: bytes, *, lazy=True):
    try:
        # A partial data record or inconsistent header is rejected instead of truncated.
        with warnings.catch_warnings(record=True) as warnings_seen:
            warnings.simplefilter("always")
            edf = edfio.read_edf(path, lazy_load_data=lazy)
        for notice in warnings_seen:
            if "data record" in str(notice.message).casefold():
                # A header count of -1 is explicitly allowed by EDF.
                if (header[236:244].strip() != b"-1"
                    or "incomplete" in str(notice.message).casefold()):
                    raise ValueError("corrupt_edf")
    except (OSError, ValueError, IndexError, OverflowError, UnboundLocalError):
        # edfio 0.4.13 can leave sampling_frequency unset for a zero-duration signal header.
        # Release parser tracebacks and mappings before the caller removes a
        # rejected temporary EDF on Windows.
        edf = None
    if edf is None:
        raise ValueError("corrupt_edf")
    return edf


def open_edf(path: Path):
    edf = _read_edf(path, _header(path))
    if not edf.signals or not math.isfinite(edf.duration) or edf.duration <= 0:
        del edf
        raise ValueError("corrupt_edf")
    return edf


def inspect_edf(path: Path, overrides: dict[str, str]) -> tuple[float, list[dict]]:
    edf = open_edf(path)
    signal = None
    try:
        channels = []
        for index, signal in enumerate(edf.signals):
            fs = signal.sampling_frequency
            if not math.isfinite(fs) or fs <= 0:
                raise ValueError("invalid_sampling")
            if (not all(math.isfinite(v) for v in signal.physical_range)
                or signal.physical_range[0] >= signal.physical_range[1]):
                raise ValueError("corrupt_edf")
            label = signal.label.strip() or f"CH{index + 1}"
            channels.append({
                "index": index,
                "label": label,
                "kind": channel_kind(label, overrides),
                "fs": fs,
                "unit": signal.physical_dimension,
            })
        return edf.duration, channels
    finally:
        del signal, edf


def read_window(edf, channel: dict, start: float, length: float) -> SignalWindow:
    if not math.isfinite(length) or not 0 < length <= MAX_WINDOW_S:
        raise ValueError("invalid_window")
    return read_interval(edf, channel, start, min(start + length, edf.duration))


def read_interval(edf, channel: dict, start: float, stop: float, *, inside: bool = False) -> SignalWindow:
    if (not math.isfinite(start) or not math.isfinite(stop) or not 0 <= start < stop <= edf.duration
            or stop - start > MAX_WINDOW_S + 1e-10 or not 0 <= channel["index"] < len(edf.signals)):
        raise ValueError("invalid_window")
    signal = edf.signals[channel["index"]]
    fs = signal.sampling_frequency
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("invalid_sampling")
    start_index = round(start * fs)
    stop_index = round(stop * fs)
    if inside:
        # Select the first index at or beyond each bound on the represented time grid.
        start_index += int(start_index / fs < start)
        stop_index += int(stop_index / fs < stop)
    samples = stop_index - start_index
    if (samples <= 0 and not inside) or samples > MAX_WINDOW_SAMPLES:
        raise ValueError("invalid_window")
    unit, scale = _unit_pair(signal.physical_dimension, channel["kind"])
    raw = (signal.get_data_slice(start_index / fs, stop_index / fs).astype(float) * scale
           if samples else np.empty(0, dtype=float))
    time = (start_index + np.arange(len(raw))) / fs
    limits = tuple(float(limit * scale) for limit in signal.physical_range)
    return SignalWindow(time, raw, fs, unit, signal.physical_dimension, limits)


def _stage_annotations(annotations) -> list[tuple[float, float, str]]:
    entries = []
    for annotation in annotations:
        duration = annotation.duration
        stage = STAGE_ANNOTATIONS.get(annotation.text.strip())
        if (stage and duration is not None and math.isfinite(duration) and duration > 0
                and math.isfinite(annotation.onset)):
            end = annotation.onset + duration
            if math.isfinite(end):
                entries.append((annotation.onset, end, stage))
    return entries


def _epoch_grid(entries: list[tuple[float, float, str]], duration: float) -> list[dict]:
    if not entries:
        return []
    bins: dict[int, set[str]] = {}
    count = int(duration // 30)
    for start, end, stage in entries:
        first = max(0, math.ceil((start - 15) / 30))
        stop = min(count, math.ceil((end - 15) / 30))
        for index in range(first, stop):
            bins.setdefault(index, set()).add(stage)
    return [
        {"start": index * 30, "stage": next(iter(bins[index])) if len(bins.get(index, ())) == 1 else "Unknown"}
        for index in range(count)
    ]


def annotated_epochs(edf) -> list[dict]:
    """Use recognised in-file stages on the elapsed 30-second grid."""
    return _epoch_grid(_stage_annotations(edf.annotations), edf.duration)


def companion_epochs(recording: Path, annotation: Path) -> list[dict]:
    """Align an annotation-only EDF+ to a continuous EDF with the same start."""
    signal_header, text_header = _header(recording), _header(annotation)
    if not text_header[192:236].strip().startswith(b"EDF+C"):
        raise ValueError("invalid_hypnogram")
    try:
        signal_date = datetime.strptime(signal_header[168:176].decode("ascii"), "%d.%m.%y").date()
        text_date = datetime.strptime(text_header[168:176].decode("ascii"), "%d.%m.%y").date()
    except ValueError as error:
        raise ValueError("annotation_alignment") from error
    signal, text = open_edf(recording), _read_edf(annotation, text_header, lazy=False)
    if signal_date != text_date or signal.starttime != text.starttime:
        raise ValueError("annotation_alignment")
    if text.signals:
        raise ValueError("invalid_hypnogram")
    entries = _stage_annotations(text.annotations)
    if not entries:
        raise ValueError("no_annotations")
    # Sleep-EDF can have unscored annotations after PSG ends. Scored stages
    # must stay inside the recording and align to the 30-second grid.
    tolerance = 1e-6
    if any(start < -tolerance or end > signal.duration + tolerance
           or abs(start - round(start / 30) * 30) > tolerance
           or abs(end - round(end / 30) * 30) > tolerance for start, end, _ in entries):
        raise ValueError("annotation_alignment")
    epochs = _epoch_grid(entries, signal.duration)
    if not any(row["stage"] != "Unknown" for row in epochs):
        raise ValueError("no_annotations")
    return epochs


def synthetic_edf(variant: int = 0) -> BytesIO:
    """A seeded multi-rate EDF+ fixture with labelled stages and technical flags."""
    if variant not in {0, 1}:
        raise ValueError("invalid_variant")
    fs, duration = 100, 360
    t = np.arange(fs * duration) / fs
    rng = np.random.default_rng(42 + variant)
    deep = (t >= 90) & (t < 210)
    fpz = (12 + 37 * deep) * np.sin(2 * np.pi * 2 * t) + 10 * np.sin(2 * np.pi * 10 * t)
    fpz += rng.normal(0, 3, t.size)
    pz = 0.7 * fpz + 11 * np.sin(2 * np.pi * (9 + variant) * t)
    fpz[30 * fs:35 * fs] = 0
    fpz[260 * fs:265 * fs] = 690
    pz[230 * fs:241 * fs] += 150 * np.sin(2 * np.pi * 30 * t[230 * fs:241 * fs])
    low = np.arange(duration)
    specs = [
        (fpz, fs, "EEG Fpz-Cz", "uV", (-690, 690)),
        (pz, fs, "EEG Pz-Oz", "uV", (-690, 690)),
        (18 * np.sin(2 * np.pi * 0.7 * t), fs, "EOG horizontal", "uV", (-100, 100)),
        (np.sin(2 * np.pi * 0.21 * t), fs, "Airflow", "a.u.", (-2, 2)),
        (np.sin(2 * np.pi * 0.21 * t - 0.2), fs, "Thoracic", "a.u.", (-2, 2)),
        (96 - 3 * ((low >= 225) & (low < 235)).astype(float), 1, "SpO2", "%", (0, 100)),
        (62 + 3 * np.sin(2 * np.pi * low / 70), 1, "Heart rate", "bpm", (20, 200)),
    ]
    signals = [
        edfio.EdfSignal(values, hz, label=label, physical_dimension=unit, physical_range=limits)
        for values, hz, label, unit, limits in specs
    ]
    annotations = [
        edfio.EdfAnnotation(start, end - start, f"Sleep stage {name}")
        for start, end, name in [(0, 90, "2"), (90, 210, "3"), (210, 300, "2"), (300, 360, "R")]
    ]
    target = BytesIO()
    edfio.Edf(signals, data_record_duration=1, annotations=annotations).write(target)
    target.seek(0)
    return target
