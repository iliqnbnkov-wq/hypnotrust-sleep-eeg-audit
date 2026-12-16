"""Dataset metadata and import scope for the Studio."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path


DATASETS = {
    "local": {"label": "Local EDF", "adapter": "edf", "state": "manual"},
    "synthetic": {"label": "Synthetic EDF", "adapter": "edf", "state": "manual"},
    "sleep_edf": {"label": "Sleep-EDF development", "adapter": "edf", "state": "manual"},
    "cap": {"label": "CAP Sleep Database", "adapter": "edf", "state": "planned"},
    "shhs": {"label": "Sleep Heart Health Study", "adapter": "edf", "state": "planned"},
    "clinical": {"label": "Approved local clinical dataset", "adapter": "edf", "state": "manual"},
}
CHANNEL_KINDS = (
    "EEG", "EOG", "EMG", "ECG", "SpO2", "Airflow", "Thoracic", "Abdominal",
    "Respiratory", "Heart rate", "Other",
)
PROTECTED = re.compile(r"sc4(?:09|[1-9][0-9])|(?:subject|participant|patient|subj|sub)0*9(?![0-9])")


def _scope_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return "".join(char for char in normalized if char.isalnum())


def check_identifier(value: str) -> str:
    value = value.strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", value):
        raise ValueError("invalid_identifier")
    check_scope(value)
    return value.upper()


def check_scope(*values: str) -> None:
    if any(PROTECTED.search(_scope_key(value)) for value in values):
        raise ValueError("protected_recording")


def check_upload(name: str, dataset: str, participant: str, *, annotations: bool = False) -> None:
    check_scope(name, participant)
    if Path(name).suffix.lower() not in {".edf", ".edf+"}:
        raise ValueError("unsupported_file")
    if DATASETS.get(dataset, {}).get("state") != "manual":
        raise ValueError("dataset_unavailable")
    suffix = "Hypnogram" if annotations else "PSG"
    if dataset == "sleep_edf" and not re.fullmatch(
        rf"SC40[0-8][12][A-Z0-9]*-{suffix}\.edf\+?", Path(name).name, flags=re.I
    ):
        raise ValueError("development_only")


def channel_kind(label: str, overrides: dict[str, str] | None = None) -> str:
    key = label.strip().casefold()
    if overrides and key in overrides:
        return overrides[key]
    if re.search(r"sp[\s_-]*o2|sao2|oxim|oxygen sat|spo₂", key):
        return "SpO2"
    if re.search(r"ecg|ekg|electrocardi", key):
        return "ECG"
    if re.search(r"eog|electroocul|horizontal|vertical eye", key):
        return "EOG"
    if re.search(r"emg|chin|submental|mentalis", key):
        return "EMG"
    if re.search(r"heart rate|pulse rate|\bhr\b|\bpulse\b", key):
        return "Heart rate"
    if re.search(r"thor|chest", key):
        return "Thoracic"
    if re.search(r"abdo|\babd\b", key):
        return "Abdominal"
    if re.search(r"airflow|nasal|\bflow\b|thermistor|oronasal", key):
        return "Airflow"
    if re.search(r"resp|effort", key):
        return "Respiratory"
    if re.search(r"\beeg\b|\b(?:fp[12z]|[fcpot][1-8z])\s*-", key):
        return "EEG"
    return "Other"


def validate_mapping(mapping: object) -> dict[str, str]:
    if not isinstance(mapping, dict) or any(
        not isinstance(label, str) or not label.strip() or len(label) > 64
        or not isinstance(kind, str) or kind not in CHANNEL_KINDS
        for label, kind in mapping.items()
    ):
        raise ValueError("invalid_mapping")
    return {label.strip().casefold(): kind for label, kind in mapping.items()}
