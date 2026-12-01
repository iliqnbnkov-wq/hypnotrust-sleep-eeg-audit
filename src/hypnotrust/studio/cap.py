"""Normalize decoded CAP annotation rows for a future, explicitly approved adapter."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

SCHEMA = "capslpdb/1.0.0/normalized-annotations/1"
STAGES = {"W": "Wake", "S1": "N1", "S2": "N2", "S3": "N3", "S4": "N3", "R": "REM", "MT": "Unknown"}
STAGE_CODES = {"SLEEP-S0", "SLEEP-S1", "SLEEP-S2", "SLEEP-S3", "SLEEP-S4", "REM", "MT"}
POSITION = {"left", "right", "prone", "supine"}
CLOCK = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]")
# Alias handling in the normalized input contract, with unknown events kept visible.
CAP_CODES = {"CAP-A1", "CAP-A2", "CAP-A3", "A1", "A2", "A3"}


@dataclass(frozen=True)
class Annotation:
    start: float
    end: float
    kind: str
    event: str
    stage: str | None
    location: str | None
    position: str | None
    source: str


def _seconds(value: str) -> int:
    if not isinstance(value, str) or not CLOCK.fullmatch(value):
        raise ValueError("cap_invalid_clock")
    hour, minute, second = map(int, value.split(":"))
    return hour * 3600 + minute * 60 + second


def decode_annotations(rows, *, recording_clock: str, duration: float, source: str) -> tuple[Annotation, ...]:
    """Accept decoded REMlogic or WFDB rows with verified EDF time-of-day alignment."""
    if not math.isfinite(duration) or not 0 < duration <= 86_400 or source not in {"remlogic_text", "wfdb_st"}:
        raise ValueError("cap_invalid_metadata")
    begin = _seconds(recording_clock)
    projected = []
    for row in rows:
        try:
            onset = (_seconds(row["time"]) - begin) % 86_400
            span = float(row["duration_s"])
            event = row["event"].strip().upper()
            stage = row.get("sleep_stage", "").strip().upper()
            location = row.get("location", "").strip() or None
            position = row.get("position", "").strip().casefold() or None
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError("cap_invalid_row") from error
        if not math.isfinite(span) or span <= 0 or onset + span > duration or not event:
            raise ValueError("cap_invalid_interval")
        if ((position is not None and position not in POSITION) or (stage and stage not in STAGES)):
            raise ValueError("cap_invalid_context")
        kind = "stage" if event in STAGE_CODES else "cap_a" if event in CAP_CODES else "unverified"
        projected.append(Annotation(onset, onset + span, kind, event, STAGES.get(stage),
                                    location, position, source))
    return tuple(sorted(projected, key=lambda a: (a.start, a.end, a.event)))


def respiratory_endpoint_requirements(channels, *, aligned_expert_event_revision=None) -> dict:
    kinds = {channel["kind"] for channel in channels}
    missing = []
    for kind in ("Airflow", "SpO2"):
        if kind not in kinds:
            missing.append(kind)
    if not {"Thoracic", "Abdominal"}.intersection(kinds):
        missing.append("thoracic_or_abdominal_effort")
    if not aligned_expert_event_revision:
        missing.append("aligned_expert_respiratory_events")
    return {"requirements_met": not missing, "missing": missing}
