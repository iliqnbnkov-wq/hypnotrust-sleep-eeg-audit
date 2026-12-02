"""Recording-relative time windows shared by the workstation views."""

from dataclasses import dataclass

import streamlit as st

from hypnotrust.studio.signal_io import MAX_WINDOW_S

WINDOW_PRESETS = (5.0, 10.0, 30.0, 60.0, 120.0, 300.0)
STAGE_LEVELS = ("Unknown", "N3", "N2", "N1", "REM", "Wake")


@dataclass(frozen=True)
class TimeWindow:
    start: float
    span: float

    @property
    def end(self) -> float:
        return self.start + self.span


def bounded_window(duration: float, start: float, span: float) -> TimeWindow:
    maximum = min(duration, MAX_WINDOW_S)
    span = min(maximum, max(min(0.5, maximum), span))
    return TimeWindow(max(0.0, min(duration - span, start)), span)


def recording_window(rec: dict) -> TimeWindow:
    key = "lab_" + rec["id"]
    return bounded_window(
        float(rec["duration"]),
        float(st.session_state.get(key + "_start", 0.0)),
        float(st.session_state.get(key + "_span", 30.0)),
    )


def set_window(key: str, duration: float, start: float, span: float) -> None:
    window = bounded_window(duration, start, span)
    st.session_state[key + "_start"] = window.start
    st.session_state[key + "_span"] = window.span
    st.session_state[key + "_jump_ts"] = window.start
    st.session_state[key + "_navigator_ts"] = window.start
    st.session_state[key + "_span_preset"] = window.span


def focus_interval(key: str, duration: float, start: float, end: float) -> None:
    first = max(0.0, min(duration, start))
    last = max(first, min(duration, end))
    set_window(key, duration, first, max(10.0, last - first))


def stage_strip(stages: list[dict], start: float, end: float):
    levels = {label: index for index, label in enumerate(STAGE_LEVELS)}
    x, y, labels = [], [], []
    for epoch in stages:
        a, b = max(epoch["start"], start), min(epoch["start"] + 30, end)
        if a >= b:
            continue
        if x and a != x[-1]:
            x.append(None)
            y.append(None)
            labels.append(None)
        label = epoch["stage"]
        x.extend((a, b))
        y.extend((levels.get(label, 0),) * 2)
        labels.extend((label,) * 2)
    return x, y, labels
