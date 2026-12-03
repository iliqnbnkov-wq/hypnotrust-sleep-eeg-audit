"""Shared Streamlit controls and formatting for the Studio pages."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .design import UI_FONT, plot_tokens
from .i18n import MESSAGES, translate
from .registry import REVIEW_STATES, Registry
from .report import results_csv
from .signal_io import MAX_WINDOW_S

OPERATION_ERRORS = (ValueError, OSError, sqlite3.Error)

@dataclass(frozen=True)
class UI:
    registry: Registry
    language: str
    recordings: list[dict]
    recording: dict | None

    def t(self, key: str, **values) -> str:
        return translate(self.language, key, **values)

    def label(self, rec: dict, *, compact: bool = False) -> str:
        detail = f"{self.t('night')} {rec['night']}" if rec.get("night") else rec["id"][:8]
        base = f"{rec['participant']} · {detail}"
        if rec["dataset"] == "synthetic" and not compact:
            return f"{base} · {self.t('synthetic_data')}"
        return base

    def dataset(self, key: str) -> str:
        return self.t(f"dataset_{key}")

    def cohort(self, value: str, dataset: str | None = None) -> str:
        if dataset == "synthetic":
            return self.t("synthetic")
        if value.casefold() in {"development", "validation", "locked", "external", "synthetic"}:
            return self.t(value.casefold())
        return self.t(value) if value else self.t("unclassified")

    def need_recording(self) -> dict | None:
        if self.recording is None:
            st.info(self.t("empty_records"))
        return self.recording

    def show(self, rows, names: dict | None = None):
        frame = pd.DataFrame(rows)
        st.dataframe(frame.rename(columns=(names or {c: self.t(c) for c in frame.columns})),
                     hide_index=True, width="stretch")

    def error(self, error: Exception):
        if str(error) not in MESSAGES:
            # Do not echo EDF header text, local paths or identifiers to the browser.
            logging.getLogger(__name__).warning("Studio operation failed (%s)", type(error).__name__)
        st.error(self.t(str(error) if str(error) in MESSAGES else "operation_failed"))

    def raw(self, rec: dict) -> Path:
        return self.registry.raw_path(rec["id"])


def channel_text(channel: dict | None) -> str:
    return f"{channel['label']} [{channel['index'] + 1}]" if channel else "—"


def show_mains_coverage(ui: UI, channels: list[dict], result: dict) -> None:
    coverage = result.get("mains_coverage")
    if coverage is None:
        st.caption(ui.t("mains_coverage_unrecorded"))
        return
    labels = {ch["index"]: channel_text(ch) for ch in channels}
    for row in coverage:
        caption = ui.t("mains_coverage_line", channel=labels.get(row["channel"], "—"),
                       frequency=row["frequency_hz"], assessed=row["assessed_windows"], total=row["windows"],
                       below=row["at_or_below_threshold_windows"], above=row["above_threshold_windows"],
                       unavailable=row["unavailable_windows"])
        reasons = " · ".join(f"{ui.t(reason)} ({count})" for reason, count in row["unavailable_reasons"].items())
        st.caption(f"{caption} · {reasons}" if reasons else caption)


def show_event_sample_support(ui: UI, event: dict) -> tuple[float, float]:
    if support := event["threshold"].get("sample_support"):
        st.caption(ui.t("qc_sample_support", **support, convention=ui.t(support["rounding"])))
        return support["sample_start_s"], support["sample_end_s"]
    return event["start"], event["end"]


def picked_channels(ui: UI, channels: list[dict], key: str, defaults=(), limit=8) -> list[dict]:
    by_id = {c["index"]: c for c in channels}
    if not by_id:
        return []
    choices = st.multiselect(ui.t("choose_channels"), list(by_id),
                             default=None if key in st.session_state else [c for c in defaults if c in by_id],
                             format_func=lambda i: channel_text(by_id[i]), key=key, max_selections=limit)
    return [by_id[i] for i in choices]


def configure_window(ui: UI, duration: float, key: str, default=20.0) -> tuple[float, float]:
    max_span = min(duration, MAX_WINDOW_S)
    minimum = min(0.1, max_span)
    last_start = max(0.0, duration - minimum)
    start_key, span_key = key + "_start", key + "_span"
    for name, lower, upper, initial in ((start_key, 0.0, last_start, 0.0),
                                         (span_key, minimum, max_span, min(float(default), max_span))):
        value = st.session_state.get(name)
        if value is None:
            st.session_state[name] = initial
        elif value < lower or value > upper:
            st.session_state[name] = min(max(value, lower), upper)
    a, b = st.columns(2)
    start = a.number_input(ui.t("start"), 0.0, last_start, step=0.5, format="%.3f", key=start_key)
    span = b.number_input(ui.t("window"), minimum, max_span, step=0.5, format="%.3f", key=span_key)
    return start, min(span, duration - start)


def jump_to_lab(rec: dict, start: float, end: float, index: int | None):
    key = "lab_" + rec["id"]
    st.session_state["studio_page"] = "lab"
    st.session_state["active_recording"] = rec["id"]
    st.session_state[key + "_start"] = max(0.0, start)
    st.session_state[key + "_span"] = min(rec["duration"], MAX_WINDOW_S, end - start)
    if index is not None:
        st.session_state[key + "_channels"] = [index]


def review_form(ui: UI, event: dict, prefix=""):
    identifier = event["id"]
    with st.form(f"{prefix}review_{identifier}"):
        state = st.selectbox(ui.t("review_status"), REVIEW_STATES, format_func=ui.t,
                             index=REVIEW_STATES.index(event["review_status"]),
                             key=f"{prefix}review_state_{identifier}")
        notes = st.text_area(ui.t("review_notes"), event["review_notes"] or "", max_chars=2000)
        if st.form_submit_button(ui.t("save_review")):
            ui.registry.review(identifier, state, notes)
            st.session_state["studio_flash"] = "saved"
            st.rerun()


def layout(fig: go.Figure, x: str | None = None, y: str | None = None, height: int = 345) -> go.Figure:
    tokens = plot_tokens()
    fig.update_layout(
        template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white",
        height=height, xaxis_title=x, yaxis_title=y,
        margin={"l": 53, "r": 20, "t": 33, "b": 43},
        paper_bgcolor=tokens["surface"], plot_bgcolor=tokens["surface"], colorway=tokens["palette"],
        font={"color": tokens["ink"], "family": UI_FONT, "size": 12},
        legend={"orientation": "h", "y": 1.05},
    )
    return fig.update_xaxes(gridcolor=tokens["grid"]).update_yaxes(gridcolor=tokens["grid"])


def plot(ui: UI, fig: go.Figure, key: str, export=False):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False})
    if export:
        st.download_button(ui.t("figure_html"),
                           data=lambda: fig.to_html(include_plotlyjs=True, full_html=True).encode("utf-8"),
                           file_name=f"{key}.html", mime="text/html", on_click="ignore", key=key + "_export")


def csv_download(ui: UI, rows: list[dict], key: str):
    st.download_button(ui.t("csv"), results_csv(rows), f"{key}.csv", "text/csv",
                       on_click="ignore", disabled=not rows, key=key + "_csv")
