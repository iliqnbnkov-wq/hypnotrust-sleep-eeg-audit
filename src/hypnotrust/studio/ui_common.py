"""Shared Streamlit controls and formatting for the Studio pages."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .i18n import MESSAGES, translate
from .registry import Registry
from .report import results_csv
from .signal_io import MAX_WINDOW_S

OPERATION_ERRORS = (ValueError, OSError, sqlite3.Error)
PALETTE = ("#176f64", "#2358a1", "#a36420", "#8a477c", "#56644a", "#9d3e2e", "#508b9c", "#73649e")


@dataclass(frozen=True)
class UI:
    registry: Registry
    language: str
    recordings: list[dict]
    recording: dict | None

    def t(self, key: str, **values) -> str:
        return translate(self.language, key, **values)

    def label(self, rec: dict) -> str:
        base = f"{rec['participant']} · {rec['id'][:8]}"
        if rec["dataset"] == "synthetic":
            return f"{base} · {self.t('synthetic_data')}"
        return base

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


def picked_channels(ui: UI, channels: list[dict], key: str, defaults=(), limit=8) -> list[dict]:
    by_id = {c["index"]: c for c in channels}
    if not by_id:
        return []
    choices = st.multiselect(ui.t("choose_channels"), list(by_id),
                             default=[c for c in defaults if c in by_id],
                             format_func=lambda i: channel_text(by_id[i]), key=key, max_selections=limit)
    return [by_id[i] for i in choices]


def configure_window(ui: UI, duration: float, key: str, default=20.0) -> tuple[float, float]:
    max_span = min(duration, MAX_WINDOW_S)
    minimum = min(0.1, max_span)
    for name, upper in [(key + "_start", max(0.0, duration - minimum)), (key + "_span", max_span)]:
        if name in st.session_state and st.session_state[name] > upper:
            st.session_state[name] = upper
    a, b = st.columns(2)
    start = a.number_input(ui.t("start"), 0.0, max(0.0, duration - minimum), 0.0,
                           step=0.5, format="%.3f", key=key + "_start")
    span = b.number_input(ui.t("window"), minimum, max_span, min(float(default), max_span),
                          step=0.5, format="%.3f", key=key + "_span")
    return start, min(span, duration - start)


def jump_to_lab(rec: dict, start: float, end: float, index: int | None):
    key = "lab_" + rec["id"]
    st.session_state["studio_page"] = "lab"
    st.session_state["active_recording"] = rec["id"]
    st.session_state[key + "_start"] = max(0.0, start)
    st.session_state[key + "_span"] = min(rec["duration"], MAX_WINDOW_S, end - start)
    if index is not None:
        st.session_state[key + "_channels"] = [index]


def layout(fig: go.Figure, x: str | None = None, y: str | None = None, height: int = 345) -> go.Figure:
    return fig.update_layout(
        template="plotly_white", height=height, xaxis_title=x, yaxis_title=y,
        margin={"l": 58, "r": 18, "t": 31, "b": 54},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=PALETTE,
        font={"color": "#203844", "family": "system-ui, sans-serif"},
        legend={"orientation": "h", "y": 1.05},
    )


def plot(ui: UI, fig: go.Figure, key: str, export=False):
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})
    if export:
        st.download_button(ui.t("figure_html"),
                           data=lambda: fig.to_html(include_plotlyjs=True, full_html=True).encode("utf-8"),
                           file_name=f"{key}.html", mime="text/html", on_click="ignore", key=key + "_export")


def csv_download(ui: UI, rows: list[dict], key: str):
    st.download_button(ui.t("csv"), results_csv(rows), f"{key}.csv", "text/csv",
                       on_click="ignore", disabled=not rows, key=key + "_csv")
