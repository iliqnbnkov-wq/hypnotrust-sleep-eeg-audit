"""Night at a glance: hypnogram, hypnodensity and whole-night spectrogram on one time axis, plus night metrics."""

from __future__ import annotations

import datetime

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from hypnotrust.studio.night_overview import (
    METRIC_ROWS, SPECTROGRAM_REVISION, UI_STAGES, aasm_stage, colour_limits, compare_sources, decimate_columns, hypnodensity, night_metrics,
    night_spectrogram, saved_probabilities, whole_channel,
)
from hypnotrust.studio.temporal_v3 import edf_start_clock

from .integration import WorkstationReview
from .shell import UXContext
from .tokens import ux_plot, ux_plot_layout

MODEL_LABELS = {"v2": "Temporal V2", "v3b": "Temporal V2 + V3b", "t3": "Temporal V3"}
HYPNOGRAM_LEVELS = {"N3": 0, "N2": 1, "N1": 2, "REM": 3, "Wake": 4}
SPECTRO_PARAMS = {"window_s": 30.0, "step_s": 30.0, "fmax": 25.0, "nw": 3.0, "tapers": 5}


@st.cache_data(show_spinner=False, max_entries=8)
def _spectrogram(path: str, digest: str, channel: dict) -> dict:
    values, fs, unit = whole_channel(path, channel)
    starts, freqs, db = night_spectrogram(values, fs, window_s=SPECTRO_PARAMS["window_s"],
                                          step_s=SPECTRO_PARAMS["step_s"], fmax=SPECTRO_PARAMS["fmax"],
                                          nw=SPECTRO_PARAMS["nw"])
    return {"starts": starts, "freqs": freqs, "db": db, "unit": unit, "fs": fs, "digest": digest}


def _clock(begun: datetime.time | None, seconds):
    base = datetime.datetime.combine(datetime.date(2000, 1, 1), begun or datetime.time(0, 0))
    return [base + datetime.timedelta(seconds=float(s)) for s in seconds]


def _hypnogram_trace(epochs: list[dict], begun, name: str, color: str, dash: str) -> go.Scatter:
    x, y, text = [], [], []
    for epoch in sorted(epochs, key=lambda e: e["start"]):
        stage = aasm_stage(epoch["stage"])
        x.append(epoch["start"])
        y.append(HYPNOGRAM_LEVELS.get(stage))
        text.append(stage)
    if x:
        x.append(x[-1] + 30)
        y.append(y[-1])
        text.append(text[-1])
    return go.Scatter(x=_clock(begun, x), y=y, customdata=text, mode="lines", line_shape="hv", name=name,
                      connectgaps=False, line={"color": color, "width": 1.8, "dash": dash},
                      hovertemplate="%{x|%H:%M:%S} · %{customdata}<extra>" + name + "</extra>")


def overview_figure(ctx: UXContext, begun, expert: list[dict], model: list[dict] | None, model_name: str,
                    density: dict | None, spectro: dict | None, limits: tuple[float, float]) -> go.Figure:
    ui, tk = ctx.ui, ctx.tokens
    rows = 1 + (density is not None) + (spectro is not None)
    heights = [0.26] + ([0.3] if density is not None else []) + ([0.44] if spectro is not None else [])
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=heights)
    if expert:
        fig.add_trace(_hypnogram_trace(expert, begun, ui.t("nag_expert"), tk.stage_trace, "solid"), row=1, col=1)
    if model:
        fig.add_trace(_hypnogram_trace(model, begun, model_name, tk.filtered_trace, "dot"), row=1, col=1)
    fig.update_yaxes(tickvals=list(HYPNOGRAM_LEVELS.values()), ticktext=list(HYPNOGRAM_LEVELS), range=[-0.4, 4.4],
                     title_text=ui.t("hypnogram"), row=1, col=1)
    row = 2
    if density is not None:
        x = _clock(begun, density["start"])
        hover = [f"{ui.t('nag_stage')}: {s or '—'} · {c:.2f}" if c is not None else "—"
                 for s, c in zip(density["stage"], density["confidence"])]
        for stage in reversed(UI_STAGES):  # N3 at the bottom, Wake on top
            fig.add_trace(go.Scatter(
                x=x, y=density["p"][stage], name=stage, stackgroup="p", mode="lines", line={"width": 0},
                fillcolor=tk.stage_colors.get(stage), customdata=hover, connectgaps=False,
                hovertemplate="%{x|%H:%M:%S} · " + stage + " %{y:.0%}<br>%{customdata}<extra></extra>"),
                row=row, col=1)
        fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text=ui.t("nag_axis_p"), row=row, col=1)
        row += 1
    if spectro is not None:
        starts, db = decimate_columns(spectro["db"], spectro["starts"])
        fig.add_trace(go.Heatmap(
            x=_clock(begun, np.asarray(starts) + 15), y=spectro["freqs"], z=db, zmin=limits[0], zmax=limits[1],
            colorscale="Viridis", showlegend=False,
            colorbar={"title": {"text": ui.t("nag_spec_unit", unit=spectro["unit"]) +
                                f"<br>{limits[0]:.0f}…{limits[1]:.0f}", "side": "right"},
                      "len": heights[-1], "y": heights[-1] / 2, "yanchor": "middle"},
            hovertemplate="%{x|%H:%M} · %{y:.1f} Hz · %{z:.1f} dB<extra></extra>"), row=row, col=1)
        fig.update_yaxes(title_text=ui.t("nag_axis_hz"), row=row, col=1)
    fig.update_xaxes(tickformat="%H:%M", row=rows, col=1)
    fig = ux_plot_layout(fig, height=260 + 220 * (rows - 1), tokens=tk)
    fig.update_layout(legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "xanchor": "left"},
                      margin={"t": 56, "l": 70})
    return fig


def _fmt(value) -> str:
    if value is None:
        return "—"
    return f"{value:.0f}" if isinstance(value, int) else f"{value:.1f}"


def _cell(metrics: dict, key: str, pct: str | None, probabilistic: dict | None) -> str:
    text = _fmt(metrics.get(key))
    if pct and metrics.get(pct) is not None:
        text += f" ({metrics[pct]:.0f}%)"
    if probabilistic is not None and key in probabilistic and probabilistic[key] is not None:
        text += f" [{_fmt(probabilistic[key])}]"
    return text


def metrics_table(ui, sources: dict[str, dict]) -> list[dict]:
    """One row per metric; one column per source (label value [probabilistic value]) plus Δ vs expert."""
    expert = sources.get(ui.t("nag_expert"))
    rows = []
    for key, label, pct in METRIC_ROWS:
        row = {ui.t("nag_metric"): ui.t(label)}
        for name, result in sources.items():
            row[name] = _cell(result["labels"], key, pct, result.get("probabilities"))
            if expert is not None and result is not expert:
                a, b = result["labels"].get(key), expert["labels"].get(key)
                row[f"{ui.t('nag_delta')} · {name}"] = "—" if a is None or b is None else f"{a - b:+.1f}"
        rows.append(row)
    return rows


def night_overview_page(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.need_recording()
    if rec is None:
        return
    st.subheader(ui.t("nag_title"))
    st.caption(ui.t("nag_intro"))
    st.warning(ui.t("nag_research_label"), icon=":material/science:")
    review = WorkstationReview(ui.registry, rec)
    stages = review.stages()
    expert = (stages.get("annotated") or {}).get("epochs") or []
    runs = saved_probabilities(ui.registry.history(rec["id"], 200))
    eeg = [ch for ch in rec["channels"] if ch["kind"] == "EEG"]

    a, b, c = st.columns((1.3, 1.3, 1.4), vertical_alignment="bottom")
    model = a.selectbox(ui.t("nag_model"), tuple(runs) or ("none",), key="nag_model_" + rec["id"],
                        format_func=lambda k: MODEL_LABELS.get(k, "—"), disabled=not runs)
    default = next((i for i, ch in enumerate(eeg) if "fpz" in ch["label"].lower()), 0)
    channel = b.selectbox(ui.t("nag_channel"), eeg, index=default, key="nag_channel_" + rec["id"],
                          format_func=lambda ch: ch["label"]) if eeg else None
    limit_mode = c.segmented_control(ui.t("nag_limits"), ("auto", "fixed"), default="auto",
                                     format_func=lambda k: ui.t("nag_limits_" + k), key="nag_limits_" + rec["id"])
    overlay = st.toggle(ui.t("nag_overlay"), value=True, key="nag_overlay_" + rec["id"], disabled=not expert)

    run = runs.get(model)
    density = None
    if run is not None:
        result = run["result"]
        density = hypnodensity(result["epochs"], result["probabilities"], result["stage_order"], source=model)
    else:
        st.info(ui.t("nag_no_probabilities"))

    spectro = None
    if channel is not None:
        with st.spinner(ui.t("nag_computing")):
            spectro = _spectrogram(str(ui.raw(rec)), rec["digest"], channel)
    limits = colour_limits(spectro["db"]) if spectro is not None else (0.0, 1.0)
    if spectro is not None and limit_mode == "fixed":
        low, high = st.slider(ui.t("nag_limits"), -40.0, 60.0, (round(limits[0]), round(limits[1])), step=1.0,
                              key="nag_fixed_" + rec["id"])
        limits = (low, high)

    begun = edf_start_clock(ui.raw(rec))
    model_epochs = run["result"]["epochs"] if run is not None and (overlay or not expert) else None
    fig = overview_figure(ctx, begun, expert, model_epochs, MODEL_LABELS.get(model, ""), density, spectro, limits)
    ux_plot(ui, fig, "night_overview", export=True)
    notes = [ui.t("nag_hypnodensity_help")] if density is not None else []
    if model == "t3" and density is not None:
        notes.append(ui.t("nag_t3_note"))
    if spectro is not None:
        notes.append(ui.t("nag_spectrogram_help"))
    st.caption(" ".join(notes))

    st.subheader(ui.t("nag_metrics"))
    compared = compare_sources(expert, runs)
    names = {"expert": ui.t("nag_expert")} | MODEL_LABELS
    sources = {names[key]: value for key, value in compared["sources"].items()}
    if sources:
        period = next(iter(sources.values()))["period"]
        st.dataframe(metrics_table(ui, sources), hide_index=True, width="stretch")
        st.caption(" · ".join([ui.t("nag_period_" + period), ui.t("nag_prob_value") + " [ ]", ui.t("nag_rk_note"),
                               ui.t("nag_unknown_note")]))
    st.caption(ui.t("nag_research_label") + f" · {SPECTROGRAM_REVISION} · NW=3, K=5, 30 s, ≤25 Hz")
