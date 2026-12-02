"""Flagship EEG Laboratory workspace with synchronized waveforms, overlays, navigator, and spectral views."""

from __future__ import annotations

from html import escape
import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from hypnotrust.studio.signal_io import SignalWindow, open_edf, read_interval
from hypnotrust.studio.sleep import recording_annotations
from hypnotrust.studio.spectral import DEFAULT_BANDS, describe, display_indices, fft, process, spectrogram
from hypnotrust.studio.ui_common import channel_text, csv_download
from .integration import RegistryReview, event_evidence
from .measurement import measure_interval
from .shell import UXContext, get_selected_evidence, set_selected_evidence
from .timeline import WINDOW_PRESETS, focus_interval, recording_window, set_window
from .tokens import ux_plot, ux_plot_layout

STAGE_LEVELS = ("Unknown", "N3", "N2", "N1", "REM", "Wake")

def trace_indices(values: np.ndarray, limit: int = 3200) -> tuple[np.ndarray, bool]:
    """Min-max envelope decimation preserving peaks while flagging downsampling."""
    if len(values) <= limit:
        return np.arange(len(values)), False
    edges = np.linspace(0, len(values), limit // 2, dtype=int)
    indices = [0, len(values) - 1]
    for left, right in zip(edges, edges[1:]):
        part = values[left:right]
        finite = np.flatnonzero(np.isfinite(part))
        if finite.size:
            indices.extend((left + finite[np.argmin(part[finite])], left + finite[np.argmax(part[finite])]))
        missing = np.flatnonzero(~np.isfinite(part))
        if missing.size:
            indices.append(left + missing[0])
    return np.unique(indices), True


@st.cache_data(max_entries=32, show_spinner=False)
def _cached_window(
    raw_path: str,
    digest: str,
    channel_tuple: tuple[int, str, str, float, str],
    start: float,
    span: float,
) -> SignalWindow:
    from pathlib import Path

    idx, label, kind, fs, unit = channel_tuple
    ch = {"index": idx, "label": label, "kind": kind, "fs": fs, "unit": unit}
    edf = open_edf(Path(raw_path))
    fs = edf.signals[idx].sampling_frequency
    # The display interval is half-open. Convert to channel sample boundaries
    # before using the backend reader, which rounds times to the nearest sample.
    def first_sample(time: float) -> int:
        index = math.floor(time * fs)
        return index if index / fs >= time else index + 1

    first = first_sample(start)
    stop = first_sample(min(edf.duration, start + span))
    if first >= stop:
        raise ValueError("no_measurable")
    return read_interval(edf, ch, first / fs, min(edf.duration, stop / fs))


def _shift_window(key: str, duration: float, sign: int, step: float | None = None) -> None:
    span = st.session_state[key + "_span"]
    set_window(key, duration, st.session_state[key + "_start"] + sign * (step or span), span)


def _jump(key: str, duration: float, source: str) -> None:
    set_window(key, duration, st.session_state[key + source], st.session_state[key + "_span"])


def _apply_selected_span(key: str, duration: float) -> None:
    span = st.session_state[key + "_span_preset"]
    set_window(key, duration, st.session_state[key + "_start"], span or st.session_state[key + "_span"])


def _jump_to_finding_item(key: str, rec: dict, finding: dict) -> None:
    focus_interval(key, float(rec["duration"]), float(finding["start"]), float(finding["end"]))
    channel_index = finding.get("channel_index")
    if isinstance(channel_index, int) and channel_index >= 0:
        cur = st.session_state.get(key + "_channels", [])
        st.session_state[key + "_channels"] = [channel_index, *[i for i in cur if i != channel_index]][:8]
    set_selected_evidence(finding)


def _stage_strip(stages: list[dict], start: float, end: float):
    levels = {label: index for index, label in enumerate(STAGE_LEVELS)}
    x, y, labels = [], [], []
    for epoch in stages:
        a, b = max(epoch["start"], start), min(epoch["start"] + 30, end)
        if a >= b:
            continue
        if x and a != x[-1]:
            x.extend((None, None))
            y.extend((None, None))
            labels.extend((None, None))
        label = epoch["stage"]
        x.extend((a, b))
        y.extend((levels.get(label, 0),) * 2)
        labels.extend((label,) * 2)
    return x, y, labels


def _navigator_strip(ctx: UXContext, rec: dict, stages: list[dict], start: float, end: float) -> go.Figure:
    """Compact full-recording navigator strip highlighting current active window."""
    tk = ctx.tokens
    fig = go.Figure()
    x, y, labels = _stage_strip(stages, 0.0, float(rec["duration"]))
    if x:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                line_shape="hv",
                mode="lines",
                line={"color": tk.stage_trace, "width": 1.4},
                customdata=labels,
                hovertemplate="%{x:.0f} s · %{customdata}<extra></extra>",
                showlegend=False,
            )
        )
        fig.update_yaxes(
            tickvals=list(range(len(STAGE_LEVELS))),
            ticktext=list(STAGE_LEVELS),
            range=[-0.4, len(STAGE_LEVELS) - 0.5],
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[0.0, float(rec["duration"])],
                y=[0.5, 0.5],
                mode="lines",
                line={"color": tk.border_strong, "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.update_yaxes(visible=False, range=[0, 1])

    fig.add_vrect(
        x0=start,
        x1=end,
        fillcolor=tk.accent,
        opacity=0.22,
        line_color=tk.accent,
        line_width=1.5,
    )
    fig.update_xaxes(range=(0.0, float(rec["duration"])), fixedrange=True)
    fig = ux_plot_layout(fig, None, None, height=80, tokens=tk, show_legend=False)
    fig.update_layout(margin={"l": 56, "r": 18, "t": 8, "b": 22})
    return fig


def _waveform_figure(
    ctx: UXContext,
    readings: list[tuple[dict, SignalWindow, np.ndarray | None]],
    scales: dict[int, float],
    trace_mode: str,
    *,
    start: float,
    end: float,
    stages: list[dict],
    events: list[dict],
    highlighted_event: dict | None,
) -> tuple[go.Figure, bool]:
    ui = ctx.ui
    tk = ctx.tokens
    stage_data = _stage_strip(stages, start, end) if stages else None
    show_stages = bool(stage_data and stage_data[0])
    titles = ([ui.t("hypnogram")] if show_stages else []) + [
        f"{ch['label']} ({w.unit or ui.t('unknown_unit')}, {w.fs:g} Hz)"
        for ch, w, _ in readings
    ]
    heights = ([0.42] if show_stages else []) + [1.0] * len(readings)
    fig = make_subplots(
        rows=len(titles),
        cols=1,
        shared_xaxes=True,
        row_heights=heights,
        vertical_spacing=min(0.065, 0.16 / max(1, len(titles))),
        subplot_titles=titles,
    )

    if show_stages and stage_data:
        x, y, labels = stage_data
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line_shape="hv",
                name=ui.t("hypnogram"),
                showlegend=False,
                line={"color": tk.stage_trace, "width": 1.8},
                customdata=labels,
                hovertemplate="%{x:.1f} s · %{customdata}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        tickvals = sorted({v for v in y if v is not None})
        fig.update_yaxes(
            tickvals=tickvals,
            ticktext=[STAGE_LEVELS[i] for i in tickvals],
            range=[-0.4, len(STAGE_LEVELS) - 0.5],
            row=1,
            col=1,
        )

    first = 2 if show_stages else 1
    rows_by_channel: dict[int, int] = {}
    any_downsampled = False

    for i, (ch, window, processed) in enumerate(readings, first):
        rows_by_channel[ch["index"]] = i
        layers = []
        if trace_mode in {"raw", "overlay"}:
            layers.append(("original", window.values, tk.raw_trace, 1.15 if trace_mode == "raw" else 0.95))
        if trace_mode in {"filtered", "overlay"} and processed is not None:
            layers.append(("processed", processed, tk.filtered_trace, 1.25))
        elif trace_mode == "filtered" and processed is None:
            layers.append(("original", window.values, tk.raw_trace, 1.15))

        for marker, values, color, width in layers:
            ids, downsampled = trace_indices(values)
            any_downsampled = any_downsampled or downsampled
            times = window.time[ids]
            samples = np.rint(times * window.fs).astype(int)
            fig.add_trace(
                go.Scattergl(
                    x=times,
                    y=values[ids],
                    mode="lines",
                    name=ui.t(marker),
                    legendgroup=marker,
                    showlegend=i == first,
                    line={"color": color, "width": width},
                    customdata=samples,
                    hovertemplate=(
                        f"<b>{escape(ch['label'])}</b><br>"
                        + ui.t("sample") + " %{customdata}<br>"
                        + ui.t("elapsed") + " %{x:.12~g} s<br>"
                        + "%{y:.10~g} " + (window.unit or "") + "<extra></extra>"
                    ),
                ),
                row=i,
                col=1,
            )
        scale = scales.get(ch["index"], 0.0)
        clipped = scale > 0 and any(np.any(np.abs(layer_values) > scale) for _, layer_values, _, _ in layers)
        title = window.unit or ui.t("unknown_unit")
        if clipped:
            title += " · " + ui.t("ux_clipped")
        fig.update_yaxes(
            title_text=title,
            row=i,
            col=1,
            range=[-scale, scale] if scale > 0 else None,
            fixedrange=True,
        )

    # Event & artifact overlays
    for event in events[:80]:
        row = "all" if event["channel"] < 0 else rows_by_channel.get(event["channel"])
        if row and event["start"] < end and event["end"] >= start:
            ev_color = tk.event_colors.get(event.get("kind", "quality"), tk.palette[5])
            first, last = max(start, event["start"]), min(end, event["end"])
            if event["start"] == event["end"]:
                fig.add_vline(x=first, col=1, row=row, line_color=ev_color, line_width=1.5)
            elif first < last:
                fig.add_vrect(
                    x0=first, x1=last, col=1, row=row, fillcolor=ev_color,
                    opacity=0.16, line_width=0, layer="below",
                )

    # Highlight currently inspected event if inside view
    if highlighted_event:
        hs, he = float(highlighted_event["start"]), float(highlighted_event["end"])
        if hs < end and he >= start:
            h_ch = highlighted_event.get("channel_index", highlighted_event.get("channel", -1))
            h_row = "all" if h_ch is None or h_ch < 0 else rows_by_channel.get(h_ch)
            if h_row is None:
                h_row = "all"  # Keep the selected time visible if the source channel is hidden.
            fig.add_vrect(
                x0=max(start, hs),
                x1=min(end, he),
                col=1,
                row=h_row,
                fillcolor=tk.accent,
                opacity=0.14,
                line_color=tk.accent,
                line_width=1.8,
                line_dash="dot",
            )

    fig.update_xaxes(range=(start, end), fixedrange=True, showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1)
    fig.update_xaxes(title_text=ui.t("elapsed"), row=len(titles), col=1)
    fig.update_annotations(font_size=11.5, xanchor="left", x=0.005)
    height = max(290, len(readings) * 150 + (78 if show_stages else 20))
    fig = ux_plot_layout(fig, height=height, tokens=tk)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(dragmode=False, hovermode="x", hoversubplots="axis")
    return fig, any_downsampled


def _spectral_views(ctx: UXContext, rec: dict, spectra: list, settings: dict) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    t_psd, t_fft, t_spec, t_bands = st.tabs(
        [ui.t("psd"), ui.t("fft"), ui.t("spectrogram"), ui.t("band_power")]
    )
    psd_fig, fft_fig, band_fig = go.Figure(), go.Figure(), go.Figure()

    for ch, window, values, result, freq, power in spectra:
        code = channel_text(ch)
        psd_fig.add_trace(go.Scatter(x=freq, y=power, name=code, mode="lines"))
        f_fft, mag = fft(values, window.fs)
        ids = display_indices(int(np.searchsorted(f_fft, 80, side="right")))
        fft_fig.add_trace(go.Scatter(x=f_fft[ids], y=mag[ids], name=code, mode="lines"))
        band_fig.add_bar(
            x=[ui.t(b) for b in result["band_power"]],
            y=list(result["band_power"].values()),
            name=code,
        )

    with t_psd:
        psd_fig.update_xaxes(range=(0, min(80, max(spec[4][-1] for spec in spectra))))
        ux_plot(ui, ux_plot_layout(psd_fig, ui.t("frequency"), "µV² / Hz", height=320, tokens=tk), "ux_spectral_psd", export=True)

    with t_fft:
        ux_plot(ui, ux_plot_layout(fft_fig, ui.t("frequency"), "µV", height=320, tokens=tk), "ux_spectral_fft", export=True)

    with t_spec:
        ii = st.selectbox(
            ui.t("channel"),
            range(len(spectra)),
            format_func=lambda idx: channel_text(spectra[idx][0]),
            key="ux_spec_channel",
        )
        ch, window, values, *_ = spectra[ii]
        f, t_ax, p = spectrogram(values, window.fs)
        max_f = int(np.searchsorted(f, 80, side="right"))
        ids = display_indices(t_ax.size, 1200)
        d = np.where(p[:max_f, ids] > 0, p[:max_f, ids], np.nan)
        spec_fig = go.Figure(
            go.Heatmap(
                x=t_ax[ids] + window.time[0],
                y=f[:max_f],
                z=10 * np.log10(d),
                colorscale="Viridis",
                colorbar={"title": "dB re µV²/Hz"},
            )
        )
        ux_plot(ui, ux_plot_layout(spec_fig, ui.t("elapsed"), ui.t("frequency"), height=330, tokens=tk, show_legend=False), "ux_spectral_map", export=True)

    with t_bands:
        band_fig.update_layout(barmode="group")
        ux_plot(ui, ux_plot_layout(band_fig, None, "µV²", height=310, tokens=tk), "ux_spectral_bands", export=True)
        st.caption(ui.t("bands_note"))

    measurements = []
    features = []
    for ch, window, _, stats, _, _ in spectra:
        a, b = float(window.time[0]), float(window.time[-1] + 1 / window.fs)
        measurements.append({
            "channel": ch["index"], "label": ch["label"], "start": a, "end": b,
            "unit": window.unit, "fs": window.fs, "measurements": stats,
        })
        flat = {k: v for k, v in stats.items() if not isinstance(v, (list, dict))}
        flat.update({f"{band}_µV²": val for band, val in stats["band_power"].items()})
        flat.update({f"{band}_rel": val for band, val in stats["relative_power"].items()})
        features.append({
            ui.t("recording"): rec["id"][:8],
            ui.t("channel"): channel_text(ch),
            ui.t("start"): round(a, 3),
            ui.t("end"): round(b, 3),
            ui.t("fs"): window.fs,
            **flat,
        })
    ui.show(features)
    c_csv, c_save = st.columns(2)
    with c_csv:
        csv_download(ui, features, "ux_spectral_features")
    if c_save.button(ui.t("save_spectral"), type="primary", key="ux_save_spectral"):
        ui.registry.save_analysis(rec["id"], "spectral", settings, {"channels": measurements})
        st.success(ui.t("saved"))


def _select_evidence(key: str, items: dict) -> None:
    set_selected_evidence(items.get(st.session_state[key]))


def _remember_scale(widget_key: str, saved_key: str) -> None:
    st.session_state[saved_key] = st.session_state[widget_key]


def _channel_scales(ui, key: str, readings: list) -> dict[int, float]:
    st.caption(ui.t("ux_channel_scale_help"))
    scales = {}
    for channel, raw, _ in readings:
        saved = f"{key}_scale_{channel['index']}"
        widget = "_" + saved
        st.session_state.setdefault(widget, st.session_state.get(saved, 0.0))
        scales[channel["index"]] = st.number_input(
            f"{channel['label']} ({raw.unit or ui.t('unknown_unit')})",
            min_value=0.0, step=1.0, format="%.10g", key=widget,
            on_change=_remember_scale, args=(widget, saved),
        )
    return scales


def _cursor_measurement(ctx: UXContext, key: str, readings: list, fig: go.Figure) -> None:
    ui = ctx.ui
    by_index = {channel["index"]: (channel, raw) for channel, raw, _ in readings}
    idx = st.selectbox(
        ui.t("channel"), list(by_index), format_func=lambda i: channel_text(by_index[i][0]),
        key=key + "_inspect_ch",
    )
    if idx not in by_index:
        return
    _, raw = by_index[idx]
    first = round(float(raw.time[0]) * raw.fs)
    last = first + len(raw.values) - 1
    st.caption(ui.t("ux_cursor_help", first=first, last=last))
    c_a, c_b = st.columns(2)
    a = c_a.number_input(ui.t("ux_cursor_a"), first, last, first, step=1, key=f"{key}_a_{idx}_{first}_{last}")
    b = c_b.number_input(ui.t("ux_cursor_b"), first, last, last, step=1, key=f"{key}_b_{idx}_{first}_{last}")
    a, b = a - first, b - first
    time_a, time_b = float(raw.time[a]), float(raw.time[b])
    if a != b:
        fig.add_vrect(
            x0=min(time_a, time_b), x1=max(time_a, time_b),
            fillcolor=ctx.tokens.accent, opacity=0.12, line_width=0,
        )
    cursors = [("A / B", time_a, "solid")] if a == b else [("A", time_a, "solid"), ("B", time_b, "dash")]
    for label, time, dash in cursors:
        # Paper y coordinates span every track with one cursor marker and label.
        fig.add_shape(
            type="line", x0=time, x1=time, xref="x", y0=0, y1=1, yref="paper",
            line={"color": ctx.tokens.accent, "width": 1.5, "dash": dash},
        )
        fig.add_annotation(x=time, xref="x", y=1, yref="paper", text=label, showarrow=False,
                           yanchor="top", bgcolor=ctx.tokens.bg_surface, font_color=ctx.tokens.ink)

    try:
        metrics = measure_interval(raw.time, raw.values, a, b, fs=raw.fs)
    except ValueError:
        st.info(ui.t("no_measurable"))
        return

    unit = raw.unit or ui.t("unknown_unit")
    rows = []
    for label, time_label, amplitude, sample in (("A", "A (s)", "A", first + a), ("B", "B (s)", "B", first + b)):
        rows.append({
            ui.t("ux_cursor"): f"{label} · {sample}",
            ui.t("elapsed"): f"{metrics[time_label]:.15g}",
            unit: f"{metrics[amplitude]:.15g}",
        })
    st.table(rows)
    descriptions = {
        "Δt (s)": "Δt (s)",
        "ΔV": f"{ui.t('ux_delta_amplitude')} ({unit})",
        "|peak|": f"{ui.t('ux_abs_peak')} ({unit})",
        "peak-to-peak": f"{ui.t('ux_peak_to_peak')} ({unit})",
        "RMS": f"RMS ({unit})",
    }
    st.table([
        {ui.t("ux_measurement"): description, ui.t("value"): f"{metrics[metric]:.15g}"}
        for metric, description in descriptions.items()
    ])


def lab_page(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.need_recording()
    if rec is None:
        return

    key = "lab_" + rec["id"]
    dur = float(rec["duration"])
    window = recording_window(rec)
    start, span, end = window.start, window.span, window.end
    max_start = max(0.0, dur - span)
    if st.session_state.get(key + "_start") != start or st.session_state.get(key + "_span") != span:
        set_window(key, dur, start, span)

    by_idx = {ch["index"]: ch for ch in rec["channels"]}
    defaults = [ch["index"] for ch in by_idx.values() if ch["kind"] == "EEG"][:2] or list(by_idx)[:1]
    channel_key = key + "_channels"
    if channel_key in st.session_state:
        st.session_state[channel_key] = [i for i in st.session_state[channel_key] if i in by_idx]
    else:
        st.session_state[channel_key] = defaults

    review = RegistryReview(ui.registry)
    focused = st.session_state.get("ux_focus", False)
    toolbar = st.expander(ui.t("ux_signal_controls"), expanded=False) if focused else st.container(border=True)
    with toolbar, st.container(key="ux_lab_toolbar"):
        c_ch, c_mode, c_stage, c_filter = st.columns((2.3, 1.65, 1.15, 1), vertical_alignment="bottom")
        selected_ids = c_ch.multiselect(
            ui.t("choose_channels"), list(by_idx),
            format_func=lambda i: channel_text(by_idx[i]), max_selections=8, key=channel_key,
        )
        trace_mode = c_mode.segmented_control(
            ui.t("ux_trace_mode"), ("raw", "filtered", "overlay"), default="raw",
            format_func=lambda m: ui.t(f"ux_trace_{m}"), key=key + "_trace_mode",
        ) or "raw"
        stage_source = c_stage.selectbox(
            ui.t("display_stages"), ("annotated", "predicted", "stages_off"),
            format_func=ui.t, key=key + "_source",
        )
        with c_filter.popover(ui.t("filtering"), width="stretch"):
            bp_on = st.checkbox(ui.t("bandpass"), value=(trace_mode != "raw"), key=key + "_bp_on")
            low_hz = st.number_input(ui.t("lower_hz"), 0.1, 150.0, 0.5, step=0.1, disabled=not bp_on, key=key + "_bp_low")
            high_hz = st.number_input(ui.t("upper_hz"), 0.2, 200.0, 30.0, step=0.5, disabled=not bp_on, key=key + "_bp_high")
            notch_hz = st.selectbox(
                ui.t("notch"), (0.0, 50.0, 60.0),
                format_func=lambda v: f"{v:g} Hz" if v else ui.t("off"), key=key + "_notch",
            )

        r_span, r_jump = st.columns((1.45, 1), vertical_alignment="bottom")
        with r_span:
            span_presets = sorted({span, min(300.0, dur), *(p for p in WINDOW_PRESETS if p <= dur)})
            st.session_state.setdefault(key + "_span_preset", span)
            st.segmented_control(
                ui.t("ux_window_preset"), span_presets,
                format_func=lambda p: f"{p:g} s", key=key + "_span_preset",
                on_change=_apply_selected_span, args=(key, dur),
            )
        with r_jump:
            j_in, j_btn = st.columns((2, 1), vertical_alignment="bottom")
            st.session_state.setdefault(key + "_jump_ts", start)
            j_in.number_input(
                ui.t("ux_jump_time"), min_value=0.0, max_value=dur,
                step=0.001, format="%.9f", key=key + "_jump_ts",
            )
            j_btn.button(
                ui.t("ux_jump_go"), on_click=_jump, args=(key, dur, "_jump_ts"),
                key=key + "_jump_btn", width="stretch",
            )

        paging = (
            ("previous_window", -1, None, ":material/keyboard_double_arrow_left:"),
            ("previous_epoch", -1, 30.0, ":material/chevron_left:"),
            ("next_epoch", 1, 30.0, ":material/chevron_right:"),
            ("next_window", 1, None, ":material/keyboard_double_arrow_right:"),
        )
        for cell, (label, sign, step, icon) in zip(st.columns(len(paging)), paging):
            cell.button(
                ui.t(label), icon=icon, on_click=_shift_window, args=(key, dur, sign, step),
                disabled=start <= 0.0 if sign < 0 else start >= max_start,
                key=f"{key}_nav_{label}", width="stretch",
            )

    bandpass = (low_hz, high_hz) if (bp_on or trace_mode in {"filtered", "overlay"}) else None
    notch = notch_hz or None

    edf = open_edf(ui.raw(rec))
    bands = ui.registry.setting("bands", DEFAULT_BANDS)
    readings, spectra = [], []
    raw_path_str = str(ui.raw(rec))

    for ch in (by_idx[i] for i in selected_ids):
        ch_tuple = (ch["index"], ch["label"], ch["kind"], float(ch["fs"]), ch["unit"])
        try:
            window = _cached_window(raw_path_str, rec["digest"], ch_tuple, start, span)
        except ValueError as error:
            st.warning(f"{channel_text(ch)} · {ui.t(str(error))}")
            continue

        processed = None
        if bandpass or notch:
            try:
                processed = process(window.values, window.fs, bandpass, notch)
            except ValueError as error:
                st.warning(f"{channel_text(ch)} · {ui.t(str(error))}")
        readings.append((ch, window, processed))

        if ch["kind"] == "EEG" and window.unit == "µV":
            if (bandpass or notch) and processed is None:
                continue
            vals = window.values if processed is None else processed
            try:
                stats, f, power = describe(vals, window.fs, bands)
                spectra.append((ch, window, vals, stats, f, power))
            except ValueError as error:
                st.warning(f"{channel_text(ch)} · {ui.t(str(error))}")

    # Load sleep stages for navigator and synchronized strip
    stages: list[dict] = []
    if stage_source == "annotated":
        stages = recording_annotations(ui.registry, rec["id"], edf=edf)["epochs"]
    elif stage_source == "predicted":
        stg = ui.registry.latest(rec["id"], "staging").get("staging")
        stages = stg["result"]["epochs"] if stg else []

    if stage_source != "stages_off" and not stages:
        st.caption(ui.t("no_annotations" if stage_source == "annotated" else "no_predictions"))

    with st.container(key="ux_lab_timeline"):
        st.plotly_chart(
            _navigator_strip(ctx, rec, stages, start, end),
            width="stretch", theme=None, key="ux_lab_navigator", config={"displayModeBar": False},
        )
        if max_start > 0.0:
            st.session_state.setdefault(key + "_navigator_ts", start)
            st.slider(
                ui.t("ux_navigate_recording"), 0.0, max_start,
                step=min(0.001, max_start), format="%.3f s", key=key + "_navigator_ts",
                on_change=_jump, args=(key, dur, "_navigator_ts"),
            )

        findings = review.findings(rec)
        event_area = st.container(horizontal=True, vertical_alignment="bottom")
        overlays = event_area.toggle(ui.t("flag_intervals"), value=True, key=key + "_overlays")
        events = review.events(rec["id"], start, end) if overlays else []
        # Keep the explicit selection across window changes while retaining access to all recent findings.
        by_evidence = {f["id"]: f for f in findings[:150]}
        for event in events:
            by_evidence.setdefault(event["id"], event_evidence(rec, event))
        if by_evidence:
            currently_selected = get_selected_evidence() or {}
            selected_id = currently_selected.get("id")
            event_key = key + "_event"
            if st.session_state.get(event_key) != selected_id:
                st.session_state[event_key] = selected_id if selected_id in by_evidence else None
            chosen_id = event_area.selectbox(
                ui.t("ux_jump_finding"), list(by_evidence), index=None, key=event_key,
                format_func=lambda eid: (
                    f"{by_evidence[eid]['start']:.3f}–{by_evidence[eid]['end']:.3f} s · "
                    f"{ui.t(by_evidence[eid]['method'])} · {ui.t(by_evidence[eid]['channel'])}"
                ),
                on_change=_select_evidence, args=(event_key, by_evidence),
            )
            event_area.button(
                ui.t("ux_jump_go"), key=key + "_find_go", disabled=chosen_id is None,
                on_click=_jump_to_finding_item, args=(key, rec, by_evidence.get(chosen_id)),
            )

    if not selected_ids:
        st.info(ui.t("choose_channels"))

    tab_wave, tab_spec = st.tabs([ui.t("view_signals"), ui.t("spectra")])
    with tab_wave:
        if readings:
            with st.container(key="ux_signal_inspection"):
                chart, controls = st.columns((2.3, 1.15), gap="small")
                with controls:
                    with st.popover(ui.t("ux_channel_scales"), width="stretch"):
                        scales = _channel_scales(ui, key, readings)
                    fig, downsampled = _waveform_figure(
                        ctx, readings, scales, trace_mode, start=start, end=end,
                        stages=stages, events=events, highlighted_event=get_selected_evidence(),
                    )
                    with st.expander(ui.t("ux_inspector"), expanded=True):
                        _cursor_measurement(ctx, key, readings, fig)
                with chart:
                    ux_plot(ui, fig, "ux_lab_waveform", export=True, fixed_axes=True)
                    st.caption(ui.t("ux_downsample_warning") if downsampled else ui.t("plot_note"))

    with tab_spec:
        if spectra:
            _spectral_views(
                ctx,
                rec,
                spectra,
                {
                    "start": start,
                    "end": end,
                    "bands": bands,
                    "bandpass": bandpass,
                    "notch_hz": notch,
                    "welch": {"taper": "hann", "segment_s": 4, "overlap_fraction": 0.5, "scaling": "density"},
                    "recording_sha256": rec["digest"],
                },
            )
        else:
            st.info(ui.t("no_measurable"))
