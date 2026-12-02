"""Flagship EEG Laboratory workspace with synchronized waveforms, overlays, navigator, and spectral views."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from hypnotrust.studio.findings import findings as collect_findings
from hypnotrust.studio.signal_io import MAX_WINDOW_S, SignalWindow, open_edf, read_window
from hypnotrust.studio.sleep import recording_annotations
from hypnotrust.studio.spectral import DEFAULT_BANDS, describe, display_indices, fft, process, spectrogram
from hypnotrust.studio.ui_common import channel_text, csv_download
from .shell import UXContext, get_selected_evidence, set_selected_evidence
from .tokens import ux_plot, ux_plot_layout

STAGE_LEVELS = ("Unknown", "N3", "N2", "N1", "REM", "Wake")
from .measurement import measure_interval

WINDOW_PRESETS = (5.0, 10.0, 30.0, 60.0, 120.0, 300.0)
SCALE_PRESETS = (0.0, 50.0, 100.0, 250.0, 500.0, 1000.0)


def trace_indices(values: np.ndarray, limit: int = 3200) -> tuple[np.ndarray, bool]:
    """Min-max envelope decimation preserving peaks while flagging downsampling."""
    if len(values) <= limit:
        return np.arange(len(values)), False
    edges = np.linspace(0, len(values), limit // 2, dtype=int)
    indices = [0, len(values) - 1]
    for left, right in zip(edges, edges[1:]):
        part = values[left:right]
        indices.extend((left + int(np.argmin(part)), left + int(np.argmax(part))))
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
    return read_window(edf, ch, start, span)


def _shift_window(key: str, duration: float, sign: int, step: float | None = None) -> None:
    span = float(st.session_state.get(key + "_span", 30.0))
    start = float(st.session_state.get(key + "_start", 0.0))
    inc = step if step is not None else span
    new_start = max(0.0, min(max(0.0, duration - span), start + sign * inc))
    st.session_state[key + "_start"] = new_start
    st.session_state[key + "_jump_ts"] = new_start


def _set_preset_span(key: str, duration: float, new_span: float) -> None:
    span = min(float(duration), MAX_WINDOW_S, float(new_span))
    start = float(st.session_state.get(key + "_start", 0.0))
    st.session_state[key + "_span"] = span
    st.session_state[key + "_start"] = max(0.0, min(max(0.0, duration - span), start))


def _apply_selected_span(key: str, duration: float) -> None:
    span = st.session_state.get(key + "_span_preset")
    if span is not None:
        _set_preset_span(key, duration, span)
        st.session_state[key + "_jump_ts"] = st.session_state[key + "_start"]


def _jump_timestamp(key: str, duration: float) -> None:
    span = float(st.session_state.get(key + "_span", 30.0))
    target = float(st.session_state.get(key + "_jump_ts", 0.0))
    st.session_state[key + "_start"] = max(0.0, min(max(0.0, duration - span), target))


def _jump_to_finding_item(key: str, rec: dict, finding: dict) -> None:
    dur = float(rec["duration"])
    start = max(0.0, float(finding["start"]))
    end = min(dur, float(finding["end"]))
    span = min(dur, MAX_WINDOW_S, max(10.0, end - start))
    st.session_state[key + "_start"] = min(start, max(0.0, dur - span))
    st.session_state[key + "_span"] = span
    st.session_state[key + "_jump_ts"] = st.session_state[key + "_start"]
    ch_idx = finding.get("channel_index")
    if isinstance(ch_idx, int) and ch_idx >= 0:
        cur = list(st.session_state.get(key + "_channels") or [])
        if ch_idx not in cur:
            st.session_state[key + "_channels"] = [ch_idx, *cur][:8]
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
    if stages:
        levels = {label: index for index, label in enumerate(STAGE_LEVELS)}
        x = [r["start"] for r in stages] + [stages[-1]["start"] + 30]
        y = [levels.get(r["stage"], 0) for r in stages] + [levels.get(stages[-1]["stage"], 0)]
        labels = [r["stage"] for r in stages] + [stages[-1]["stage"]]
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
    fig.update_xaxes(range=(0.0, float(rec["duration"])))
    fig = ux_plot_layout(fig, None, None, height=96, tokens=tk, show_legend=False)
    fig.update_layout(margin={"l": 56, "r": 18, "t": 8, "b": 22})
    return fig


def _waveform_figure(
    ctx: UXContext,
    readings: list[tuple[dict, SignalWindow, np.ndarray | None]],
    scale: float,
    trace_mode: str,
    drag_mode: str,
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
                        f"<b>{ch['label']}</b><br>"
                        + ui.t("sample") + " %{customdata}<br>"
                        + ui.t("elapsed") + " %{x:.3f} s<br>"
                        + "%{y:.3g} " + (window.unit or "") + "<extra></extra>"
                    ),
                ),
                row=i,
                col=1,
            )
        clipped = scale > 0 and window.unit == "µV" and any(
            np.any(np.abs(layer_values) > scale) for _, layer_values, _, _ in layers
        )
        title = window.unit or ui.t("unknown_unit")
        if clipped:
            title += " · " + ui.t("ux_clipped")
        fig.update_yaxes(
            title_text=title,
            row=i,
            col=1,
            range=[-scale, scale] if scale > 0 and window.unit == "µV" else None,
        )

    # Event & artifact overlays
    for event in events[:80]:
        row = "all" if event["channel"] < 0 else rows_by_channel.get(event["channel"])
        if row:
            ev_color = tk.event_colors.get(event.get("kind", "quality"), tk.palette[5])
            fig.add_vrect(
                x0=max(start, event["start"]),
                x1=min(end, event["end"]),
                col=1,
                row=row,
                fillcolor=ev_color,
                opacity=0.16,
                line_width=0,
                layer="below",
            )

    # Highlight currently inspected event if inside view
    if highlighted_event:
        hs, he = float(highlighted_event["start"]), float(highlighted_event["end"])
        if hs < end and he > start:
            h_ch = highlighted_event.get("channel_index", highlighted_event.get("channel", -1))
            h_row = "all" if h_ch is None or h_ch < 0 else rows_by_channel.get(h_ch, "all")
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

    fig.update_xaxes(range=(start, end), showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1)
    fig.update_xaxes(title_text=ui.t("elapsed"), row=len(titles), col=1)
    fig.update_annotations(font_size=11.5, xanchor="left", x=0.005)
    height = max(290, len(readings) * 150 + (78 if show_stages else 20))
    fig = ux_plot_layout(fig, height=height, tokens=tk)
    fig.update_layout(dragmode=drag_mode, hovermode="x")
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


def lab_page(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.need_recording()
    if rec is None:
        return

    key = "lab_" + rec["id"]
    dur = float(rec["duration"])
    max_span = min(dur, MAX_WINDOW_S)
    min_span = min(0.5, max_span)

    # Initialize state safely
    if key + "_start" not in st.session_state:
        st.session_state[key + "_start"] = 0.0
    if key + "_span" not in st.session_state:
        st.session_state[key + "_span"] = min(30.0, max_span)
    st.session_state[key + "_span"] = max(min_span, min(max_span, float(st.session_state[key + "_span"])))
    st.session_state[key + "_start"] = max(0.0, min(max(0.0, dur - st.session_state[key + "_span"]), float(st.session_state[key + "_start"])))

    # Compact Workstation Signal Toolbar
    with st.container(key="ux_lab_toolbar", border=True):
        # Row 1: Channel selection, Display Mode, Stage overlay, Amplitude scale
        c_ch, c_mode, c_stg, c_scale = st.columns((2.4, 1.35, 1.15, 1.2))
        by_idx = {ch["index"]: ch for ch in rec["channels"]}
        defaults = [ch["index"] for ch in rec["channels"] if ch["kind"] == "EEG"][:2] or [rec["channels"][0]["index"]]
        selected_ids = c_ch.multiselect(
            ui.t("choose_channels"),
            list(by_idx),
            default=[i for i in defaults if i in by_idx],
            format_func=lambda i: channel_text(by_idx[i]),
            max_selections=8,
            key=key + "_channels",
        )
        channels = [by_idx[i] for i in selected_ids]

        trace_mode = c_mode.segmented_control(
            ui.t("ux_trace_mode"),
            ("raw", "filtered", "overlay"),
            default="raw",
            format_func=lambda m: ui.t(f"ux_trace_{m}"),
            key=key + "_trace_mode",
        ) or "raw"

        stage_source = c_stg.selectbox(
            ui.t("display_stages"),
            ("annotated", "predicted", "stages_off"),
            format_func=ui.t,
            key=key + "_source",
        )

        scale_preset = c_scale.selectbox(
            ui.t("ux_scale_preset"),
            SCALE_PRESETS,
            index=0,
            format_func=lambda v: ui.t("ux_scale_auto") if v == 0 else f"±{v:g} µV",
            key=key + "_scale_preset",
        )

        # Row 2: Window presets, Navigation, Timestamp jump, Jump to Finding, Drag mode
        r2_pres, r2_nav, r2_jump, r2_drag = st.columns((2.1, 2.2, 1.5, 0.9), vertical_alignment="bottom")

        with r2_pres:
            avail_presets = [p for p in WINDOW_PRESETS if p <= max_span + 1e-6] or [max_span]
            cur_span = float(st.session_state[key + "_span"])
            closest = min(avail_presets, key=lambda p: abs(p - cur_span))
            st.segmented_control(
                ui.t("ux_window_preset"),
                avail_presets,
                default=closest,
                format_func=lambda p: f"{int(p)} s",
                key=f"{key}_span_preset",
                on_change=_apply_selected_span,
                args=(key, dur),
            )
        with r2_nav:
            start = float(st.session_state[key + "_start"])
            span = float(st.session_state[key + "_span"])
            paging = (
                ("previous_window", -1, None, ":material/keyboard_double_arrow_left:"),
                ("previous_epoch", -1, 30.0, ":material/chevron_left:"),
                ("next_epoch", 1, 30.0, ":material/chevron_right:"),
                ("next_window", 1, None, ":material/keyboard_double_arrow_right:"),
            )
            for cell, (lbl, sign, step, icon) in zip(st.columns(len(paging)), paging):
                disabled = start <= 0.0 if sign < 0 else start >= max(0.0, dur - span) - 1e-6
                cell.button(
                    "",
                    help=ui.t(lbl),
                    icon=icon,
                    on_click=_shift_window,
                    args=(key, dur, sign, step),
                    disabled=disabled,
                    key=f"{key}_nav_{lbl}",
                    width="stretch",
                )

        with r2_jump:
            if key + "_jump_ts" not in st.session_state:
                st.session_state[key + "_jump_ts"] = float(st.session_state[key + "_start"])
            j_in, j_btn = st.columns((2.0, 1.0), vertical_alignment="bottom")
            j_in.number_input(
                ui.t("ux_jump_time"),
                min_value=0.0,
                max_value=max(0.0, dur - min_span),
                step=1.0,
                format="%.1f",
                key=key + "_jump_ts",
            )
            j_btn.button(
                ui.t("ux_jump_go"),
                on_click=_jump_timestamp,
                args=(key, dur),
                key=key + "_jump_btn",
                width="stretch",
            )

        with r2_drag:
            drag_mode = r2_drag.segmented_control(
                "Mode",
                ("zoom", "pan"),
                default="zoom",
                format_func=lambda m: "Zoom" if m == "zoom" else "Pan",
                key=key + "_drag",
                label_visibility="collapsed",
            ) or "zoom"

        # Row 3: Channel visibility filter, Jump to Finding, Exploratory Filters
        r3_vis, r3_find, r3_ov, r3_filt = st.columns((1.7, 2.0, 1.1, 1.4), vertical_alignment="center")
        with r3_vis:
            visible_ids = st.multiselect(
                ui.t("ux_channel_visibility"),
                [ch["index"] for ch in channels],
                default=[ch["index"] for ch in channels],
                format_func=lambda i: by_idx[i]["label"],
                key=key + "_visible_chs",
            )
        with r3_find:
            rec_findings = collect_findings(ui.registry, rec)
            if rec_findings:
                f_by_id = {f["id"]: f for f in rec_findings[:150]}
                f_sel, f_btn = st.columns((3.0, 1.1), vertical_alignment="bottom")
                chosen_fid = f_sel.selectbox(
                    ui.t("ux_jump_finding"),
                    list(f_by_id),
                    format_func=lambda fid: f"{f_by_id[fid]['start']:.1f}s · {ui.t(f_by_id[fid]['method'])} ({f_by_id[fid]['channel']})",
                    key=key + "_find_sel",
                )
                f_btn.button(
                    ui.t("ux_jump_go"),
                    key=key + "_find_go",
                    on_click=_jump_to_finding_item,
                    args=(key, rec, f_by_id[chosen_fid]),
                    width="stretch",
                )
            else:
                st.caption(f"{ui.t('ux_jump_finding')}: {ui.t('no_events')}")

        overlays = r3_ov.toggle(ui.t("flag_intervals"), value=True, key=key + "_overlays")

        with r3_filt:
            with st.popover(ui.t("filtering"), width="stretch"):
                bp_on = st.checkbox(ui.t("bandpass"), value=(trace_mode != "raw"), key=key + "_bp_on")
                low_hz = st.number_input(ui.t("lower_hz"), 0.1, 150.0, 0.5, step=0.1, disabled=not bp_on, key=key + "_bp_low")
                high_hz = st.number_input(ui.t("upper_hz"), 0.2, 200.0, 30.0, step=0.5, disabled=not bp_on, key=key + "_bp_high")
                notch_hz = st.selectbox(
                    ui.t("notch"),
                    (0.0, 50.0, 60.0),
                    format_func=lambda v: f"{v:g} Hz" if v else ui.t("off"),
                    key=key + "_notch",
                )

    bandpass = (low_hz, high_hz) if (bp_on or trace_mode in {"filtered", "overlay"}) else None
    notch = notch_hz or None

    visible_channels = [ch for ch in channels if ch["index"] in set(visible_ids)]
    if not visible_channels:
        st.info(ui.t("choose_channels"))
        return

    start = float(st.session_state[key + "_start"])
    span = min(float(st.session_state[key + "_span"]), max(0.1, dur - start))
    end = start + span

    edf = open_edf(ui.raw(rec))
    bands = ui.registry.setting("bands", DEFAULT_BANDS)
    readings, spectra = [], []
    raw_path_str = str(ui.raw(rec))

    for ch in visible_channels:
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

    events = ui.registry.window_events(rec["id"], start, end) if overlays else []
    cur_ev = get_selected_evidence()
    if events and (cur_ev is None or cur_ev.get("recording") != rec["id"]):
        # Pre-populate Evidence Panel with first visible event for this recording
        ev0 = dict(events[0])
        ev0.setdefault("channel_index", ev0["channel"])
        ev0["channel"] = by_idx.get(ev0["channel"], {}).get("label", ui.t("stage_window"))
        ev0["recording"] = rec["id"]
        set_selected_evidence(ev0)

    # Full-recording navigator strip
    st.plotly_chart(
        _navigator_strip(ctx, rec, stages, start, end),
        width="stretch",
        theme=None,
        key="ux_lab_navigator",
        config={"displayModeBar": False},
    )

    # Main Waveform + Synchronized Spectral Tabs
    tab_wave, tab_spec = st.tabs([ui.t("view_signals"), ui.t("spectra")])
    with tab_wave:
        if readings:
            fig, downsampled = _waveform_figure(
                ctx,
                readings,
                scale_preset,
                trace_mode,
                drag_mode,
                start=start,
                end=end,
                stages=stages,
                events=events,
                highlighted_event=get_selected_evidence(),
            )
            with st.expander(ui.t("ux_inspector")):
                idx = st.selectbox(ui.t("choose_channels"), range(len(readings)),
                                   format_func=lambda i: channel_text(readings[i][0]), key=key + "_inspect_ch")
                channel, raw, _ = readings[idx]
                count = len(raw.values)
                if count:
                    a, b = (0, 0) if count == 1 else st.slider(
                        ui.t("ux_sample_pair"), 0, count - 1, (0, count - 1),
                        key=f"{key}_ab_{channel['index']}_{start}_{span}",
                    )
                    try:
                        metrics = measure_interval(raw.time, raw.values, a, b)
                    except ValueError:
                        st.info(ui.t("no_measurable"))
                    else:
                        st.table({label if label.endswith("(s)") else f"{label} ({raw.unit})": [value]
                                  for label, value in metrics.items()})
                        fig.add_vrect(x0=raw.time[a], x1=raw.time[b], fillcolor="#729cf5",
                                      opacity=0.08, line_width=0)
                else:
                    st.info(ui.t("no_measurable"))
            ux_plot(ui, fig, "ux_lab_waveform", export=True)
            note = ui.t("ux_downsample_warning") if downsampled else ui.t("plot_note")
            st.caption(f"{note} · {ui.t('ux_zoom_pan_hint')}")

        # Inline quick event selector for the visible window to sync with Evidence Panel
        if events:
            ev_map = {e["id"]: e for e in events}
            sel_ev = st.selectbox(
                ui.t("selected_event"),
                list(ev_map),
                format_func=lambda eid: (
                    f"{ev_map[eid]['start']:.1f}–{ev_map[eid]['end']:.1f} s · "
                    f"{by_idx.get(ev_map[eid]['channel'], {}).get('label', ui.t('stage_window'))} · "
                    f"{ui.t(ev_map[eid]['method'])} [{ui.t(ev_map[eid]['review_status'])}]"
                ),
                key=f"{key}_win_ev_sel",
            )
            if sel_ev:
                chosen_ev = dict(ev_map[sel_ev])
                chosen_ev["channel_index"] = chosen_ev["channel"]
                chosen_ev["channel"] = by_idx.get(chosen_ev["channel"], {}).get("label", ui.t("stage_window"))
                chosen_ev["source"] = chosen_ev.get("kind", "quality")
                set_selected_evidence(chosen_ev)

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
