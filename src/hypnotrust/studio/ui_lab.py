"""Windowed signal inspection and exploratory spectral analysis."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .design import plot_tokens
from .signal_io import open_edf, read_window
from .sleep import recording_annotations
from .spectral import DEFAULT_BANDS, describe, display_indices, fft, process, spectrogram
from .ui_common import UI, channel_text, configure_window, csv_download, jump_to_lab, layout, picked_channels, plot, review_form

STAGE_LEVELS = ("Unknown", "N3", "N2", "N1", "REM", "Wake")


def _shift(key: str, duration: float, sign: int, step: float | None = None):
    span = st.session_state[key + "_span"]
    start = st.session_state[key + "_start"]
    increment = step if step is not None else span
    st.session_state[key + "_start"] = max(0.0, min(duration - span, start + sign * increment))


def trace_indices(values: np.ndarray, limit=3200) -> np.ndarray:
    """Keep local minima and maxima in the rendered trace."""
    if len(values) <= limit:
        return np.arange(len(values))
    edges = np.linspace(0, len(values), limit // 2, dtype=int)
    indices = [0, len(values) - 1]
    for left, right in zip(edges, edges[1:]):
        part = values[left:right]
        indices.extend((left + int(np.argmin(part)), left + int(np.argmax(part))))
    return np.unique(indices)


def _stage_strip(stages: list[dict], start: float, end: float):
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


def _waveform(ui: UI, readings, scale: float, *, start=None, end=None,
              stages=None, events=()) -> go.Figure:
    tokens = plot_tokens()
    stage_data = _stage_strip(stages, start, end) if stages and start is not None and end is not None else None
    show_stages = bool(stage_data and stage_data[0])
    titles = ([ui.t("hypnogram")] if show_stages else []) + [channel_text(ch) for ch, _, _ in readings]
    heights = ([0.76] if show_stages else []) + [1.0] * len(readings)
    fig = make_subplots(rows=len(titles), cols=1, shared_xaxes=True, row_heights=heights,
                        vertical_spacing=min(0.10, 0.21 / len(titles)), subplot_titles=titles)
    if show_stages:
        x, y, labels = stage_data
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=ui.t("hypnogram"), showlegend=False,
                                 line={"color": tokens["stage"], "width": 1.8}, customdata=labels,
                                 hovertemplate="%{x:.1f} s · %{customdata}<extra></extra>"), row=1, col=1)
        tickvals = sorted({value for value in y if value is not None})
        fig.update_yaxes(tickvals=tickvals, ticktext=[STAGE_LEVELS[index] for index in tickvals],
                         range=[-0.4, len(STAGE_LEVELS) - 0.6], row=1, col=1)
    first = 2 if show_stages else 1
    rows_by_channel = {}
    for i, (ch, window, processed) in enumerate(readings, first):
        rows_by_channel[ch["index"]] = i
        for marker, values, color in (("original", window.values, tokens["raw"]),
                                       ("processed", processed, tokens["filtered"])):
            if values is None:
                continue
            ids = trace_indices(values)
            times = window.time[ids]
            samples = np.rint(times * window.fs).astype(int)
            fig.add_trace(go.Scattergl(
                x=times, y=values[ids], mode="lines", name=ui.t(marker), legendgroup=marker,
                showlegend=i == first, line={"color": color, "width": 1.15},
                customdata=samples, hovertemplate=(
                    ui.t("sample") + " %{customdata}<br>"
                    + ui.t("elapsed") + " %{x:.3f}<br>%{y:.3g} " + window.unit + "<extra></extra>"
                ),
            ), row=i, col=1)
        fig.update_yaxes(title_text=window.unit or ui.t("unknown_unit"), row=i, col=1,
                         range=[-scale, scale] if scale and window.unit == "µV" else None)
    if start is not None and end is not None:
        palette = tokens["palette"]
        colors = {"quality": palette[5], "deviations": palette[2], "staging": palette[3]}
        for event in events[:80]:
            row = "all" if event["channel"] < 0 else rows_by_channel.get(event["channel"])
            if row:
                fig.add_vrect(x0=max(start, event["start"]), x1=min(end, event["end"]), col=1, row=row,
                              fillcolor=colors[event["kind"]], opacity=0.16, line_width=0, layer="below")
        fig.update_xaxes(range=(start, end), showspikes=True)
    fig.update_xaxes(title_text=ui.t("elapsed"), row=len(titles), col=1)
    fig.update_annotations(font_size=12)
    return layout(fig, height=max(260, len(readings) * 143 + (102 if show_stages else 22)))


def _filters(ui: UI) -> tuple[tuple[float, float] | None, float | None]:
    with st.expander(ui.t("filtering")):
        a, b, c = st.columns(3)
        chosen = st.checkbox(ui.t("bandpass"))
        lower = a.number_input(ui.t("lower_hz"), 0.1, 150.0, 0.5, step=0.1,
                               disabled=not chosen, key="lab_filter_low")
        upper = b.number_input(ui.t("upper_hz"), 0.2, 200.0, 30.0, step=0.5,
                               disabled=not chosen, key="lab_filter_high")
        notch = c.selectbox(ui.t("notch"), (0.0, 50.0, 60.0),
                            format_func=lambda value: f"{value:g} Hz" if value else ui.t("off"),
                            key="lab_filter_notch")
    return (lower, upper) if chosen else None, notch or None


def _spectral_views(ui: UI, rec: dict, spectra: list, settings: dict):
    st.subheader(ui.t("spectra"))
    tabs = ("psd", "fft", "spectrogram", "band_power")
    psd_tab, fft_tab, spec_tab, band_tab = st.tabs([ui.t(name) for name in tabs])
    psd_fig, fft_fig, band_fig = go.Figure(), go.Figure(), go.Figure()
    for ch, window, values, result, freq, power in spectra:
        code = channel_text(ch)
        psd_fig.add_trace(go.Scatter(x=freq, y=power, name=code, mode="lines"))
        f, magnitude = fft(values, window.fs)
        ids = display_indices(int(np.searchsorted(f, 80, side="right")))
        fft_fig.add_trace(go.Scatter(x=f[ids], y=magnitude[ids], name=code, mode="lines"))
        band_fig.add_bar(x=[ui.t(b) for b in result["band_power"]],
                         y=list(result["band_power"].values()), name=code)
    with psd_tab:
        psd_fig.update_xaxes(range=(0, min(80, max(spec[4][-1] for spec in spectra))))
        plot(ui, layout(psd_fig, ui.t("frequency"), "µV² / Hz"), "spectral_psd", export=True)
    with fft_tab:
        plot(ui, layout(fft_fig, ui.t("frequency"), "µV"), "spectral_fft", export=True)
    with spec_tab:
        ii = st.selectbox(ui.t("channel"), range(len(spectra)),
                          format_func=lambda index: channel_text(spectra[index][0]), key="spec_channel")
        ch, window, values, *_ = spectra[ii]
        f, t, p = spectrogram(values, window.fs)
        max_f = int(np.searchsorted(f, 80, side="right"))
        ids = display_indices(t.size, 1200)
        d = np.where(p[:max_f, ids] > 0, p[:max_f, ids], np.nan)
        fig = go.Figure(go.Heatmap(x=t[ids] + window.time[0], y=f[:max_f],
                                  z=10 * np.log10(d), colorscale="Viridis",
                                  colorbar={"title": "dB re µV²/Hz"}))
        plot(ui, layout(fig, ui.t("elapsed"), ui.t("frequency")), "spectral_map", export=True)
    with band_tab:
        band_fig.update_layout(barmode="group")
        plot(ui, layout(band_fig, y="µV²"), "spectral_bands", export=True)
        st.caption(ui.t("bands_note"))
    measurements = []
    features = []
    for ch, window, _, stats, _, _ in spectra:
        a, b = float(window.time[0]), float(window.time[-1] + 1 / window.fs)
        measurements.append({"channel": ch["index"], "label": ch["label"], "start": a, "end": b,
                             "unit": window.unit, "fs": window.fs, "measurements": stats})
        flattened = {k: v for k, v in stats.items() if not isinstance(v, (list, dict))}
        flattened.update({f"{band}_µV²": val for band, val in stats["band_power"].items()})
        flattened.update({f"{band}_relative": val for band, val in stats["relative_power"].items()})
        features.append({"recording": rec["id"][:8], "channel": channel_text(ch),
                         "start": a, "end": b, "fs": window.fs, **flattened})
    ui.show(features)
    a, b = st.columns(2)
    with a:
        csv_download(ui, features, "spectral_features")
    if b.button(ui.t("save_spectral"), type="primary"):
        ui.registry.save_analysis(rec["id"], "spectral", settings, {"channels": measurements})
        st.success(ui.t("saved"))


def _toolbar(ui: UI, rec: dict, key: str):
    with st.container(key="lab_toolbar", border=True):
        defaults = [ch["index"] for ch in rec["channels"] if ch["kind"] == "EEG"][:2]
        channels_col, stages_col, scale_col = st.columns((2, 1.2, 1.0))
        with channels_col:
            channels = picked_channels(ui, rec["channels"], key + "_channels",
                                       defaults=defaults or (rec["channels"][0]["index"],))
        source = stages_col.selectbox(ui.t("display_stages"), ("annotated", "predicted", "stages_off"),
                                     format_func=ui.t, key=key + "_source")
        scale = scale_col.number_input(ui.t("amplitude_scale"), 0.0, 5000.0, 0.0, step=10.0)
        interval, navigation = st.columns((1, 1.55), vertical_alignment="bottom")
        with interval:
            start, span = configure_window(ui, rec["duration"], key, default=30)
        with navigation:
            paging = (("previous_window", -1, None), ("previous_epoch", -1, 30),
                      ("next_epoch", 1, 30), ("next_window", 1, None))
            for cell, (label, sign, step) in zip(st.columns(len(paging)), paging):
                disabled = start <= 0 if sign < 0 else start >= rec["duration"] - span
                cell.button(ui.t(label), on_click=_shift, args=(key, rec["duration"], sign, step),
                            disabled=disabled, width="stretch")
    return channels, source, start, span, scale


def _review_queue(ui: UI, rec: dict, start: float, end: float):
    st.subheader(ui.t("review_queue_lab"))
    scope = st.radio(ui.t("data_scope"), ("events_all", "events_in_window"),
                     format_func=ui.t, key=f"lab_queue_scope_{rec['id']}", label_visibility="collapsed")
    a, b = (start, end) if scope == "events_in_window" else (0, rec["duration"])
    events = ui.registry.window_events(rec["id"], a, b, pending_only=True)
    if not events:
        st.caption(ui.t("no_pending_events"))
        return
    by_id = {event["id"]: event for event in events}
    names = {ch["index"]: ch["label"] for ch in rec["channels"]}

    def label(identifier):
        row = by_id[identifier]
        return f"{row['start']:.1f} s · {names.get(row['channel'], ui.t('stage_window'))} · {ui.t(row['method'])}"

    chosen = st.selectbox(ui.t("selected_event"), list(by_id), format_func=label, key="lab_event_" + rec["id"])
    if len(events) == 150:
        st.caption(ui.t("timeline_limit", visible=len(events), total="≥150"))
    if chosen:
        event = by_id[chosen]
        st.caption(ui.t(event["method"]))
        channel = event["channel"] if event["channel"] >= 0 else None
        st.button(ui.t("open_lab"), on_click=jump_to_lab, args=(rec, event["start"], event["end"], channel),
                  width="stretch", key="lab_jump_event")
        with st.expander(ui.t("review_status")):
            review_form(ui, event, prefix="lab_")


def lab_page(ui: UI):
    rec = ui.need_recording()
    if rec is None:
        return
    key = "lab_" + rec["id"]
    channels, source, start, span, scale = _toolbar(ui, rec, key)
    bandpass, notch = _filters(ui)
    if not channels:
        st.info(ui.t("choose_channels"))
        return
    edf = open_edf(ui.raw(rec))
    bands = ui.registry.setting("bands", DEFAULT_BANDS)
    readings, spectra = [], []
    for ch in channels:
        try:
            window = read_window(edf, ch, start, span)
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
            # Never save an unfiltered spectrum stamped with failed filter settings.
            if (bandpass or notch) and processed is None:
                continue
            values = window.values if processed is None else processed
            try:
                stats, f, power = describe(values, window.fs, bands)
                spectra.append((ch, window, values, stats, f, power))
            except ValueError as error:
                st.warning(f"{channel_text(ch)} · {ui.t(str(error))}")
    display, analysis = st.tabs([ui.t("view_signals"), ui.t("spectra")])
    end = start + span
    with display:
        signal, review = st.columns((3.45, 1.25))
        with signal:
            stages = []
            if source == "annotated":
                stages = recording_annotations(ui.registry, rec["id"], edf=edf)["epochs"]
            if source == "predicted":
                stage = ui.registry.latest(rec["id"], "staging").get("staging")
                stages = stage["result"]["epochs"] if stage else []
            if source != "stages_off" and not stages:
                st.caption(ui.t("no_annotations" if source == "annotated" else "no_predictions"))
            overlays = st.checkbox(ui.t("flag_intervals"), value=True, key=key + "_overlays")
            events = ui.registry.window_events(rec["id"], start, end) if overlays else []
            if readings:
                plot(ui, _waveform(ui, readings, scale, start=start, end=end, stages=stages, events=events),
                     "lab_waveform", export=True)
                st.caption(ui.t("plot_note"))
        with review:
            _review_queue(ui, rec, start, end)
    with analysis:
        if spectra:
            _spectral_views(ui, rec, spectra, {
                "start": start, "end": end, "bands": bands, "bandpass": bandpass, "notch_hz": notch,
                "welch": {"taper": "hann", "segment_s": 4, "overlap_fraction": 0.5, "scaling": "density"},
                "recording_sha256": rec["digest"],
            })
        else:
            st.info(ui.t("no_measurable"))
