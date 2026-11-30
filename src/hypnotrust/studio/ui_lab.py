"""Windowed signal inspection and exploratory spectral analysis."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .signal_io import open_edf, read_window
from .spectral import DEFAULT_BANDS, describe, display_indices, fft, process, spectrogram
from .ui_common import PALETTE, UI, channel_text, configure_window, csv_download, layout, picked_channels, plot


def _shift(key: str, duration: float, sign: int):
    span = st.session_state[key + "_span"]
    start = st.session_state[key + "_start"]
    st.session_state[key + "_start"] = max(0.0, min(duration - span, start + sign * span))


def _waveform(ui: UI, readings, scale: float) -> go.Figure:
    fig = make_subplots(rows=len(readings), cols=1, shared_xaxes=True,
                        subplot_titles=[channel_text(ch) for ch, _, _ in readings],
                        vertical_spacing=min(0.11, 0.3 / len(readings)))
    for i, (ch, window, processed) in enumerate(readings, 1):
        ids = display_indices(len(window.values))
        times = window.time[ids]
        samples = np.rint(times * window.fs).astype(int)
        for marker, values, color in (("original", window.values, PALETTE[0]),
                                       ("processed", processed, PALETTE[1])):
            if values is None:
                continue
            fig.add_trace(go.Scattergl(
                x=times, y=values[ids], mode="lines", name=ui.t(marker), legendgroup=marker,
                showlegend=i == 1, line={"color": color, "width": 1.15},
                customdata=samples, hovertemplate=(
                    ui.t("sample") + " %{customdata}<br>"
                    + ui.t("elapsed") + " %{x:.3f}<br>%{y:.3g} " + window.unit + "<extra></extra>"
                ),
            ), row=i, col=1)
        fig.update_yaxes(title_text=window.unit or ui.t("unknown_unit"), row=i, col=1,
                         range=[-scale, scale] if scale and window.unit == "µV" else None)
    fig.update_xaxes(title_text=ui.t("elapsed"), row=len(readings), col=1)
    return layout(fig, height=max(325, len(readings) * 195))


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


def lab_page(ui: UI):
    rec = ui.need_recording()
    if rec is None:
        return
    with st.container(border=True):
        st.subheader(ui.t("view_signals"))
        key = "lab_" + rec["id"]
        defaults = [ch["index"] for ch in rec["channels"] if ch["kind"] == "EEG"][:2]
        channels = picked_channels(ui, rec["channels"], key + "_channels",
                                   defaults=defaults or (rec["channels"][0]["index"],))
        start, span = configure_window(ui, rec["duration"], key)
        a, b, c = st.columns((1, 1, 2))
        a.button(ui.t("previous_window"), on_click=_shift, args=(key, rec["duration"], -1), disabled=start == 0)
        b.button(ui.t("next_window"), on_click=_shift, args=(key, rec["duration"], 1),
                 disabled=start >= rec["duration"] - span)
        scale = c.number_input(ui.t("amplitude_scale"), 0.0, 5000.0, 0.0, step=10.0)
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
    if readings:
        plot(ui, _waveform(ui, readings, scale), "lab_waveform", export=True)
        st.caption(ui.t("plot_note"))
    if spectra:
        _spectral_views(ui, rec, spectra, {
            "start": start, "end": start + span, "bands": bands, "bandpass": bandpass, "notch_hz": notch,
            "welch": {"taper": "hann", "segment_s": 4, "overlap_fraction": 0.5, "scaling": "density"},
            "recording_sha256": rec["digest"],
        })
    else:
        st.info(ui.t("no_measurable"))
