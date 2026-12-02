"""Cohort Analytics, Transition Explorer, Respiratory Research, EEG Biomarkers, Reports, Settings, and Docs."""

from __future__ import annotations

from html import escape
import importlib.util
import json
from statistics import mean

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from hypnotrust.studio.cap import respiratory_endpoint_requirements
from hypnotrust.studio.i18n import translate
from hypnotrust.studio.research import cognitive_features, coherence, oxygen_summary, participant_summary, participant_trajectory
from hypnotrust.studio.signal_io import open_edf, read_window
from hypnotrust.studio.sleep import delta_trajectories, recording_annotations, stage_summary
from hypnotrust.studio.spectral import DEFAULT_BANDS, describe
from hypnotrust.studio.ui_common import OPERATION_ERRORS, channel_text, configure_window, csv_download, picked_channels
from hypnotrust.studio.ui_research import documentation_page as _legacy_docs, settings_page as _legacy_settings
from .fixtures import synthetic_biomarker_cohort_fixture
from .integration import RespiratorySource, SyntheticRespiratorySource, WorkstationReview
from .page_lab import trace_indices
from .pages_analysis import _hypnogram_single
from .shell import UXContext, paginated_table, set_selected_evidence
from .timeline import TimeWindow, recording_window
from .tokens import status_pill_html, ux_plot, ux_plot_layout


def _scope_records(ctx: UXContext, key_prefix: str) -> list[dict]:
    ui = ctx.ui
    if not ui.recordings:
        return []
    choices = ("imported_scope", "synthetic_data")
    real = any(r["dataset"] != "synthetic" for r in ui.recordings)
    scope = st.segmented_control(
        ui.t("data_scope"),
        choices,
        default=choices[int(not real)],
        format_func=ui.t,
        key=f"{key_prefix}_scope",
    ) or choices[int(not real)]
    records = [r for r in ui.recordings if (r["dataset"] == "synthetic") == (scope == "synthetic_data")]

    c1, c2, c3 = st.columns((1.1, 1.1, 2.0))
    cohorts = sorted({r["cohort"] for r in records if r["cohort"]})
    sel_cohorts = c1.multiselect(ui.t("cohort_filter"), cohorts, key=f"{key_prefix}_cohorts")
    if sel_cohorts:
        records = [r for r in records if r["cohort"] in sel_cohorts]
    people = sorted({r["participant"] for r in records})
    sel_people = c2.multiselect(ui.t("participant_filter"), people, key=f"{key_prefix}_people")
    if sel_people:
        records = [r for r in records if r["participant"] in sel_people]

    by_id = {r["id"]: r for r in records}
    ids = c3.multiselect(
        ui.t("select_records"),
        list(by_id),
        default=list(by_id)[:4],
        format_func=lambda k: ui.label(by_id[k]),
        max_selections=20,
        key=f"{key_prefix}_recs_{scope}",
    )
    return [by_id[i] for i in ids]


def _common_eeg_channels(records: list[dict]) -> dict[str, dict[str, dict]]:
    per_record: dict[str, dict[str, dict]] = {}
    for rec in records:
        counts: dict[str, list[dict]] = {}
        for ch in rec["channels"]:
            counts.setdefault(ch["label"].strip().casefold(), []).append(ch)
        per_record[rec["id"]] = {
            k: items[0] for k, items in counts.items() if len(items) == 1 and items[0]["kind"] == "EEG"
        }
    return per_record


def _stage_data(ctx: UXContext, rec: dict, source: str) -> tuple[list[dict], dict]:
    ui = ctx.ui
    if source == "predicted":
        stg = ui.registry.latest(rec["id"]).get("staging")
        return (stg["result"]["epochs"], {"staging_analysis": stg["id"]}) if stg else ([], {})
    manual = recording_annotations(ui.registry, rec["id"])
    return manual["epochs"], {"annotations": manual["provenance"]}


def analytics_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    if not ui.recordings:
        st.info(ui.t("empty_records"))
        return
    selected = _scope_records(ctx, "ux_analytics")
    if not selected:
        st.info(ui.t("select_records"))
        return

    source = st.segmented_control(
        ui.t("stage_source"),
        ("annotated", "predicted"),
        default="annotated",
        format_func=ui.t,
        key="ux_analytics_stage_src",
    ) or "annotated"

    summary, stage_rows = [], []
    for rec in selected:
        latest = ui.registry.latest(rec["id"])
        q = latest.get("quality")
        stg = latest.get("staging")
        epochs = stg["result"]["epochs"] if stg else []
        summary.append({
            ui.t("recording"): ui.label(rec),
            ui.t("participant"): rec["participant"],
            ui.t("ux_night_info"): rec.get("night") or "—",
            ui.t("flag_count"): q["result"]["flag_count"] if q else None,
            ui.t("quality_seconds"): (q["result"]["scan_end"] - q["result"]["scan_start"]) if q else None,
            ui.t("window_count"): q["result"]["window_count"] if q else None,
            ui.t("confidence"): round(mean(e["confidence"] for e in epochs), 4) if epochs else None,
            ui.t("entropy"): round(mean(e["entropy"] for e in epochs), 4) if epochs else None,
            ui.t("review_epochs"): sum(bool(e["review"]) for e in epochs) if epochs else None,
        })
        try:
            s_data, _ = _stage_data(ctx, rec, source)
        except OPERATION_ERRORS as err:
            ui.error(err)
            continue
        if s_data:
            durations, _ = stage_summary(s_data)
            for row in durations:
                stage_rows.append({"recording": ui.label(rec), "participant": rec["participant"], **row})

    st.subheader(ui.t("quality_comparison"))
    paginated_table(ui, summary, "ux_analytics_q_tbl", default_page_size=15)
    csv_download(ui, summary, "ux_research_quality")

    st.subheader(ui.t("stage_comparison"))
    if stage_rows:
        fig = go.Figure()
        for stage in dict.fromkeys(r["stage"] for r in stage_rows):
            rows = [r for r in stage_rows if r["stage"] == stage and r["percent"] is not None]
            fig.add_bar(name=stage, x=[r["recording"] for r in rows], y=[r["percent"] for r in rows], marker_color=tk.stage_colors.get(stage))
        fig.update_layout(barmode="stack")
        ux_plot(ui, ux_plot_layout(fig, ui.t("recording"), ui.t("percent"), height=300, tokens=tk), "ux_stage_comparison", export=True)
        paginated_table(ui, stage_rows, "ux_analytics_stg_tbl", default_page_size=15)
    else:
        st.info(ui.t("no_annotations" if source == "annotated" else "no_predictions"))

    by_ch = _common_eeg_channels(selected)
    common = set.intersection(*(set(v) for v in by_ch.values())) if by_ch else set()
    st.subheader(ui.t("band_power"))
    if not common:
        st.info(ui.t("no_shared_eeg"))
        return

    c_ch, c_win = st.columns((1.2, 2.0))
    ch_key = c_ch.selectbox(ui.t("shared_eeg"), sorted(common), key="ux_analytics_eeg")
    with c_win:
        start, window = configure_window(ui, min(r["duration"] for r in selected), "ux_analytics_win", default=30)
    band_cfg = ui.registry.setting("bands", DEFAULT_BANDS)
    sig = (tuple(r["id"] for r in selected), ch_key, start, window, band_cfg)
    if st.button(ui.t("compare"), type="primary", key="ux_analytics_compare"):
        rows, refs = [], set()
        for rec in selected:
            ch = by_ch[rec["id"]][ch_key]
            try:
                reading = read_window(open_edf(ui.raw(rec)), ch, start, window)
                if reading.unit != "µV":
                    continue
                stats, _, _ = describe(reading.values, reading.fs, band_cfg)
            except OPERATION_ERRORS as err:
                ui.error(err)
                continue
            refs.add(tuple(stats["reference_hz"] or []))
            rows.append({
                "recording": ui.label(rec),
                "participant": rec["participant"],
                "channel": ch["label"],
                "start": float(reading.time[0]),
                "end": float(reading.time[-1] + 1 / reading.fs),
                **{name: val for name, val in stats["band_power"].items()},
                **{f"relative_{name}": val for name, val in stats["relative_power"].items()},
            })
        st.session_state["ux_comparison"] = (sig, rows, refs)

    saved = st.session_state.get("ux_comparison")
    if saved and saved[0] == sig and saved[1]:
        _, rows, refs = saved
        metrics = tuple(band_cfg) + (tuple("relative_" + b for b in band_cfg) if len(refs) == 1 else ())
        if len(refs) != 1:
            st.info(ui.t("no_common_bandwidth"))
            rows = [{k: v for k, v in r.items() if not k.startswith("relative_")} for r in rows]
        summarized, cohort = participant_summary(rows, metrics)
        st.caption(ui.t("comparison_note"))
        fig = go.Figure()
        for band in band_cfg:
            fig.add_box(
                x=[ui.t(band) for r in summarized if r[band] is not None],
                y=[r[band] for r in summarized if r[band] is not None],
                name=ui.t(band),
                boxpoints="all",
                showlegend=False,
            )
        ux_plot(ui, ux_plot_layout(fig, ui.t("band_power"), "µV²", height=290, tokens=tk), "ux_compare_bands", export=True)
        t1, t2, t3 = st.tabs([ui.t("by_recording"), ui.t("by_participant"), ui.t("cohort_summary")])
        for tab, vals, tag in [(t1, rows, "recordings"), (t2, summarized, "participants"), (t3, cohort, "cohort")]:
            with tab:
                paginated_table(ui, vals, f"ux_an_{tag}", default_page_size=15)
                csv_download(ui, vals, f"ux_research_{tag}")


def transitions_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    if not ui.recordings:
        st.info(ui.t("empty_records"))
        return
    selected = _scope_records(ctx, "ux_trans")
    if not selected:
        st.info(ui.t("select_records"))
        return

    by_ch = _common_eeg_channels(selected)
    common = set.intersection(*(set(v) for v in by_ch.values())) if by_ch else set()
    if not common:
        st.info(ui.t("no_shared_eeg"))
        return

    c1, c2, c3, c4 = st.columns((1.4, 1.1, 1.0, 1.1))
    common_key = c1.selectbox(ui.t("shared_eeg"), sorted(common), key="ux_trans_eeg")
    source = c2.selectbox(ui.t("stage_source"), ("annotated", "predicted"), format_func=ui.t, key="ux_trans_src")
    k = c3.number_input(ui.t("stability"), 1, 10, 3, key="ux_trans_k")
    half = c4.select_slider(ui.t("half_window"), (15, 20, 30, 45, 60, 90, 120), value=30, key="ux_trans_half")
    direction = st.segmented_control(
        ui.t("direction"),
        ("both_directions", "N2→N3", "N3→N2"),
        default="both_directions",
        format_func=ui.t,
        key="ux_trans_dir",
    ) or "both_directions"

    sig = (tuple(r["id"] for r in selected), common_key, source, k, half, direction)
    if st.button(ui.t("run_transitions"), type="primary", key="ux_trans_run"):
        combined = []
        with st.spinner(ui.t("processing")):
            for rec in selected:
                try:
                    stages, provenance = _stage_data(ctx, rec, source)
                    if not stages:
                        continue
                    ch = by_ch[rec["id"]][common_key]
                    edf = open_edf(ui.raw(rec))
                    rows = delta_trajectories(edf, ch, stages, k, half, None if direction == "both_directions" else direction)
                    rows = [
                        r | {"participant": rec["participant"], "recording": rec["id"], "channel": ch["label"], "stage_source": source}
                        for r in rows if r["unit"] == "µV"
                    ]
                    if rows:
                        ui.registry.save_analysis(
                            rec["id"],
                            "transitions",
                            {
                                "source": source, **provenance, "stability_k": k, "half_window_s": half,
                                "direction": direction, "channel": ch["label"], "recording_sha256": rec["digest"],
                                "band_hz": [0.5, 4], "window_s": 10, "step_s": 5,
                            },
                            {"windows": len(rows), "events": len({r["start"] for r in rows})},
                        )
                    combined.extend(rows)
                except OPERATION_ERRORS as err:
                    ui.error(err)
        st.session_state["ux_trans_results"] = (sig, combined)

    st.caption(ui.t("delta_note"))
    prev = st.session_state.get("ux_trans_results")
    if prev and prev[0] == sig:
        rows = prev[1]
        if not rows:
            st.info(ui.t("no_transitions"))
            return
        by_p = participant_trajectory(rows)
        fig = go.Figure()
        for p, d in dict.fromkeys((r["participant"], r["direction"]) for r in by_p):
            track = [r for r in by_p if (r["participant"], r["direction"]) == (p, d)]
            fig.add_scatter(x=[r["relative_s"] for r in track], y=[r["power"] for r in track], name=f"{p} · {d}", mode="lines+markers")
        fig.add_vline(x=0, line_dash="dot", line_color=tk.border_strong)
        ux_plot(ui, ux_plot_layout(fig, ui.t("relative_seconds"), "µV²", height=320, tokens=tk), "ux_delta_trajectories", export=True)
        t_part, t_win = st.tabs([ui.t("by_participant"), ui.t("window")])
        with t_part:
            paginated_table(ui, by_p, "ux_trans_part_tbl", default_page_size=25)
            csv_download(ui, by_p, "ux_transition_participants")
        with t_win:
            paginated_table(ui, rows, "ux_trans_win_tbl", default_page_size=25)
            csv_download(ui, rows, "ux_transition_windows")


def breathing_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens

    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;margin-bottom:0.5rem;">'
        f'{status_pill_html(ui.t("ux_experimental_proto"), "warn", tk)}'
        f'<span style="font-size:0.82rem;color:{tk.ink_secondary};">{escape(ui.t("ux_resp_disclaimer"))}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    mode = st.segmented_control(
        ui.t("ux_resp_mode"),
        ("live", "synthetic_fixture"),
        default="synthetic_fixture" if ui.recording is None else "live",
        format_func=lambda k: ui.t("ux_resp_live") if k == "live" else ui.t("ux_resp_fixture"),
        key="ux_resp_mode_sel",
    ) or "synthetic_fixture"

    expected_modalities = ("EEG", "EOG", "Airflow", "Thoracic", "Abdominal", "SpO2", "Heart rate")

    if mode == "live":
        rec = ui.need_recording()
        if rec is None:
            return
        edf = open_edf(ui.raw(rec))
        avail_kinds = {ch["kind"] for ch in rec["channels"]}
        avail_rows = [
            {
                ui.t("channel_kind"): kind,
                ui.t("status"): ui.t("available") if kind in avail_kinds else ui.t("ux_unavailable"),
                ui.t("channel"): ", ".join(ch["label"] for ch in rec["channels"] if ch["kind"] == kind) or "—",
            }
            for kind in expected_modalities
        ]
        with st.expander(ui.t("ux_channel_availability"), expanded=False):
            ui.show(avail_rows)

        resp_kinds = ("EEG", "EOG", "Airflow", "Thoracic", "Abdominal", "Respiratory", "SpO2", "Heart rate")
        channels = [ch for ch in rec["channels"] if ch["kind"] in resp_kinds]
        endpoint = respiratory_endpoint_requirements([ch for ch in rec["channels"] if ch["kind"] != "EEG"])
        if not endpoint["requirements_met"]:
            st.caption(f"{ui.t('respiratory_events_missing')} ({', '.join(ui.t(k) for k in endpoint['missing'])})")
        if not channels:
            st.info(ui.t("no_resp"))
            return

        defaults = [ch["index"] for ch in channels if ch["kind"] in {"Airflow", "Thoracic", "Abdominal", "SpO2", "EEG"}][:5]
        selected = picked_channels(ui, channels, "ux_resp_ch_" + rec["id"], defaults=defaults)
        window = recording_window(rec)
        start, span = window.start, window.span
        st.caption(f"{ui.t('ux_status_window')} · {window.start:.3f}–{window.end:.3f} s")
        st.button(
            ui.t("ux_open_signal_window"), key="ux_resp_open_signal",
            on_click=lambda: st.session_state.__setitem__("studio_page", "lab"),
        )
        if not selected:
            return
        readings = [(ch, read_window(edf, ch, start, span)) for ch in selected]

        fig = make_subplots(
            rows=len(readings), cols=1, shared_xaxes=True,
            vertical_spacing=min(0.06, 0.16 / max(1, len(readings))),
            subplot_titles=[f"{ch['label']} ({w.unit or ui.t('unknown_unit')})" for ch, w in readings],
        )
        spo2_rows = []
        for idx, (ch, w) in enumerate(readings, 1):
            ids, _ = trace_indices(w.values)
            fig.add_trace(
                go.Scattergl(x=w.time[ids], y=w.values[ids], mode="lines", name=ch["label"], line={"width": 1.2}),
                row=idx, col=1,
            )
            fig.update_yaxes(title_text=w.unit or "", row=idx, col=1)
            if ch["kind"] == "SpO2":
                stats = oxygen_summary(w.values, w.unit)
                if stats:
                    spo2_rows.append({"channel": ch["label"], "start": start, "end": start + span, **stats})
        fig.update_xaxes(range=(start, window.end), fixedrange=True)
        fig.update_xaxes(title_text=ui.t("elapsed"), row=len(readings), col=1)
        fig.update_annotations(font_size=11.5, xanchor="left", x=0.005)
        ux_plot(ui, ux_plot_layout(fig, height=max(280, len(readings) * 125), tokens=tk, show_legend=False), "ux_resp_live_wave", export=True, fixed_axes=True)
        if spo2_rows:
            st.subheader(ui.t("ux_resp_desat"))
            ui.show(spo2_rows)
        return

    # Synthetic HT-P3-005 Respiratory Prototype Fixture
    st.caption(f"{status_pill_html(ui.t('ux_synthetic_demo'), 'synthetic', tk)} · HT-P3-005", unsafe_allow_html=True)
    source: RespiratorySource = SyntheticRespiratorySource()
    fixture = source.read(TimeWindow(0.0, 120.0))
    signals = fixture["signals"]
    avail_rows = [
        {ui.t("channel_kind"): s["kind"], ui.t("channel"): s["label"], ui.t("fs"): s["fs"], ui.t("unit"): s["unit"], ui.t("status"): ui.t("available")}
        for s in signals
    ]
    with st.expander(ui.t("ux_channel_availability"), expanded=False):
        ui.show(avail_rows)

    fig = make_subplots(
        rows=len(signals), cols=1, shared_xaxes=True,
        vertical_spacing=0.032,
        subplot_titles=[f"{s['label']} ({s['unit']}, {s['fs']:g} Hz)" for s in signals],
    )
    for row_i, sig in enumerate(signals, 1):
        fig.add_trace(
            go.Scattergl(
                x=sig["time"], y=sig["values"], mode="lines", name=sig["label"],
                line={"color": tk.palette[(row_i - 1) % len(tk.palette)], "width": 1.2},
            ),
            row=row_i, col=1,
        )
        fig.update_yaxes(title_text=sig["unit"], row=row_i, col=1)

    for ev in fixture["expert_events"]:
        fig.add_vrect(x0=ev["start"], x1=ev["end"], fillcolor=tk.raw_trace, opacity=0.14, line_color=tk.raw_trace, line_width=1.4, row=3, col=1)
    for ev in fixture["candidate_events"]:
        fig.add_vrect(x0=ev["start"], x1=ev["end"], fillcolor=tk.palette[2], opacity=0.16, line_color=tk.palette[2], line_width=1.4, line_dash="dash", row=3, col=1)
    for ti in fixture["technical_intervals"]:
        target_row = 1 if "EEG" in ti["channel"] else 3
        fig.add_vrect(x0=ti["start"], x1=ti["end"], fillcolor=tk.palette[5], opacity=0.22, line_width=0, row=target_row, col=1)

    fig.update_xaxes(range=(0.0, 120.0), showspikes=True, spikemode="across")
    fig.update_xaxes(title_text=ui.t("elapsed"), row=len(signals), col=1)
    fig.update_annotations(font_size=11.0, xanchor="left", x=0.005)
    ux_plot(ui, ux_plot_layout(fig, height=760, tokens=tk, show_legend=False), "ux_resp_fixture_wave", export=True)

    c_exp, c_cand = st.columns(2, gap="small")
    with c_exp:
        st.subheader(ui.t("ux_resp_expert_events"))
        ui.show(fixture["expert_events"])
    with c_cand:
        st.subheader(ui.t("ux_resp_candidate_events"))
        ui.show(fixture["candidate_events"])

    all_resp_ev = fixture["expert_events"] + fixture["candidate_events"]
    ev_by_id = {e["id"]: e for e in all_resp_ev}
    chosen_resp = st.selectbox(
        ui.t("selected_event"),
        list(ev_by_id),
        format_func=lambda eid: f"{ev_by_id[eid]['start']:.1f}–{ev_by_id[eid]['end']:.1f} s · {ev_by_id[eid]['event_type']} [{ev_by_id[eid]['origin']}]",
        key="ux_resp_ev_sel",
    )
    if chosen_resp:
        ev = ev_by_id[chosen_resp]
        set_selected_evidence({
            "id": ev["id"],
            "standalone_fixture": True,
            "method": ev["event_type"],
            "channel": ev["channel"],
            "start": ev["start"],
            "end": ev["end"],
            "value": ev["desaturation_pct"],
            "unit": "% desat" if ev["desaturation_pct"] is not None else "",
            "reference": ev["origin"],
            "source": ev["origin"],
            "review_status": ev["review_status"],
            "explanation": f"{ev['event_type']} ({ev['duration_s']:.1f} s), ΔSpO2: {ev['desaturation_pct']}%, origin: {ev['origin']}.",
            "limitations_text": ev["limitations"],
            "is_synthetic": True,
        })


def biomarkers_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens

    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;margin-bottom:0.5rem;">'
        f'{status_pill_html(ui.t("ux_experimental_proto"), "info", tk)}'
        f'<span style="font-size:0.82rem;color:{tk.ink_secondary};">{escape(ui.t("ux_biomarker_disclaimer"))}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    rec = ui.need_recording()
    if rec is None:
        return
    edf = open_edf(ui.raw(rec))
    channels = {ch["index"]: ch for ch in rec["channels"] if ch["kind"] == "EEG"}
    if not channels:
        st.info(ui.t("no_measurable"))
        return

    a, b = st.columns(2)
    first = a.selectbox(ui.t("channel"), list(channels), format_func=lambda i: channel_text(channels.get(i)), key="ux_bio_first")
    second = b.selectbox(ui.t("coherence_second"), [None] + [i for i in channels if i != first], format_func=lambda i: channel_text(channels.get(i)), key="ux_bio_second")
    start, span = configure_window(ui, edf.duration, "ux_bio_" + rec["id"], default=min(30.0, edf.duration))

    bands = ui.registry.setting("bands", DEFAULT_BANDS)
    reading = read_window(edf, channels[first], start, span)
    stats = cognitive_features(reading.values, reading.fs, bands)
    desc, _, _ = describe(reading.values, reading.fs, bands)

    cards = [
        (ui.t("relative_delta"), f"{stats['relative_delta']:.3f}" if stats["relative_delta"] is not None else "—"),
        (ui.t("relative_theta"), f"{stats['relative_theta']:.3f}" if stats["relative_theta"] is not None else "—"),
        (ui.t("relative_alpha"), f"{stats['relative_alpha']:.3f}" if stats["relative_alpha"] is not None else "—"),
        (ui.t("relative_beta"), f"{desc['relative_power'].get('beta'):.3f}" if desc["relative_power"].get("beta") is not None else "—"),
        (ui.t("dominant_hz"), f"{desc['dominant_hz']:.2f} Hz" if desc["dominant_hz"] is not None else "—"),
        (ui.t("alpha_peak_hz"), f"{stats['alpha_peak_hz']:.2f} Hz" if stats["alpha_peak_hz"] is not None else "—"),
        (ui.t("spectral_entropy"), f"{stats['spectral_entropy']:.3f}" if stats["spectral_entropy"] is not None else "—"),
        (ui.t("hjorth_complexity"), f"{stats['hjorth_complexity']:.3f}" if stats["hjorth_complexity"] is not None else "—"),
    ]
    cols = st.columns(4)
    for idx, (lbl, val) in enumerate(cards):
        cols[idx % 4].metric(lbl, val)

    row = {
        "channel": channels[first]["label"],
        "start": start,
        "end": start + span,
        "dominant_hz": desc["dominant_hz"],
        "relative_beta": desc["relative_power"].get("beta"),
        **stats,
    }
    ui.show([row])
    csv_download(ui, [row], "ux_exploratory_eeg")

    if second is not None:
        other = read_window(edf, channels[second], start, span)
        if reading.fs != other.fs or not np.array_equal(reading.time, other.time):
            st.info(ui.t("coherence_unavailable"))
        else:
            st.caption(ui.t("coherence_note"))
            f, coh = coherence(reading.values, other.values, reading.fs)
            fig = go.Figure(go.Scatter(x=f, y=coh, mode="lines", name=ui.t("coherence")))
            fig.update_yaxes(range=(0, 1))
            ux_plot(ui, ux_plot_layout(fig, ui.t("frequency"), ui.t("coherence"), height=280, tokens=tk), "ux_coherence", export=True)

    st.subheader(ui.t("ux_participant_comparison"))
    st.caption(status_pill_html(ui.t("ux_synthetic_demo"), "synthetic", tk), unsafe_allow_html=True)
    bench = synthetic_biomarker_cohort_fixture()
    active_bench = {
        "participant": rec["participant"],
        "night": rec.get("night") or 1,
        "channel": channels[first]["label"],
        "relative_delta": stats["relative_delta"],
        "relative_theta": stats["relative_theta"],
        "relative_alpha": stats["relative_alpha"],
        "relative_beta": desc["relative_power"].get("beta"),
        "alpha_peak_hz": stats["alpha_peak_hz"],
        "dominant_hz": desc["dominant_hz"],
        "spectral_entropy": stats["spectral_entropy"],
        "hjorth_complexity": stats["hjorth_complexity"],
        "provenance": "Active recording (computed)",
    }
    paginated_table(ui, [active_bench, *bench], "ux_bio_comp_tbl", default_page_size=15)


def report_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    rec = ui.need_recording()
    if rec is None:
        return

    st.caption(ui.t("report_intro"))
    c_lang, c_sec = st.columns((1.1, 2.5))
    language = c_lang.selectbox(
        ui.t("report_language"),
        ("en", "bg"),
        index=int(ui.language == "bg"),
        format_func={"en": "English", "bg": "Български"}.get,
        key="ux_rep_lang",
    )
    t = lambda key: translate(language, key)

    with c_sec:
        st.caption(ui.t("ux_report_sections"))
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        show_cov = sc1.checkbox(ui.t("ux_sec_coverage"), value=True, key="ux_rep_s_cov")
        show_hyp = sc2.checkbox(ui.t("ux_sec_hypnogram"), value=True, key="ux_rep_s_hyp")
        show_fnd = sc3.checkbox(ui.t("ux_sec_findings"), value=True, key="ux_rep_s_fnd")
        show_ev = sc4.checkbox(ui.t("ux_sec_evidence"), value=True, key="ux_rep_s_ev")
        show_lim = sc5.checkbox(ui.t("ux_sec_limits"), value=True, key="ux_rep_s_lim")

    science = WorkstationReview.capture(ui.registry, rec["id"])
    selection_key = "ux_report_selection_" + rec["id"]
    scope_key = "ux_report_scope_" + rec["id"]
    saved = st.session_state.get(selection_key)
    scope = st.radio(ui.t("review_report_scope"),
                     ("review_full_evidence", "review_selected_only") if saved else ("review_full_evidence",),
                     horizontal=True, key=scope_key, format_func=ui.t)
    if scope == "review_selected_only" and saved["context"] != science.context:
        st.warning(ui.t("review_context_stale"))
        return
    selection = saved["selection"] if scope == "review_selected_only" else None
    prepared_json = science.report("json", language, selection=selection)
    prepared = json.loads(prepared_json)
    if selection is not None:
        st.caption(ui.t("review_scope_selected_note"))

    m1, m2, m3 = st.columns(3)
    m1.metric(ui.t("ux_coverage"), f"{prepared['coverage']['coverage_percent']:.1f}%")
    m2.metric(ui.t("flag_count"), len(prepared["findings"]))
    m3.metric(t("missing_information"), len(prepared["missing"]))

    prefix = f"hypnotrust-{rec['id'][:8]}-{language}-{'selected' if selection is not None else 'full'}"
    formats = [
        ("html", "text/html"),
        ("json", "application/json"),
        ("csv", "text/csv"),
    ]
    if importlib.util.find_spec("matplotlib"):
        formats.append(("pdf", "application/pdf"))
    else:
        st.info(t("pdf_unavailable"))

    for col, (ext, mime) in zip(st.columns(len(formats)), formats):
        col.download_button(
            ui.t("report_" + ext),
            data=(prepared_json if ext == "json" else
                  lambda fmt=ext: science.report(fmt, language, selection=selection)),
            file_name=f"{prefix}.{ext}",
            mime=mime,
            on_click="ignore",
            width="stretch",
            key=f"ux_rep_dl_{ext}",
        )

    st.subheader(ui.t("ux_report_preview"))
    with st.container(border=True):
        if show_cov:
            st.write(f"**{t('recording')}:** `{rec['participant']}` · `{rec['id'][:8]}` · {prepared['coverage']['analyzed_seconds']:.0f} s ({prepared['coverage']['coverage_percent']:.1f}%)")
            st.caption(f"{t('missing_information')}: {', '.join(t(k) for k in prepared['missing']) or '—'}")
        if show_hyp:
            hypnograms = science.hypnograms()
            series = hypnograms["reference"] or hypnograms["prediction"]
            if series and series["epochs"]:
                ux_plot(ui, _hypnogram_single(ctx, series["epochs"], dashed=(series["source"] == "predicted")),
                        "ux_rep_hyp_preview")
            else:
                st.caption(t("no_annotations"))
        if show_fnd and prepared["findings"]:
            paginated_table(ui, prepared["findings"][:50], "ux_rep_fnd_tbl", default_page_size=15)
        if show_ev and prepared["selected_evidence"]:
            for idx, ev in enumerate(prepared["selected_evidence"]):
                tr = ev.get("trace")
                if tr:
                    fig = go.Figure(go.Scattergl(x=tr["time"], y=tr["values"], mode="lines", line={"color": tk.raw_trace, "width": 1.2}))
                    fig.add_vrect(x0=ev["start"], x1=ev["end"], fillcolor=tk.palette[5], opacity=0.2, line_width=0)
                    ux_plot(ui, ux_plot_layout(fig, ui.t("elapsed"), tr["unit"], height=200, tokens=tk, show_legend=False), f"ux_rep_ev_{idx}")
        if show_lim:
            st.subheader(t("scientific_limits"))
            st.write(t("report_limits"))


def settings_page(ctx: UXContext) -> None:
    _legacy_settings(ctx.ui)


def documentation_page(ctx: UXContext) -> None:
    _legacy_docs(ctx.ui)
