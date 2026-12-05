"""Cohort analytics, offline reports, clinical research and settings."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .datasets import CHANNEL_KINDS, DATASETS
from .i18n import translate
from .report import build_report, findings_csv, html_report, json_report
from .research import cognitive_features, coherence, oxygen_summary, participant_summary, participant_trajectory
from .signal_io import open_edf, read_window
from .sleep import delta_trajectories, recording_annotations, stage_summary
from .spectral import DEFAULT_BANDS, describe, valid_bands
from .ui_analysis import hypnogram_figure
from .ui_common import OPERATION_ERRORS, UI, channel_text, configure_window, csv_download, layout, picked_channels, plot
from .ui_lab import _waveform

DOCS = Path(__file__).resolve().parents[3] / "docs" / "phase3"
DOC_NAMES = {
    "guide": {"en": "USER_GUIDE_EN.md", "bg": "USER_GUIDE_BG.md"},
    "methods": {"en": "SCIENTIFIC_METHODS.md", "bg": "SCIENTIFIC_METHODS.md"},
    "limitations": {"en": "KNOWN_LIMITATIONS.md", "bg": "KNOWN_LIMITATIONS.md"},
    "roadmap": {"en": "CLINICAL_RESEARCH_ROADMAP.md", "bg": "CLINICAL_RESEARCH_ROADMAP.md"},
    "dataset_workflow": {"en": "DATASET_WORKFLOW.md", "bg": "DATASET_WORKFLOW.md"},
    "design_research": {"en": "UI_DESIGN_RESEARCH.md", "bg": "UI_DESIGN_RESEARCH.md"},
}


def _scope(ui: UI) -> list[dict]:
    choices = ("imported_scope", "synthetic_data")
    real = any(record["dataset"] != "synthetic" for record in ui.recordings)
    scope = st.radio(ui.t("data_scope"), choices, index=int(not real), horizontal=True, format_func=ui.t)
    records = [r for r in ui.recordings if (r["dataset"] == "synthetic") == (scope == "synthetic_data")]
    cohort_names = sorted({r["cohort"] for r in records if r["cohort"]})
    cohorts = st.multiselect(ui.t("cohort_filter"), cohort_names, key="research_cohorts")
    if cohorts:
        records = [r for r in records if r["cohort"] in cohorts]
    people = st.multiselect(ui.t("participant_filter"), sorted({r["participant"] for r in records}),
                            key="research_people")
    if people:
        records = [r for r in records if r["participant"] in people]
    by_id = {r["id"]: r for r in records}
    ids = st.multiselect(ui.t("select_records"), list(by_id), default=list(by_id)[:2],
                         format_func=lambda key: ui.label(by_id[key]), max_selections=20,
                         key=f"research_records_{scope}")
    return [by_id[i] for i in ids]


def _channels(records: list[dict]) -> dict[str, dict[str, dict]]:
    per_record = {}
    for rec in records:
        counts = {}
        for ch in rec["channels"]:
            key = ch["label"].strip().casefold()
            counts.setdefault(key, []).append(ch)
        per_record[rec["id"]] = {key: items[0] for key, items in counts.items()
                                 if len(items) == 1 and items[0]["kind"] == "EEG"}
    return per_record


def _stage_data(ui: UI, rec: dict, source: str, *, edf=None) -> tuple[list[dict], dict]:
    if source == "predicted":
        stage = ui.registry.latest(rec["id"]).get("staging")
        return (stage["result"]["epochs"], {"staging_analysis": stage["id"]}) if stage else ([], {})
    manual = recording_annotations(ui.registry, rec["id"], edf=edf)
    return manual["epochs"], {"annotations": manual["provenance"]}


def _record_summaries(ui: UI, records: list[dict], source: str):
    summary = []
    stage_rows = []
    for rec in records:
        latest = ui.registry.latest(rec["id"])
        q = latest.get("quality")
        stg = latest.get("staging")
        event_count = q["result"]["flag_count"] if q else None
        coverage = q["result"]["scan_end"] - q["result"]["scan_start"] if q else None
        epochs = stg["result"]["epochs"] if stg else []
        summary.append({"recording": ui.label(rec), "participant": rec["participant"],
                        "flag_count": event_count, "quality_seconds": coverage,
                        "window_count": q["result"]["window_count"] if q else None,
                        "confidence": mean(e["confidence"] for e in epochs) if epochs else None,
                        "entropy": mean(e["entropy"] for e in epochs) if epochs else None,
                        "review_epochs": sum(bool(e["review"]) for e in epochs) if epochs else None})
        try:
            stage_data, _ = _stage_data(ui, rec, source)
        except OPERATION_ERRORS as error:
            st.caption(ui.label(rec))
            ui.error(error)
            continue
        if stage_data:
            durations, _ = stage_summary(stage_data)
            for row in durations:
                stage_rows.append({"recording": ui.label(rec), "participant": rec["participant"],
                                   "stage_source": ui.t(source), **row})
    st.subheader(ui.t("quality_comparison"))
    ui.show(summary)
    csv_download(ui, summary, "research_quality")
    st.subheader(ui.t("stage_comparison"))
    if stage_rows:
        fig = go.Figure()
        for stage in dict.fromkeys(row["stage"] for row in stage_rows):
            rows = [r for r in stage_rows if r["stage"] == stage and r["percent"] is not None]
            fig.add_bar(name=stage, x=[row["recording"] for row in rows], y=[row["percent"] for row in rows])
        fig.update_layout(barmode="stack")
        plot(ui, layout(fig, ui.t("recording"), ui.t("percent")), "stage_comparison")
        ui.show(stage_rows)
        csv_download(ui, stage_rows, "research_stages")
    else:
        st.info(ui.t("no_annotations" if source == "annotated" else "no_predictions"))


def _compare_bands(ui: UI, recs: list[dict], channels: dict, key: str):
    st.subheader(ui.t("band_power"))
    start, window = configure_window(ui, min(r["duration"] for r in recs), "research_window", default=30)
    band_config = ui.registry.setting("bands", DEFAULT_BANDS)
    signature = tuple(r["id"] for r in recs), key, start, window, band_config
    if st.button(ui.t("compare"), type="primary"):
        rows, refs = [], set()
        for rec in recs:
            ch = channels[rec["id"]][key]
            try:
                reading = read_window(open_edf(ui.raw(rec)), ch, start, window)
                if reading.unit != "µV":
                    st.info(f"{ui.label(rec)} · {ui.t('no_common_bandwidth')}")
                    continue
                stats, _, _ = describe(reading.values, reading.fs, band_config)
            except OPERATION_ERRORS as error:
                st.caption(ui.label(rec))
                ui.error(error)
                continue
            refs.add(tuple(stats["reference_hz"] or []))
            rows.append({"recording": ui.label(rec), "participant": rec["participant"], "channel": ch["label"],
                         "start": float(reading.time[0]), "end": float(reading.time[-1] + 1 / reading.fs),
                         **{name: value for name, value in stats["band_power"].items()},
                         **{f"relative_{name}": value for name, value in stats["relative_power"].items()}})
        st.session_state["studio_comparison"] = (signature, rows, refs)
    saved = st.session_state.get("studio_comparison")
    if saved is None or saved[0] != signature:
        return
    _, rows, refs = saved
    if not rows:
        return
    metrics = tuple(band_config)
    if len(refs) == 1:
        metrics += tuple("relative_" + band for band in band_config)
    else:
        st.info(ui.t("no_common_bandwidth"))
        rows = [{k: v for k, v in row.items() if not k.startswith("relative_")} for row in rows]
    summarized, cohort = participant_summary(rows, metrics)
    st.caption(ui.t("comparison_note"))
    fig = go.Figure()
    for band in band_config:
        fig.add_box(x=[ui.t(band) for r in summarized if r[band] is not None],
                    y=[r[band] for r in summarized if r[band] is not None],
                    name=ui.t(band), boxpoints="all", showlegend=False)
    plot(ui, layout(fig, ui.t("band_power"), "µV²"), "compare_bands", export=True)
    t1, t2, t3 = st.tabs([ui.t(s) for s in ("by_recording", "by_participant", "cohort_summary")])
    for tab, values, name in [(t1, rows, "recordings"), (t2, summarized, "participants"), (t3, cohort, "cohort")]:
        with tab:
            ui.show(values)
            csv_download(ui, values, "research_" + name)


def _transition_page(ui: UI, records: list[dict], by_channel: dict, common_key: str):
    source = st.radio(ui.t("stage_source"), ("annotated", "predicted"), horizontal=True,
                      format_func=ui.t, key="transition_stage_source")
    a, b, c = st.columns(3)
    k = a.number_input(ui.t("stability"), 1, 10, 3)
    half = b.select_slider(ui.t("half_window"), (15, 20, 30, 45, 60, 90, 120), value=30)
    direction = c.selectbox(ui.t("direction"), ("both_directions", "N2→N3", "N3→N2"), format_func=ui.t)
    signature = tuple(r["id"] for r in records), common_key, source, k, half, direction
    if st.button(ui.t("run_transitions"), type="primary"):
        combined = []
        with st.spinner(ui.t("processing")):
            for rec in records:
                try:
                    stages, provenance = _stage_data(ui, rec, source)
                    if not stages:
                        st.info(f"{ui.label(rec)} · {ui.t('no_predictions' if source == 'predicted' else 'no_annotations')}")
                        continue
                    ch = by_channel[rec["id"]][common_key]
                    edf = open_edf(ui.raw(rec))
                    rows = delta_trajectories(edf, ch, stages, k, half,
                                             None if direction == "both_directions" else direction)
                    rows = [r | {"participant": rec["participant"], "recording": rec["id"],
                                 "channel": ch["label"], "stage_source": source}
                            for r in rows if r["unit"] == "µV"]
                    if rows:
                        ui.registry.save_analysis(rec["id"], "transitions", {
                            "source": source, **provenance, "stability_k": k,
                            "half_window_s": half, "direction": direction, "channel": ch["label"],
                            "recording_sha256": rec["digest"],
                            "band_hz": [0.5, 4], "window_s": 10, "step_s": 5,
                        }, {"windows": len(rows), "events": len({r["start"] for r in rows})})
                    combined.extend(rows)
                except OPERATION_ERRORS as error:
                    ui.error(error)
        st.session_state["studio_transition_results"] = (signature, combined)
    previous = st.session_state.get("studio_transition_results")
    st.caption(ui.t("delta_note"))
    if previous is None or previous[0] != signature:
        return
    rows = previous[1]
    if not rows:
        st.info(ui.t("no_transitions"))
        return
    by_participant = participant_trajectory(rows)
    fig = go.Figure()
    for p, d in dict.fromkeys((row["participant"], row["direction"]) for row in by_participant):
        track = [row for row in by_participant if (row["participant"], row["direction"]) == (p, d)]
        fig.add_scatter(x=[row["relative_s"] for row in track], y=[row["power"] for row in track],
                        name=f"{p} · {d}", mode="lines+markers")
    fig.add_vline(x=0, line_dash="dot", line_color="#405367")
    plot(ui, layout(fig, ui.t("relative_seconds"), "µV²"), "delta_trajectories", export=True)
    ui.show(by_participant)
    csv_download(ui, rows, "transition_windows")
    csv_download(ui, by_participant, "transition_participants")


def analytics_page(ui: UI):
    if not ui.recordings:
        st.info(ui.t("empty_records"))
        return
    selected = _scope(ui)
    if not selected:
        st.info(ui.t("select_records"))
        return
    cross, transition = st.tabs([ui.t("cross_records"), ui.t("transition_analysis")])
    by_channel = _channels(selected)
    common = set.intersection(*(set(value) for value in by_channel.values()))
    with cross:
        source = st.radio(ui.t("stage_source"), ("annotated", "predicted"), horizontal=True,
                          format_func=ui.t, key="comparison_stage_source")
        _record_summaries(ui, selected, source)
        if common:
            key = st.selectbox(ui.t("shared_eeg"), sorted(common), key="comparison_eeg")
            _compare_bands(ui, selected, by_channel, key)
        else:
            st.info(ui.t("no_shared_eeg"))
    with transition:
        if common:
            key = st.selectbox(ui.t("shared_eeg"), sorted(common), key="transition_eeg")
            _transition_page(ui, selected, by_channel, key)
        else:
            st.info(ui.t("no_shared_eeg"))


def report_page(ui: UI):
    import importlib.util
    from functools import partial

    from .report_figures import pdf_report

    rec = ui.need_recording()
    if rec is None:
        return
    st.caption(ui.t("report_intro"))
    language = st.selectbox(ui.t("report_language"), ("en", "bg"), index=int(ui.language == "bg"),
                            format_func={"en": "English", "bg": "Български"}.get)
    try:
        annotated = recording_annotations(ui.registry, rec["id"])
    except OPERATION_ERRORS:
        annotated = None
    selection = st.session_state.get("review_report_" + rec["id"])
    scope = st.radio(ui.t("review_report_scope"),
                     ("review_full_evidence", "review_selected_only") if selection else ("review_full_evidence",),
                     horizontal=True, format_func=ui.t, key="review_scope_" + rec["id"])
    prepared = build_report(ui.registry, rec, annotated,
                            review_selection=selection if scope == "review_selected_only" else None)
    st.caption(ui.t("report_current_review"))
    st.metric(ui.t("flag_count"), len(prepared["findings"]))
    if scope == "review_selected_only":
        st.caption(ui.t("review_scope_selected_note"))
    t = lambda key: translate(language, key)
    st.subheader(t("missing_information"))
    st.write(", ".join(t(key) for key in prepared["missing"]) or "—")
    st.subheader(t("scientific_limits"))
    st.write(t("report_limits"))
    prefix = f"hypnotrust-{rec['id'][:8]}-{language}-{'selected' if scope == 'review_selected_only' else 'full'}"
    formats = [
        ("report_html", html_report, "html", "text/html"),
        ("report_json", json_report, "json", "application/json"),
        ("report_csv", findings_csv, "csv", "text/csv"),
    ]
    if importlib.util.find_spec("matplotlib"):
        reproducible = st.checkbox(ui.t("report_pdf_reproducible"), help=ui.t("report_pdf_reproducible_help"))
        formats.append(("report_pdf", partial(pdf_report, reproducible=reproducible), "pdf", "application/pdf"))
    else:
        st.info(t("pdf_unavailable"))
    for column, (key, make, extension, mime) in zip(st.columns(len(formats)), formats):
        column.download_button(ui.t(key), data=lambda formatter=make: formatter(prepared, language),
                               file_name=f"{prefix}.{extension}",
                               mime=mime, on_click="ignore")


def _respiratory(ui: UI, rec: dict, edf):
    from .cap import respiratory_endpoint_requirements

    st.caption(ui.t("respiratory_note"))
    kinds = ("Airflow", "Thoracic", "Abdominal", "Respiratory", "SpO2", "Heart rate")
    channels = [ch for ch in rec["channels"] if ch["kind"] in kinds]
    st.caption(f"{ui.t('missing_kinds')} · {', '.join(k for k in kinds if k not in {ch['kind'] for ch in channels}) or '—'}")
    endpoint = respiratory_endpoint_requirements(channels)
    if not endpoint["requirements_met"]:
        st.info(ui.t("respiratory_events_missing"))
        st.caption(" · ".join(ui.t(key) for key in endpoint["missing"]))
    if not channels:
        st.info(ui.t("no_resp"))
        return
    selected = picked_channels(ui, channels, "clinical_resp_channels_" + rec["id"],
                               defaults=[ch["index"] for ch in channels[:4]])
    start, span = configure_window(ui, edf.duration, "clinical_resp_" + rec["id"], default=60)
    if selected:
        readings = [(ch, read_window(edf, ch, start, span), None) for ch in selected]
        plot(ui, _waveform(ui, readings, 0), "respiratory_waveform", export=True)
        measured = []
        for ch, reading, _ in readings:
            if ch["kind"] == "SpO2":
                stats = oxygen_summary(reading.values, reading.unit)
                if stats is not None:
                    measured.append({"channel": ch["label"], "start": start, "end": start + span, **stats})
                else:
                    st.info(ui.t("no_spo2"))
        if measured:
            ui.show(measured)
            csv_download(ui, measured, "respiratory_spo2")
    source = st.radio(ui.t("stage_source"), ("annotated", "predicted"), horizontal=True,
                      format_func=ui.t, key="respiratory_stage_source")
    epochs, _ = _stage_data(ui, rec, source, edf=edf)
    if epochs:
        selected_epochs = [e for e in epochs if e["start"] < start + span and e["start"] + 30 > start]
        if selected_epochs:
            plot(ui, hypnogram_figure(ui, selected_epochs), "respiratory_hypnogram")


def _cognitive(ui: UI, rec: dict, edf):
    st.caption(ui.t("cognitive_note"))
    channels = {ch["index"]: ch for ch in rec["channels"] if ch["kind"] == "EEG"}
    if not channels:
        st.info(ui.t("no_measurable"))
        return
    a, b = st.columns(2)
    first = a.selectbox(ui.t("channel"), list(channels),
                        format_func=lambda index: channel_text(channels.get(index)), key="cognitive_first")
    second = b.selectbox(ui.t("coherence_second"), [None] + [i for i in channels if i != first],
                         format_func=lambda i: channel_text(channels.get(i)), key="cognitive_second")
    start, span = configure_window(ui, edf.duration, "clinical_eeg_" + rec["id"], default=30.0)
    reading = read_window(edf, channels[first], start, span)
    stats = cognitive_features(reading.values, reading.fs, ui.registry.setting("bands", DEFAULT_BANDS))
    rows = [{"channel": channels[first]["label"], "start": start, "end": start + span, **stats}]
    ui.show(rows)
    csv_download(ui, rows, "exploratory_eeg")
    if second is not None:
        other = read_window(edf, channels[second], start, span)
        if reading.fs != other.fs or not np.array_equal(reading.time, other.time):
            st.info(ui.t("coherence_unavailable"))
        else:
            st.caption(ui.t("coherence_note"))
            f, c = coherence(reading.values, other.values, reading.fs)
            fig = go.Figure(go.Scatter(x=f, y=c, mode="lines", name=ui.t("coherence")))
            fig.update_yaxes(range=(0, 1))
            plot(ui, layout(fig, ui.t("frequency"), ui.t("coherence")), "coherence", export=True)


def breathing_page(ui: UI):
    rec = ui.need_recording()
    if rec:
        _respiratory(ui, rec, open_edf(ui.raw(rec)))


def biomarkers_page(ui: UI):
    rec = ui.need_recording()
    if rec:
        _cognitive(ui, rec, open_edf(ui.raw(rec)))


def settings_page(ui: UI):
    st.caption(f"{ui.t('local_data')} · {ui.registry.root}")
    st.caption(ui.t("theme_guide"))
    st.subheader(ui.t("bands_settings"))
    configured = ui.registry.setting("bands", DEFAULT_BANDS)
    with st.form("frequency_bands"):
        options = {}
        for name in DEFAULT_BANDS:
            a, b = st.columns(2)
            lower = a.number_input(f"{ui.t(name)} · {ui.t('lower_hz')}", min_value=0.1,
                                   max_value=150.0, value=float(configured[name][0]), step=0.1)
            upper = b.number_input(f"{ui.t(name)} · {ui.t('upper_hz')}", min_value=0.1,
                                   max_value=150.0, value=float(configured[name][1]), step=0.1)
            options[name] = (lower, upper)
        if st.form_submit_button(ui.t("save_settings")):
            ui.registry.set_setting("bands", valid_bands(options))
            st.success(ui.t("saved"))
    st.caption(ui.t("bands_note"))
    st.subheader(ui.t("dataset"))
    st.caption(ui.t("dataset_note"))
    dataset = st.selectbox(ui.t("dataset"), list(DATASETS),
                           format_func=ui.dataset, key="configured_dataset")
    ui.show([{"dataset": ui.dataset(key), "status": ui.t(value["state"])} for key, value in DATASETS.items()])
    value = json.dumps(ui.registry.setting(f"mapping:{dataset}", {}), indent=2, ensure_ascii=False)
    with st.form("map_" + dataset):
        raw_mapping = st.text_area(ui.t("dataset_mapping"), value, max_chars=5000)
        st.caption(", ".join(CHANNEL_KINDS))
        if st.form_submit_button(ui.t("save_settings")):
            try:
                ui.registry.set_setting(f"mapping:{dataset}", json.loads(raw_mapping))
                st.success(ui.t("saved"))
            except json.JSONDecodeError:
                st.error(ui.t("invalid_mapping"))


def documentation_page(ui: UI):
    doc = st.selectbox(ui.t("choose_doc"), list(DOC_NAMES), format_func=ui.t)
    source = DOCS / DOC_NAMES[doc][ui.language]
    if source.is_file():
        st.markdown(source.read_text(encoding="utf-8"))
    st.caption(ui.t("planned_modules"))
