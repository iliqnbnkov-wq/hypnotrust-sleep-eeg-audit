"""Sleep staging, signal quality, deviations and event review."""

from __future__ import annotations

import json

import plotly.graph_objects as go
import streamlit as st

from hypnotrust.constants import STAGE_ORDER
from .scientific_integrity import analysis_coverage, coverage_rows, fitting_membership
from .quality import DEFAULT_QUALITY, MAX_WINDOWS, deviations, scan, validate_quality
from .design import plot_tokens
from .signal_io import open_edf
from .sleep import (
    MODEL_RELEASE, inputs_supported, model_status, recording_annotations, stage_record, stage_summary, uncertainty_events,
)
from .ui_common import (
    OPERATION_ERRORS, UI, channel_text, csv_download, jump_to_lab, layout, picked_channels, plot, review_form,
    show_event_sample_support, show_mains_coverage,
)


def hypnogram_figure(ui: UI, data: list[dict]) -> go.Figure:
    stages = ("Unknown", "N3", "N2", "N1", "REM", "Wake")
    codes = {stage: index for index, stage in enumerate(stages)}
    x = [r["start"] for r in data] + [data[-1]["start"] + 30]
    y = [codes.get(r["stage"], 0) for r in data] + [codes.get(data[-1]["stage"], 0)]
    labels = [r["stage"] for r in data] + [data[-1]["stage"]]
    fig = go.Figure(go.Scatter(x=x, y=y, line_shape="hv", mode="lines", customdata=labels,
                              hovertemplate="%{x:.0f} s · %{customdata}<extra></extra>"))
    fig.update_yaxes(tickvals=list(range(len(stages))), ticktext=list(stages),
                     range=[-0.3, len(stages) - 0.6])
    return layout(fig, ui.t("elapsed"), ui.t("stage"), height=280)


def _matrix(ui: UI, pairs: list[dict]) -> go.Figure:
    cells = {(p["from"], p["to"]): p["count"] for p in pairs}
    data = [[cells[a, b] for b in STAGE_ORDER] for a in STAGE_ORDER]
    fig = go.Figure(go.Heatmap(z=data, x=STAGE_ORDER, y=STAGE_ORDER, text=data,
                               texttemplate="%{text}", colorscale="Teal", showscale=False))
    fig.update_yaxes(autorange="reversed")
    return layout(fig, ui.t("transition_target"), ui.t("transition_source"), height=320)


def _model_form(ui: UI, rec: dict):
    status = model_status()
    compatible = inputs_supported(rec["channels"])
    with st.container(border=True):
        st.subheader(ui.t("model"))
        st.caption(f"{MODEL_RELEASE} · {ui.t(status)}")
        for purpose, item in fitting_membership(rec["digest"]).items():
            st.caption(f"{ui.t(purpose + '_membership')}: {ui.t(item['stratum'])}")
        st.caption(ui.t("in_sample_risk"))
        if not compatible:
            st.info(ui.t("incompatible_model_channels"))
        a, b = st.columns(2)
        fraction = a.slider(ui.t("review_fraction"), 0, 100, 20, step=5) / 100
        calibration = b.checkbox(ui.t("calibration"), key="use_v3b")
        enabled = status == "model_available" and compatible and (not calibration or _has_calibrator())
        if calibration and not _has_calibrator():
            b.info(ui.t("calibrator_missing"))
        if st.button(ui.t("run_staging"), type="primary", disabled=not enabled):
            settings = {"calibration": calibration, "review_fraction": fraction,
                        "recording_sha256": rec["digest"], "start": 0., "end": rec["duration"], "epoch_length_s": 30}
            try:
                with st.spinner(ui.t("processing")):
                    result = stage_record(ui.raw(rec), rec["channels"], fraction, calibration=calibration)
                ui.registry.save_analysis(rec["id"], "staging", settings, result, uncertainty_events(result))
                st.session_state["sleep_source_" + rec["id"]] = "predicted"
                st.success(ui.t("saved"))
            except OPERATION_ERRORS as error:
                ui.registry.save_analysis(rec["id"], "staging", settings, {}, status="failed")
                ui.error(error)
        st.caption(ui.t("stage_aware_unavailable"))


def _has_calibrator() -> bool:
    from core.config import DEFAULT_CALIBRATOR_PATH
    return DEFAULT_CALIBRATOR_PATH.is_file()


def sleep_page(ui: UI):
    rec = ui.need_recording()
    if rec is None:
        return
    _model_form(ui, rec)
    source = st.radio(ui.t("stage_source"), ("annotated", "predicted"), horizontal=True,
                      format_func=ui.t, key="sleep_source_" + rec["id"])
    if source == "annotated":
        annotated = recording_annotations(ui.registry, rec["id"])
        data = annotated["epochs"]
        if data:
            st.caption(ui.t(annotated["provenance"]["origin"]))
    else:
        analysis = ui.registry.latest(rec["id"]).get("staging")
        data = analysis["result"]["epochs"] if analysis else []
        if analysis:
            result = analysis["result"]
            st.caption(f"{result['model']} · {ui.t('calibration')}: "
                       + (ui.t("model_available") if result["calibrated"] else ui.t("off")))
    if not data:
        st.info(ui.t("no_annotations" if source == "annotated" else "no_predictions"))
        return
    st.subheader(ui.t("hypnogram"))
    plot(ui, hypnogram_figure(ui, data), "hypnogram", export=True)
    by_start = {epoch["start"]: epoch for epoch in data}
    selected = st.selectbox(ui.t("epoch"), tuple(by_start),
                            format_func=lambda key: f"{key} s · {by_start[key]['stage']}")
    st.button(ui.t("open_lab"), on_click=jump_to_lab, args=(rec, selected, selected + 30, None),
              key="sleep_open_lab")
    durations, matrix = stage_summary(data)
    a, b = st.columns(2)
    with a:
        st.subheader(ui.t("sleep"))
        ui.show(durations)
        st.caption(ui.t("stage_pct_note"))
    with b:
        st.subheader(ui.t("transition_matrix"))
        plot(ui, _matrix(ui, matrix), "sleep_matrix")
        hours = sum(row["seconds"] for row in durations if row["stage"] != "Unknown") / 3600
        count = sum(row["count"] for row in matrix if row["from"] != row["to"])
        if hours:
            st.caption(f"{ui.t('transition_rate')} · {count / hours:.1f}")
    st.caption(ui.t("sleep_limits"))
    if source == "predicted":
        st.subheader(ui.t("uncertainty"))
        fig = go.Figure()
        for name in ("confidence", "entropy"):
            fig.add_scatter(x=[row["start"] for row in data], y=[row[name] for row in data],
                            mode="lines", name=ui.t(name))
        fig.update_yaxes(range=(0, 1))
        plot(ui, layout(fig, ui.t("elapsed")), "sleep_uncertainty")
        st.subheader(ui.t("review_queue"))
        ui.show([r for r in data if r.get("review")])
        st.caption(ui.t("review_predictions_in_explorer"))
    csv_download(ui, data, "sleep_epochs")


def _event_selection(key: str):
    chart = st.session_state.get(key)
    points = chart["selection"]["points"] if chart else []
    if points and points[0].get("customdata"):
        st.session_state[key + "_selected"] = points[0]["customdata"][0]


def events_view(ui: UI, rec: dict, analysis: dict):
    events = ui.registry.events(analysis["id"])
    if not events:
        st.info(ui.t("no_events"))
        return
    tags = {ch["index"]: channel_text(ch) for ch in rec["channels"]}
    if analysis["kind"] == "staging":
        tags[-1] = ", ".join(analysis["result"].get("input_channels", [])) or ui.t("stage_window")
    by_id = {event["id"]: event for event in events}
    shown = events[:2500]
    key = "timeline_" + analysis["id"]
    palette = plot_tokens()["palette"]
    st.subheader(ui.t("timeline"))
    fig = go.Figure(go.Scatter(
        x=[(r["start"] + r["end"]) / 2 for r in shown],
        y=[tags.get(r["channel"], "—") for r in shown],
        text=[ui.t(r["method"]) for r in shown], mode="markers",
        customdata=[[r["id"], r["start"], r["end"]] for r in shown],
        hovertemplate="%{text}<br>%{y} · %{customdata[1]:.1f}–%{customdata[2]:.1f} s<extra></extra>",
        marker={"color": [palette[0] if r["review_status"] == "unreviewed" else palette[3] for r in shown]},
    ))
    st.plotly_chart(layout(fig, ui.t("elapsed"), ui.t("channel"), height=285), width="stretch", theme=None,
                    on_select=lambda: _event_selection(key), selection_mode="points", key=key)
    if len(events) > len(shown):
        st.caption(ui.t("timeline_limit", visible=len(shown), total=len(events)))
    chosen = st.selectbox(
        ui.t("selected_event"), tuple(by_id),
        format_func=lambda id: f"{by_id[id]['start']:.1f} s · {tags.get(by_id[id]['channel'], '—')} · "
                               f"{ui.t(by_id[id]['method'])} · {ui.t(by_id[id]['review_status'])}",
        key=key + "_selected",
    )
    event = by_id[chosen]
    ui.show([{"channel": tags.get(event["channel"], "—"), "start": event["start"], "end": event["end"],
              "method": ui.t(event["method"]), "value": event["value"], "severity": ui.t(event["severity"]),
              "threshold": json.dumps(event["threshold"], ensure_ascii=False),
              "review_status": ui.t(event["review_status"])}])
    st.caption(ui.t("detected"))
    sample_start, sample_end = show_event_sample_support(ui, event)
    st.button(ui.t("open_lab"), key="open_" + chosen, on_click=jump_to_lab,
              args=(rec, sample_start, sample_end, event["channel"] if event["channel"] >= 0 else None))
    review_form(ui, event)
    previous = ui.registry.review_history(chosen)
    if previous:
        with st.expander(ui.t("review_history")):
            ui.show([{"status": ui.t(r["status"]), "notes": r["notes"], "created": r["created"]} for r in previous])
    csv_download(ui, [row | {"recording": rec["id"], "channel": tags.get(row["channel"], "—")} for row in events],
                 "events_" + analysis["kind"])


def quality_page(ui: UI):
    rec = ui.need_recording()
    if rec is None:
        return
    st.caption(ui.t("quality_intro"))
    key = "qc_" + rec["id"]
    defaults = [ch["index"] for ch in rec["channels"] if ch["kind"] == "EEG"][:2]
    selected = picked_channels(ui, rec["channels"], key + "_channels", defaults=defaults)
    initial = ui.registry.setting("quality_defaults", DEFAULT_QUALITY)
    default_stop = min(rec["duration"], (MAX_WINDOWS // max(1, len(selected))) * initial["window"])
    a, b = st.columns(2)
    start = a.number_input(ui.t("scan_start"), 0.0, rec["duration"], 0.0, step=1.0, key=key + "_start")
    end = b.number_input(ui.t("scan_end"), 0.0, rec["duration"], default_stop, step=1.0, key=key + "_end")
    config = {}
    with st.expander(ui.t("thresholds")):
        columns = st.columns(3)
        for i, setting in enumerate(DEFAULT_QUALITY):
            name = "window" if setting == "window" else setting
            if setting == "line_hz":
                config[setting] = columns[i % 3].selectbox(ui.t(name), (50.0, 60.0),
                                                           index=int(initial[setting] == 60.0), key=key + setting)
            else:
                config[setting] = columns[i % 3].number_input(
                    ui.t(name), min_value=0.01, value=float(initial[setting]), step=0.01,
                    key=key + setting,
                )
        if st.button(ui.t("save_settings"), key=key + "_defaults"):
            ui.registry.set_setting("quality_defaults", validate_quality(config))
            st.success(ui.t("saved"))
    st.caption(ui.t("scan_notes"))
    if st.button(ui.t("run_quality"), type="primary", disabled=not selected):
        settings = config | {"channel_ids": [c["index"] for c in selected], "recording_sha256": rec["digest"],
                             "start": start, "end": end}
        try:
            with st.spinner(ui.t("processing")):
                result, flags = scan(open_edf(ui.raw(rec)), selected, start, end, config)
            ui.registry.save_analysis(rec["id"], "quality", settings, result, flags)
            st.success(ui.t("saved"))
        except OPERATION_ERRORS as error:
            ui.registry.save_analysis(rec["id"], "quality", settings, {}, status="failed")
            ui.error(error)
    recent = ui.registry.latest(rec["id"]).get("quality")
    if recent:
        result = recent["result"]
        a, b = st.columns(2)
        a.metric(ui.t("window_count"), result["window_count"])
        b.metric(ui.t("flag_count"), result["flag_count"])
        support = analysis_coverage({"quality": recent}, rec)
        ui.show(list(coverage_rows({"details": [r for r in support["details"] if r["kind"] == "quality"]}, ui.t)))
        show_mains_coverage(ui, rec["channels"], result)
        events_view(ui, rec, recent)


def deviations_page(ui: UI):
    rec = ui.need_recording()
    if rec is None:
        return
    latest = ui.registry.latest(rec["id"])
    statistical, technical, predicted = st.tabs([ui.t("deviations"), ui.t("quality"), ui.t("uncertain_prediction")])
    with statistical:
        _statistical_deviations(ui, rec, latest)
    with technical:
        if "quality" in latest:
            events_view(ui, rec, latest["quality"])
        else:
            st.info(ui.t("no_quality"))
    with predicted:
        if "staging" in latest:
            events_view(ui, rec, latest["staging"])
        else:
            st.info(ui.t("no_predictions"))


def _statistical_deviations(ui: UI, rec: dict, latest: dict):
    quality = latest.get("quality")
    if quality is None:
        st.info(ui.t("no_quality"))
        return
    st.caption(ui.t("deviation_intro"))
    route = st.radio(ui.t("baseline_source"), ("whole_record", "annotated", "predicted"),
                     format_func=ui.t, horizontal=True)
    threshold = st.slider(ui.t("robust_z"), 2.0, 12.0, 3.5, step=0.5)
    confidence = st.slider(ui.t("min_confidence"), 0.0, 1.0, 0.6, step=0.05, disabled=route != "predicted")
    st.caption(ui.t("baseline_note"))
    if st.button(ui.t("run_deviations"), type="primary"):
        annotation_source = None
        if route == "whole_record":
            stages = None
        elif route == "annotated":
            annotated = recording_annotations(ui.registry, rec["id"])
            stages, annotation_source = annotated["epochs"], annotated["provenance"]
        else:
            staging = latest.get("staging")
            stages = staging["result"]["epochs"] if staging else []
        if stages == []:
            st.info(ui.t("no_annotations" if route == "annotated" else "no_predictions"))
        else:
            artifacts = {(r["channel"], r["start"], r["end"])
                         for r in ui.registry.events(quality["id"])}
            with st.spinner(ui.t("processing")):
                summary, flags = deviations(quality["result"]["features"], threshold, stages, confidence, artifacts)
            ui.registry.save_analysis(rec["id"], "deviations", {
                "quality_analysis": quality["id"], "threshold": threshold, "stage_source": route,
                "min_confidence": confidence if route == "predicted" else None,
                "staging_analysis": latest.get("staging", {}).get("id") if route == "predicted" else None,
                "annotations": annotation_source,
                "recording_sha256": rec["digest"],
            }, summary, flags)
            st.success(ui.t("saved"))
    last = ui.registry.latest(rec["id"]).get("deviations")
    if last:
        settings = last["settings"]
        baseline = "interval_baseline" if settings.get("coverage", {}).get("baseline_scope") == "interval" else "whole_record"
        st.caption(ui.t(settings.get("stage_source", baseline)))
        with st.expander(ui.t("baseline_table")):
            ui.show(last["result"]["baselines"])
        events_view(ui, rec, last)
