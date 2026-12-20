"""Sleep Architecture, Signal Quality, Statistical Deviations, and Reliability UX workspaces."""

from __future__ import annotations

import datetime
import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from hypnotrust.constants import STAGE_ORDER
from hypnotrust.studio.scientific_integrity import analysis_coverage, coverage_rows, fitting_membership
from hypnotrust.studio.quality import DEFAULT_QUALITY, MAX_WINDOWS, deviations, scan, validate_quality
from hypnotrust.studio.reliability import (
    RELIABILITY_DIRECTORY, VIEWS, run as run_reliability, saved_reliability_directory,
)
from hypnotrust.studio.registry import REVIEW_STATES
from hypnotrust.studio.signal_io import open_edf
from hypnotrust.studio.temporal_v3 import (
    V3_LOCKED_TEST, V3_RELEASE, edf_start_clock, is_v3_prediction, lights_offsets, v3_status,
    v3_training_participants,
)
from hypnotrust.studio.sleep import (
    MODEL_RELEASE,
    STAGING_MODELS,
    inputs_supported,
    model_status,
    recording_annotations,
    stage_record,
    stage_summary,
    uncertainty_events,
)
from hypnotrust.studio.ui_common import (
    OPERATION_ERRORS, channel_text, csv_download, show_event_sample_support, show_mains_coverage,
)
from hypnotrust.uncertainty import ECE_STUDIO_V1
from .shell import UXContext, jump_to_ux_lab, paginated_table, set_selected_evidence
from .integration import RegistryReview, WorkstationReview
from .timeline import focus_interval, recording_window
from .tokens import ux_plot, ux_plot_layout

HYPNOGRAM_STAGES = ("Unknown", "N3", "N2", "N1", "REM", "Wake")
MODELS = {"v2": "Temporal V2", "v3": "V3 · selective", "v3b": "V3b"}


def _has_calibrator() -> bool:
    from core.config import DEFAULT_CALIBRATOR_PATH

    return DEFAULT_CALIBRATOR_PATH.is_file()


def v3_notice_text(ui) -> str:
    m = V3_LOCKED_TEST
    return ui.t("v3_research_notice", participants=m["participants"], epochs=f"{m['epochs']:,}".replace(",", " "),
                acc=f"{100 * m['accuracy']:.2f}%", lo=f"{100 * m['accuracy_ci95'][0]:.1f}",
                hi=f"{100 * m['accuracy_ci95'][1]:.1f}%", kappa=f"{m['kappa']:.3f}",
                v2acc=f"{100 * m['v2_accuracy']:.2f}%", v2kappa=f"{m['v2_kappa']:.3f}")


def unstaged_intervals(epochs: list[dict], duration: float, epoch_s: int = 30) -> list[tuple[float, float]]:
    """Spans of the recording without a predicted epoch (outside the V3 crop or unscored)."""
    gaps, cursor = [], 0.0
    for epoch in sorted(epochs, key=lambda e: e["start"]):
        if epoch["start"] > cursor:
            gaps.append((cursor, float(epoch["start"])))
        cursor = max(cursor, float(epoch["start"] + epoch_s))
    if duration - cursor >= epoch_s:
        gaps.append((cursor, float(duration)))
    return gaps


def v3_segment_text(ui, v3_input: dict | None, duration: float) -> str:
    if not v3_input:
        return ui.t("v3_segment_unknown")
    start, end = v3_input["window_s"]
    clock = lambda s: f"{int(s // 3600)}:{int(s % 3600 // 60):02d}"
    if v3_input["mode"] == "experiment_crop":
        return ui.t("v3_segment_crop", start=clock(start), end=clock(end), total=clock(duration),
                    staged=v3_input["staged_epochs"], unscored=v3_input["excluded_unscored_epochs"],
                    outside=v3_input["not_staged_epochs"] - v3_input["excluded_unscored_epochs"])
    if v3_input["mode"] == "lights_window":
        return ui.t("v3_segment_lights", start=clock(start), end=clock(end), total=clock(duration),
                    staged=v3_input["staged_epochs"])
    return ui.t("v3_segment_whole", staged=v3_input["staged_epochs"])


def _v3_research_notes(ui) -> None:
    st.warning(v3_notice_text(ui))
    st.caption(ui.t("v3_training_notice", n=len(v3_training_participants())))
    st.caption(ui.t("v3_method_notice"))


def _hypnogram_single(ctx: UXContext, data: list[dict], title: str | None = None, *, dashed: bool = False) -> go.Figure:
    tk = ctx.tokens
    ui = ctx.ui
    codes = {stage: idx for idx, stage in enumerate(HYPNOGRAM_STAGES)}
    x = [r["start"] for r in data] + [data[-1]["start"] + 30]
    y = [codes.get(r["stage"], 0) for r in data] + [codes.get(data[-1]["stage"], 0)]
    labels = [r["stage"] for r in data] + [data[-1]["stage"]]
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            line_shape="hv",
            mode="lines",
            name=title or ui.t("hypnogram"),
            line={"color": tk.filtered_trace if dashed else tk.stage_trace, "width": 2.0, "dash": "dot" if dashed else "solid"},
            customdata=labels,
            hovertemplate="%{x:.0f} s · %{customdata}<extra></extra>",
        )
    )
    fig.update_yaxes(tickvals=list(range(len(HYPNOGRAM_STAGES))), ticktext=list(HYPNOGRAM_STAGES), range=[-0.35, len(HYPNOGRAM_STAGES) - 0.55])
    return ux_plot_layout(fig, ui.t("elapsed"), ui.t("stage"), height=265, tokens=tk, show_legend=bool(title))


def _hypnogram_dual(ctx: UXContext, ref_data: list[dict], pred_data: list[dict]) -> go.Figure:
    """Two clearly separated tracks so reference annotations and model predictions are never visually confused."""
    tk = ctx.tokens
    ui = ctx.ui
    codes = {stage: idx for idx, stage in enumerate(HYPNOGRAM_STAGES)}
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=[ui.t("ux_reference_stages"), ui.t("ux_predicted_stages")],
    )
    for row_idx, (series, name, color, dash) in enumerate(
        [
            (ref_data, ui.t("ux_reference_stages"), tk.raw_trace, "solid"),
            (pred_data, ui.t("ux_predicted_stages"), tk.filtered_trace, "dot"),
        ],
        start=1,
    ):
        if not series:
            continue
        x = [r["start"] for r in series] + [series[-1]["start"] + 30]
        y = [codes.get(r["stage"], 0) for r in series] + [codes.get(series[-1]["stage"], 0)]
        labels = [r["stage"] for r in series] + [series[-1]["stage"]]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                line_shape="hv",
                mode="lines",
                name=name,
                line={"color": color, "width": 1.9, "dash": dash},
                customdata=labels,
                hovertemplate="%{x:.0f} s · %{customdata}<extra></extra>",
            ),
            row=row_idx,
            col=1,
        )
        fig.update_yaxes(
            tickvals=list(range(len(HYPNOGRAM_STAGES))),
            ticktext=list(HYPNOGRAM_STAGES),
            range=[-0.35, len(HYPNOGRAM_STAGES) - 0.55],
            row=row_idx,
            col=1,
        )
    fig.update_xaxes(title_text=ui.t("elapsed"), row=2, col=1)
    fig.update_annotations(font_size=11.5, xanchor="left", x=0.005)
    return ux_plot_layout(fig, height=400, tokens=tk)


def _transition_matrix_fig(ctx: UXContext, pairs: list[dict]) -> go.Figure:
    ui = ctx.ui
    tk = ctx.tokens
    cells = {(p["from"], p["to"]): p["count"] for p in pairs}
    data = [[cells[a, b] for b in STAGE_ORDER] for a in STAGE_ORDER]
    fig = go.Figure(
        go.Heatmap(
            z=data,
            x=STAGE_ORDER,
            y=STAGE_ORDER,
            text=data,
            texttemplate="%{text}",
            colorscale="Teal" if tk.mode == "light" else "Blues",
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return ux_plot_layout(fig, ui.t("transition_target"), ui.t("transition_source"), height=300, tokens=tk, show_legend=False)


def sleep_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    rec = ui.need_recording()
    if rec is None:
        return

    review = WorkstationReview(ui.registry, rec)
    with st.expander(f"{ui.t('model')} · {MODEL_RELEASE}", expanded=False):
        status = model_status()
        compatible = inputs_supported(rec["channels"])
        st.caption(f"{MODEL_RELEASE} · {ui.t(status)}")
        for purpose, item in fitting_membership(rec["digest"]).items():
            st.caption(f"{ui.t(purpose + '_membership')}: {ui.t(item['stratum'])}")
        st.caption(ui.t("in_sample_risk"))
        if not compatible:
            st.info(ui.t("incompatible_model_channels"))
        model = st.radio(ui.t("staging_model_choice"), STAGING_MODELS, horizontal=True,
                         format_func=lambda key: ui.t("staging_model_" + key), key="ux_staging_model")
        lights = None
        if model == "t3":
            _v3_research_notes(ui)
            status = status if status != "model_available" else v3_status()
            window_mode = st.radio(ui.t("v3_window_choice"), ("hypnogram", "lights"), horizontal=True,
                                   format_func=lambda key: ui.t("v3_window_" + key), key="ux_v3_window")
            if window_mode == "lights":
                st.warning(ui.t("v3_lights_notice"))
                begun = edf_start_clock(ui.raw(rec))
                if begun is None:
                    st.error(ui.t("v3_lights_invalid"))
                    status = "v3_lights_invalid"
                else:
                    x, y, z = st.columns(3)
                    x.metric(ui.t("v3_recording_start"), begun.strftime("%H:%M:%S"))
                    off = y.time_input(ui.t("v3_lights_off"), datetime.time(23, 0), key="ux_v3_lights_off")
                    on = z.time_input(ui.t("v3_lights_on"), datetime.time(7, 0), key="ux_v3_lights_on")
                    lights = lights_offsets(begun, off, on)
                    if lights[1] > float(rec["duration"]):
                        lights = (lights[0], float(rec["duration"]))
        a, b, c = st.columns((1.5, 1.5, 1.2), vertical_alignment="bottom")
        fraction = a.slider(ui.t("review_fraction"), 0, 100, 20, step=5, key="ux_sleep_rev_frac") / 100
        calibration = model == "v2" and b.checkbox(ui.t("calibration"), key="ux_use_v3b")
        if model == "t3":
            b.caption(ui.t("calibration_not_for_v3"))
        enabled = status == "model_available" and compatible and (not calibration or _has_calibrator())
        if calibration and not _has_calibrator():
            b.info(ui.t("calibrator_missing"))
        if c.button(ui.t("run_staging"), type="primary", disabled=not enabled, width="stretch", key="ux_run_staging"):
            settings = {"calibration": calibration, "review_fraction": fraction, "recording_sha256": rec["digest"], "start": 0., "end": rec["duration"], "epoch_length_s": 30,
                        "model": model}
            try:
                reference = None
                if model == "t3":
                    annotated = review.stages().get("annotated")
                    reference = annotated["epochs"] if annotated else None
                    settings["v3_reference"] = "annotations" if reference else "none"
                    if lights is not None:
                        settings["v3_reference"] = "lights"
                        settings["v3_lights_s"] = list(lights)
                with st.spinner(ui.t("processing")):
                    result = stage_record(ui.raw(rec), rec["channels"], fraction, calibration=calibration, model=model,
                                          reference=reference, lights=lights, keep_probabilities=True)
                ui.registry.save_analysis(rec["id"], "staging", settings, result, uncertainty_events(result))
                st.session_state["ux_sleep_source_" + rec["id"]] = "predicted"
                st.success(ui.t("saved"))
                review = WorkstationReview(ui.registry, rec)
            except OPERATION_ERRORS as error:
                ui.registry.save_analysis(rec["id"], "staging", settings, {}, status="failed")
                ui.error(error)
        st.caption(ui.t("stage_aware_unavailable"))

    stages = review.stages()
    annotated = stages.get("annotated")
    predicted = stages.get("predicted")
    ref_epochs = annotated["epochs"] if annotated else []
    pred_epochs = predicted["epochs"] if predicted else []
    v3_gaps = []
    if predicted and is_v3_prediction(predicted):
        st.warning(f"{V3_RELEASE} · {v3_notice_text(ui)}")
        st.caption(v3_segment_text(ui, predicted["provenance"].get("v3_input"), rec["duration"]))
        v3_gaps = unstaged_intervals(pred_epochs, rec["duration"])

    ctrl1, ctrl2 = st.columns((2.0, 1.5), vertical_alignment="center")
    source = ctrl1.segmented_control(
        ui.t("stage_source"),
        ("annotated", "predicted", "compare"),
        default="annotated" if ref_epochs else "predicted",
        format_func=lambda k: ui.t({"compare": "ux_compare_ref_pred", "predicted": "ht007_predictions"}.get(k, k)),
        key="ux_sleep_source_" + rec["id"],
    ) or "annotated"

    data = {"annotated": ref_epochs, "predicted": pred_epochs,
            "compare": pred_epochs or ref_epochs}[source]
    visible_stages = {name: series for name, series in stages.items() if source in {"compare", name}}
    if visible_stages:
        with ctrl2.expander(ui.t("provenance")):
            st.json({ui.t("ht007_predictions" if name == "predicted" else name): series["provenance"]
                     for name, series in visible_stages.items()})

    if not data:
        st.info(ui.t("no_annotations" if source == "annotated" else "no_predictions"))
        return

    window = recording_window(rec)
    st.subheader(ui.t("hypnogram"))
    dual = source == "compare" and bool(ref_epochs and pred_epochs)
    fig = _hypnogram_dual(ctx, ref_epochs, pred_epochs) if dual else _hypnogram_single(ctx, data, dashed=(source == "predicted"))
    fig.update_xaxes(range=(0.0, rec["duration"]), fixedrange=True)
    fig.add_vrect(
        x0=window.start, x1=window.end, fillcolor=ctx.tokens.accent,
        opacity=0.20, line_color=ctx.tokens.accent, line_width=1,
    )
    if source != "annotated":
        for number, (gap_start, gap_end) in enumerate(v3_gaps):
            fig.add_vrect(x0=gap_start, x1=gap_end, fillcolor="gray", opacity=0.25, line_width=0,
                          annotation_text=ui.t("v3_not_staged") if number == 0 or gap_end - gap_start >= 1800 else None,
                          annotation_position="top left", annotation_font_size=10)
    ux_plot(ui, fig, "ux_hypnogram_dual" if dual else "ux_hypnogram", export=True, fixed_axes=True)

    by_start = {epoch["start"]: epoch for epoch in data}
    default_start = next((v for v in reversed(by_start) if v <= window.start), next(iter(by_start)))
    e_col1, e_focus, e_col2 = st.columns((2.4, 1.15, 1.4), vertical_alignment="bottom")
    selected_start = e_col1.selectbox(
        ui.t("epoch"), tuple(by_start), index=list(by_start).index(default_start),
        format_func=lambda s: f"{s:.0f}–{min(s + 30, rec['duration']):.0f} s · {ui.t(by_start[s]['stage'])}",
        key="ux_sleep_epoch_sel_" + rec["id"],
    )
    selected_end = min(selected_start + 30, rec["duration"])
    e_focus.button(
        ui.t("ux_focus_epoch"), on_click=focus_interval,
        args=("lab_" + rec["id"], float(rec["duration"]), selected_start, selected_end),
        width="stretch", key="ux_sleep_focus_epoch",
    )
    e_col2.button(
        ui.t("ux_jump_epoch"), on_click=jump_to_ux_lab, args=(rec, selected_start, selected_end, None),
        type="primary", icon=":material/ecg_heart:", width="stretch", key="ux_sleep_open_lab",
    )
    if selected_start in by_start:
        ep = by_start[selected_start]
        set_selected_evidence({
            "id": f"epoch-{rec['id'][:8]}-{int(selected_start)}",
            "recording": rec["id"],
            "method": "stage_window",
            "channel": ui.t("stage_window"),
            "channel_index": -1,
            "start": float(selected_start),
            "end": float(selected_end),
            "value": ep.get("confidence", ep["stage"]),
            "unit": "probability" if "confidence" in ep else "",
            "reference": source,
            "source": source,
            "review_status": "expert" if ep.get("review") else "reviewed",
            "explanation": f"{ui.t('stage')}: {ep['stage']} ({selected_start:.0f}–{selected_end:.0f} s).",
            "limitations_text": ui.t("sleep_limits"),
            "is_synthetic": rec["dataset"] == "synthetic",
        })

    # Stage distribution & transition matrix
    durations, matrix = stage_summary(data)
    c_dist, c_mat = st.columns(2, gap="small")
    with c_dist:
        st.subheader(ui.t("ux_stage_distribution"))
        dist_fig = go.Figure(
            go.Bar(
                x=[row["stage"] for row in durations],
                y=[row["percent"] or 0.0 for row in durations],
                marker_color=[tk.stage_colors.get(row["stage"], tk.accent) for row in durations],
                text=[f"{row['percent']:.1f}%" if row["percent"] is not None else "—" for row in durations],
                textposition="outside",
            )
        )
        ux_plot(ui, ux_plot_layout(dist_fig, ui.t("stage"), ui.t("percent"), height=280, tokens=tk, show_legend=False), "ux_stage_dist")
        ui.show(durations)
        st.caption(ui.t("stage_pct_note"))

    with c_mat:
        st.subheader(ui.t("transition_matrix"))
        ux_plot(ui, _transition_matrix_fig(ctx, matrix), "ux_sleep_matrix")
        hours = sum(row["seconds"] for row in durations if row["stage"] != "Unknown") / 3600
        count = sum(row["count"] for row in matrix if row["from"] != row["to"])
        if hours:
            st.caption(f"{ui.t('transition_rate')}: `{count / hours:.1f}`")

    st.caption(ui.t("sleep_limits"))

    if source in {"predicted", "compare"} and pred_epochs:
        st.subheader(ui.t("uncertainty"))
        u_fig = go.Figure()
        for name in ("confidence", "entropy"):
            u_fig.add_scatter(
                x=[row["start"] for row in pred_epochs],
                y=[row[name] for row in pred_epochs],
                mode="lines",
                name=ui.t(name),
            )
        u_fig.update_yaxes(range=(0, 1))
        ux_plot(ui, ux_plot_layout(u_fig, ui.t("elapsed"), None, height=250, tokens=tk), "ux_sleep_uncertainty")
        review_rows = [r for r in pred_epochs if r.get("review")]
        if review_rows:
            st.subheader(ui.t("review_queue"))
            paginated_table(ui, review_rows, "ux_sleep_rev_queue", default_page_size=15)

    csv_download(ui, data, "ux_sleep_epochs")


def _events_view(ctx: UXContext, rec: dict, analysis: dict) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    events = ui.registry.events(analysis["id"])
    if not events:
        st.info(ui.t("no_events"))
        return

    tags = {ch["index"]: channel_text(ch) for ch in rec["channels"]}
    if analysis["kind"] == "staging":
        tags[-1] = ", ".join(analysis["result"].get("input_channels", [])) or ui.t("stage_window")
    by_id = {event["id"]: event for event in events}
    shown = events[:2500]
    key = "ux_timeline_" + analysis["id"]

    st.subheader(ui.t("timeline"))
    fig = go.Figure(
        go.Scattergl(
            x=[(r["start"] + r["end"]) / 2 for r in shown],
            y=[tags.get(r["channel"], "—") for r in shown],
            text=[ui.t(r["method"]) for r in shown],
            mode="markers",
            customdata=[[r["id"], r["start"], r["end"]] for r in shown],
            hovertemplate="%{text}<br>%{y} · %{customdata[1]:.1f}–%{customdata[2]:.1f} s<extra></extra>",
            marker={
                "size": 7,
                "color": [tk.palette[5] if r["review_status"] == "unreviewed" else tk.accent for r in shown],
            },
        )
    )
    ux_plot(ui, ux_plot_layout(fig, ui.t("elapsed"), ui.t("channel"), height=270, tokens=tk, show_legend=False), key)
    if len(events) > len(shown):
        st.caption(ui.t("timeline_limit", visible=len(shown), total=len(events)))

    chosen = st.selectbox(
        ui.t("selected_event"),
        tuple(by_id),
        format_func=lambda eid: (
            f"{by_id[eid]['start']:.1f} s · {tags.get(by_id[eid]['channel'], '—')} · "
            f"{ui.t(by_id[eid]['method'])} · {ui.t(by_id[eid]['review_status'])}"
        ),
        key=key + "_selected",
    )
    event = by_id[chosen]
    sample_start, sample_end = show_event_sample_support(ui, event)
    ev_payload = dict(event)
    ev_payload["start"], ev_payload["end"] = sample_start, sample_end
    ev_payload["channel_index"] = event["channel"]
    ev_payload["channel"] = tags.get(event["channel"], "—")
    ev_payload["source"] = analysis["kind"]
    ev_payload["recording"] = rec["id"]
    ev_payload["is_synthetic"] = rec["dataset"] == "synthetic"
    set_selected_evidence(ev_payload)

    table_rows = [
        {
            ui.t("start"): round(r["start"], 2),
            ui.t("end"): round(r["end"], 2),
            ui.t("channel"): tags.get(r["channel"], "—"),
            ui.t("method"): ui.t(r["method"]),
            ui.t("value"): r["value"],
            ui.t("severity"): ui.t(r["severity"]),
            ui.t("review_status"): ui.t(r["review_status"]),
        }
        for r in events
    ]
    paginated_table(ui, table_rows, key + "_tbl", default_page_size=15)

    c1, c2 = st.columns((1.2, 2.2))
    c1.button(
        ui.t("open_lab"),
        key="ux_open_" + chosen,
        type="primary",
        on_click=jump_to_ux_lab,
        args=(rec, sample_start, sample_end, event["channel"] if event["channel"] >= 0 else None),
        width="stretch",
    )
    with c2:
        csv_download(ui, [row | {"recording": rec["id"], "channel": tags.get(row["channel"], "—")} for row in events], "ux_events_" + analysis["kind"])

    with st.form("ux_ev_review_" + chosen):
        state = st.selectbox(
            ui.t("review_status"),
            REVIEW_STATES,
            format_func=ui.t,
            index=REVIEW_STATES.index(event["review_status"]),
            key=f"ux_rstate_{chosen}",
        )
        notes = st.text_area(ui.t("review_notes"), event["review_notes"] or "", max_chars=2000)
        if st.form_submit_button(ui.t("save_review")):
            RegistryReview(ui.registry).save(chosen, state, notes)
            st.session_state["studio_flash"] = "saved"
            st.rerun()


def quality_page(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.need_recording()
    if rec is None:
        return

    st.caption(ui.t("quality_intro"))
    key = "ux_qc_" + rec["id"]
    by_idx = {ch["index"]: ch for ch in rec["channels"]}
    defaults = [ch["index"] for ch in rec["channels"] if ch["kind"] == "EEG"][:2]
    selected_ids = st.multiselect(
        ui.t("choose_channels"),
        list(by_idx),
        default=[i for i in defaults if i in by_idx],
        format_func=lambda i: channel_text(by_idx[i]),
        max_selections=8,
        key=key + "_channels",
    )
    selected = [by_idx[i] for i in selected_ids]

    initial = ui.registry.setting("quality_defaults", DEFAULT_QUALITY)
    default_stop = min(rec["duration"], (MAX_WINDOWS // max(1, len(selected))) * initial["window"])
    a, b, c = st.columns((1, 1, 1.2), vertical_alignment="bottom")
    start = a.number_input(ui.t("scan_start"), 0.0, rec["duration"], 0.0, step=1.0, key=key + "_start")
    end = b.number_input(ui.t("scan_end"), 0.0, rec["duration"], default_stop, step=1.0, key=key + "_end")

    config: dict = {}
    with st.expander(ui.t("thresholds")):
        cols = st.columns(3)
        for i, setting in enumerate(DEFAULT_QUALITY):
            name = "window" if setting == "window" else setting
            if setting == "line_hz":
                config[setting] = cols[i % 3].selectbox(
                    ui.t(name), (50.0, 60.0), index=int(initial[setting] == 60.0), key=key + setting
                )
            else:
                config[setting] = cols[i % 3].number_input(
                    ui.t(name), min_value=0.01, value=float(initial[setting]), step=0.01, key=key + setting
                )
        if st.button(ui.t("save_settings"), key=key + "_defaults"):
            ui.registry.set_setting("quality_defaults", validate_quality(config))
            st.success(ui.t("saved"))

    if c.button(ui.t("run_quality"), type="primary", disabled=not selected, width="stretch", key=key + "_run"):
        settings = config | {"channel_ids": [ch["index"] for ch in selected], "recording_sha256": rec["digest"], "start": start, "end": end}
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
        res = recent["result"]
        m1, m2 = st.columns(2)
        m1.metric(ui.t("window_count"), res["window_count"])
        m2.metric(ui.t("flag_count"), res["flag_count"])
        support = analysis_coverage({"quality": recent}, rec)
        ui.show(list(coverage_rows({"details": [r for r in support["details"] if r["kind"] == "quality"]}, ui.t)))
        show_mains_coverage(ui, rec["channels"], res)
        _events_view(ctx, rec, recent)


def deviations_page(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.need_recording()
    if rec is None:
        return
    latest = ui.registry.latest(rec["id"])
    t_stat, t_tech, t_pred = st.tabs([ui.t("deviations"), ui.t("quality"), ui.t("uncertain_prediction")])

    with t_stat:
        quality = latest.get("quality")
        if quality is None:
            st.info(ui.t("no_quality"))
        else:
            st.caption(ui.t("deviation_intro"))
            route = st.radio(ui.t("baseline_source"), ("whole_record", "annotated", "predicted"), format_func=ui.t, horizontal=True, key="ux_dev_route")
            c1, c2 = st.columns(2)
            threshold = c1.slider(ui.t("robust_z"), 2.0, 12.0, 3.5, step=0.5, key="ux_dev_z")
            confidence = c2.slider(ui.t("min_confidence"), 0.0, 1.0, 0.6, step=0.05, disabled=route != "predicted", key="ux_dev_conf")
            st.caption(ui.t("baseline_note"))
            if st.button(ui.t("run_deviations"), type="primary", key="ux_dev_run"):
                annotation_source = None
                if route == "whole_record":
                    stages = None
                elif route == "annotated":
                    ann = recording_annotations(ui.registry, rec["id"])
                    stages, annotation_source = ann["epochs"], ann["provenance"]
                else:
                    stg = latest.get("staging")
                    stages = stg["result"]["epochs"] if stg else []
                if stages == []:
                    st.info(ui.t("no_annotations" if route == "annotated" else "no_predictions"))
                else:
                    artifacts = {(r["channel"], r["start"], r["end"]) for r in ui.registry.events(quality["id"])}
                    with st.spinner(ui.t("processing")):
                        summary, flags = deviations(quality["result"]["features"], threshold, stages, confidence, artifacts)
                    ui.registry.save_analysis(
                        rec["id"],
                        "deviations",
                        {
                            "quality_analysis": quality["id"],
                            "threshold": threshold,
                            "stage_source": route,
                            "min_confidence": confidence if route == "predicted" else None,
                            "staging_analysis": latest.get("staging", {}).get("id") if route == "predicted" else None,
                            "annotations": annotation_source,
                            "recording_sha256": rec["digest"],
                        },
                        summary,
                        flags,
                    )
                    st.success(ui.t("saved"))

            last = ui.registry.latest(rec["id"]).get("deviations")
            if last:
                with st.expander(ui.t("baseline_table")):
                    ui.show(last["result"]["baselines"])
                _events_view(ctx, rec, last)

    with t_tech:
        if "quality" in latest:
            _events_view(ctx, rec, latest["quality"])
        else:
            st.info(ui.t("no_quality"))

    with t_pred:
        if "staging" in latest:
            _events_view(ctx, rec, latest["staging"])
        else:
            st.info(ui.t("no_predictions"))


def reliability_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    st.caption(ui.t("reliability_scope"))
    if st.button(ui.t("compute_reliability"), key="ux_comp_rel"):
        with st.spinner(ui.t("processing")):
            run_reliability(ui.registry, ui.registry.root / RELIABILITY_DIRECTORY)
    directory = saved_reliability_directory(ui.registry.root)
    summary = directory / "reliability.json"
    st.caption(ui.t("stage_aware_unavailable"))
    if not summary.is_file():
        st.info(ui.t("complete_staging_missing"))
        return

    results = json.loads(summary.read_text(encoding="utf-8"))
    st.write(
        f"**{ui.t('participants')}:** `{results['participants']}` · "
        f"**{ui.t('recordings')}:** `{results['recordings']}` · "
        f"**{ui.t('matched_epochs')}:** `{results['matched_epochs']}` · "
        f"**{ui.t('missing_psg')}:** `{results['excluded_recordings']}`"
    )
    if not results["matched_epochs"]:
        return

    st.caption(ui.t("in_sample_risk"))
    metrics = results["variants"]
    fields = ("accuracy", "macro_f1", "kappa", "ece", "brier", "log_loss", "scored", "coverage", "review_error_capture", "selective_accuracy")
    if "evaluation_strata" in results:
        ui.show([{"model": MODELS[row["variant"]],
                  ui.t("training_membership"): ui.t(row["training"]),
                  ui.t("calibration_membership"): ui.t(row["calibration"])}
                 | {k: row["metrics"].get(k) for k in fields} for row in results["evaluation_strata"]])
    else:
        st.caption(ui.t("training_membership") + ": " + ui.t("membership_unknown") + " · " +
                   ui.t("calibration_membership") + ": " + ui.t("membership_unknown"))
    st.caption(ui.t("pooled_performance"))
    ui.show([{"model": MODELS[v]} | {k: metrics[v].get(k) for k in fields} for v in VIEWS])
    st.caption(ui.t("reliability_method"))
    st.caption(ui.t("reliability_ece_definition", definition=results.get("ece_definition", ECE_STUDIO_V1)))

    c_rc, c_cm = st.columns(2, gap="small")
    with c_rc:
        graph = go.Figure()
        for version in ("v2", "v3b"):
            points = metrics[version]["risk_coverage"]
            graph.add_scatter(x=[r["coverage"] for r in points], y=[r["risk"] for r in points], name=MODELS[version])
        operating = metrics["v3"]
        if operating["selective_accuracy"] is not None:
            graph.add_scatter(
                x=[operating["coverage"]],
                y=[1 - operating["selective_accuracy"]],
                name=MODELS["v3"],
                mode="markers",
                marker={"size": 10},
            )
        ux_plot(ui, ux_plot_layout(graph, ui.t("coverage"), ui.t("risk"), height=300, tokens=tk), "ux_risk_coverage")

    with c_cm:
        version = st.selectbox(ui.t("model"), VIEWS, format_func=MODELS.get, key="ux_rel_model")
        labels = results["stage_order"]
        z = metrics[version]["confusion"]
        if z:
            matrix = go.Figure(
                go.Heatmap(
                    z=z, x=labels, y=labels, text=z, texttemplate="%{text}",
                    colorscale="Teal" if tk.mode == "light" else "Blues", showscale=False,
                )
            )
            ux_plot(ui, ux_plot_layout(matrix, ui.t("predicted"), ui.t("annotated"), height=270, tokens=tk, show_legend=False), "ux_rel_cm")
    if metrics[version].get("per_stage"):
        ui.show(metrics[version]["per_stage"])

    for column, file in zip(st.columns(3), ("reliability.json", "reliability_by_participant.csv", "risk_coverage.csv")):
        column.download_button(file, (directory / file).read_bytes(), file_name=file, on_click="ignore", key=f"ux_rel_dl_{file}")
