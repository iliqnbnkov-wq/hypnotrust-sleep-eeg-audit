"""ReviewBackend queue, decision history and report selection in the Workstation."""

from collections.abc import Callable

import streamlit as st

from hypnotrust.studio.report import render_report
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.review_contracts import ReportSelection
from hypnotrust.studio.review_engine import LANES, REVIEW_STATES
from hypnotrust.studio.review_store import CORRECTABLE_STAGES
from hypnotrust.studio.review_explanation import describe_evidence, describe_priority
from hypnotrust.studio.ui_common import OPERATION_ERRORS

from .integration import WorkstationReview
from .shell import UXContext, get_selected_evidence, jump_to_ux_lab, set_selected_evidence


PAGE_SIZE = 25
BUDGETS = (("count", 25), ("count", 50), ("percent", 20), ("minutes", 1), ("minutes", 5), ("minutes", 15), ("all", 1))


def capture_report(review: WorkstationReview, selection: ReportSelection | None = None) -> None:
    recording = review.context["recording"]
    try:
        snapshot = review.backend.capture_report(review.context, selection=selection)
    except OPERATION_ERRORS as error:
        st.session_state["ht007_report_capture_error_" + recording] = error
    else:
        prefix = "ht007_report_" if selection is not None else "ht007_report_full_"
        scope = "review_selected_only" if selection is not None else "review_full_evidence"
        st.session_state[prefix + recording] = snapshot
        st.session_state[f"ht007_report_version_{recording}_{scope}"] = "immutable_snapshot"
        st.session_state["studio_page"] = "report"


def _save_decision(review: WorkstationReview, group_id: str, prefix: str, expected: int | None) -> None:
    evidence = get_selected_evidence()
    if not evidence or not evidence.get("group_review") or (
        evidence["id"], evidence["recording"]
    ) != (group_id, review.context["recording"]):
        return
    try:
        review.backend.decide(
            review.context, group_id, st.session_state[prefix + "_status"], expected_revision=expected,
            notes=st.session_state[prefix + "_notes"], correction=st.session_state[prefix + "_correction"],
            require_current_evidence=True, corrected_stage=st.session_state.get(prefix + "_stage") or None,
        )
    except OPERATION_ERRORS as error:
        if isinstance(error, ValueError) and str(error) == "review_context_stale":
            st.session_state["ht007_stale_decision_" + review.context["recording"]] = True
        else:
            st.session_state[prefix + "_feedback"] = error
    else:
        st.session_state[prefix + "_feedback"] = "saved"


def _model_stages(review: WorkstationReview, group: dict) -> list[str]:
    try:
        series = review.backend.hypnograms(review.context, group["start"], group["end"])["prediction"]
    except OPERATION_ERRORS:
        return []
    return sorted({epoch["stage"] for epoch in (series or {}).get("epochs", [])})


def _decision_form(ctx: UXContext, review: WorkstationReview, group: dict, history: list[dict]) -> None:
    ui = ctx.ui
    stored = history[0] if history else {}
    expected = stored.get("id")
    prefix = "ht007_decision_" + group["id"]
    feedback = st.session_state.pop(prefix + "_feedback", None)
    if feedback == "saved":
        st.success(ui.t("saved"))
    elif feedback is not None:
        ui.error(feedback)

    with st.form(prefix):
        st.selectbox(
            ui.t("review_group_decision"), REVIEW_STATES, index=REVIEW_STATES.index(group["review_status"]),
            format_func=lambda value: ui.t("review_state_" + value), key=prefix + "_status",
        )
        st.text_area(ui.t("review_notes"), value=stored.get("notes", ""), max_chars=4000, key=prefix + "_notes")
        st.text_area(ui.t("review_correction"), value=stored.get("correction", ""), max_chars=4000,
                     key=prefix + "_correction")
        if "stage_uncertainty" in group.get("categories", ()):
            # Structured correction for stage-uncertainty groups: the expert's stage for these epochs.
            model_stages = _model_stages(review, group)
            if model_stages:
                st.caption(f"{ui.t('review_model_stages')}: {', '.join(ui.t(s) for s in model_stages)}")
            options = ("", *CORRECTABLE_STAGES)
            current = stored.get("corrected_stage") or ""
            st.selectbox(ui.t("review_corrected_stage"), options, index=options.index(current),
                         format_func=lambda s: ui.t(s) if s else ui.t("review_corrected_stage_none"),
                         help=ui.t("review_corrected_stage_help"), key=prefix + "_stage")
        st.form_submit_button(
            ui.t("review_save_group"), type="primary", on_click=_save_decision,
            args=(review, group["id"], prefix, expected),
        )

    if history:
        with st.expander(ui.t("review_history"), expanded=True):
            ui.show([{
                ui.t("ht007_revision"): row["id"], ui.t("created"): row["created"],
                ui.t("review_status"): ui.t("review_state_" + row["status"]),
                ui.t("review_notes"): row["notes"], ui.t("review_correction"): row["correction"],
                ui.t("review_corrected_stage"): ui.t(row["corrected_stage"]) if row.get("corrected_stage") else "—",
            } for row in history])


def review_workspace(ctx: UXContext, recording: dict) -> None:
    ui = ctx.ui
    review = WorkstationReview(ui.registry, recording)
    prefix = "ht007_" + recording["id"]
    if st.session_state.pop("ht007_stale_decision_" + recording["id"], False):
        st.error(ui.t("review_context_stale"))
    if error := st.session_state.pop("ht007_report_capture_error_" + recording["id"], None):
        ui.error(error)
    st.caption(ui.t("review_scope_note"))
    filters, budgets = st.columns(2)
    lanes = list(dict.fromkeys(LANES.values()))
    if review.synthetic:
        lanes.insert(0, "all")
    else:
        lanes.remove("respiratory")
    suffix = "_bg" if ui.language == "bg" else ""
    lane_key, budget_key = prefix + "_lane" + suffix, prefix + "_budget" + suffix
    group_key, page_key = prefix + "_group" + suffix, prefix + "_page"
    saved_lane, saved_budget = prefix + "_lane_saved", prefix + "_budget_saved"
    st.session_state.setdefault(lane_key, st.session_state.get(saved_lane, lanes[0]))
    st.session_state.setdefault(budget_key, st.session_state.get(saved_budget, BUDGETS[0]))
    lane = filters.selectbox(
        ui.t("review_lane"), lanes, key=lane_key,
        format_func=lambda item: ui.t("review_all_queues" if item == "all" else "review_lane_" + item),
    )
    kind, amount = budgets.selectbox(
        ui.t("review_budget"), BUDGETS, format_func=lambda pair: ui.t("review_" + pair[0], amount=pair[1]),
        key=budget_key,
    )
    st.session_state[saved_lane] = lane
    st.session_state[saved_budget] = (kind, amount)
    budget = ReviewBudget(kind, amount)
    queue_lane = None if lane == "all" else lane
    queue = review.backend.queue(review.context, budget, lane=queue_lane, limit=PAGE_SIZE)
    summary = queue["selection"]["budget"]
    first, middle, last = st.columns(3)
    first.metric(ui.t("review_original_total"), summary["original_entries"])
    middle.metric(ui.t("review_groups_total"), summary["eligible_groups"])
    last.metric(ui.t("review_selected_groups"), summary["selected_groups"])
    st.caption(ui.t("review_realized", seconds=summary["unique_seconds"], epochs=summary["unique_full_epochs"],
                    intersecting=summary["unique_intersecting_epochs"]))
    if summary["unused_seconds"] is not None:
        st.caption(ui.t("review_unused", seconds=summary["unused_seconds"]))
    if not queue["groups"]:
        set_selected_evidence(None)
        st.session_state.pop(group_key, None)
        st.session_state.pop(page_key, None)
        st.info(ui.t("no_events"))
        return

    # List pages without changing the saved, budget-wide selection.
    indices = queue["selection"]["selected_ids"]
    page_count = (len(indices) + PAGE_SIZE - 1) // PAGE_SIZE
    previous = (get_selected_evidence() or {}).get("id")
    if page_count > 1:
        preferred_page = indices.index(previous) // PAGE_SIZE + 1 if previous in indices else 1
        if not 1 <= st.session_state.get(page_key, preferred_page) <= page_count:
            st.session_state.pop(page_key, None)
        page = st.number_input(ui.t("review_page"), 1, page_count, preferred_page, step=1,
                               key=page_key)
        if page > 1:
            queue = review.backend.queue(review.context, budget, lane=queue_lane, offset=(page - 1) * PAGE_SIZE,
                                         limit=PAGE_SIZE)
    by_id = {group["id"]: group for group in queue["groups"]}
    if not by_id:
        set_selected_evidence(None)
        st.info(ui.t("no_events"))
        return
    ids = list(by_id)
    if group_key in st.session_state and st.session_state[group_key] not in by_id:
        st.session_state.pop(group_key)
    selected = st.selectbox(
        ui.t("finding_group"), ids, index=ids.index(previous) if previous in by_id else 0,
        key=group_key,
        format_func=lambda key: (
            f"{by_id[key]['start']:.3f}–{by_id[key]['end']:.3f} s · "
            f"{ui.t('review_lane_' + by_id[key]['lane'])} · {by_id[key]['priority']['value']:.1f}/100"
        ),
    )
    detail = review.backend.group(review.context, selected)
    group = detail["group"]
    evidence = review.evidence(group)
    set_selected_evidence(evidence)
    left, right = st.columns(2)
    left.button(
        ui.t("open_lab"), on_click=jump_to_ux_lab,
        args=(recording, group["start"], group["end"], evidence["channel_index"]), width="stretch",
        key="ht007_open_lab",
    )
    right.button(
        ui.t("review_open_snapshot"), on_click=capture_report,
        args=(review, queue["selection"]), width="stretch", key="ht007_open_report",
    )

    st.write(describe_priority(group, ui.language))
    with st.expander(ui.t("ht007_priority_details")):
        priority = group["priority"]
        ui.show([{
            ui.t("ht007_component"): ui.t("review_term_" + term),
            ui.t("value"): value, ui.t("ht007_weight"): priority["weights"][term],
        } for term, value in priority["components"].items()])
        st.caption(" · ".join(f"{ui.t('review_factor_' + key)} ×{value:g}"
                              for key, value in priority["factors"].items()))
        st.code(priority["policy"]["revision"], language=None)
    _decision_form(ctx, review, group, detail["history"])
    with st.expander(ui.t("review_original_detail")):
        originals = {row["id"]: row for row in group["evidence"]}
        if originals:
            chosen = st.selectbox(
                ui.t("selected_event"), list(originals), key=prefix + "_original_" + group["id"],
                format_func=lambda key: f"{ui.t(originals[key]['method'])} · {originals[key]['start']:.3f} s",
            )
            row = originals[chosen]
            st.write(describe_evidence(row, group, ui.language))
            st.json({key: row.get(key) for key in ("id", "analysis", "source", "threshold", "reference", "analysis_config")})


def render_report_downloads(ctx: UXContext, prepared: dict, language: str,
                            formats: list[tuple[str, str, str]], *, reproducible_pdf: bool) -> None:
    def export(extension: str) -> Callable[[], bytes]:
        return lambda: render_report(prepared, extension, language, reproducible_pdf=reproducible_pdf)

    provenance = prepared["report_provenance"]
    mode = provenance["mode"].replace("_", "-")
    prefix = f"hypnotrust-{prepared['recording']['id'][:8]}-{language}-{mode}-{provenance['report_id'][:8]}"
    for col, (label, ext, mime) in zip(st.columns(len(formats)), formats):
        col.download_button(
            ctx.t(label), data=export(ext), file_name=f"{prefix}.{ext}",
            mime=mime, on_click="ignore", width="stretch", key=f"ux_rep_dl_{ext}",
        )
