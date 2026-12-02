"""Intelligent Findings workspace (HT-P3-004 Codex contract presentation + live registry findings)."""

from __future__ import annotations

from html import escape
from math import ceil

import plotly.graph_objects as go
import streamlit as st

from hypnotrust.studio.findings import CATEGORIES, ensure_observations, explanation
from hypnotrust.studio.registry import REVIEW_STATES
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.review_engine import LANES, REVIEW_STATES as GROUP_STATES
from hypnotrust.studio.review_explanation import describe_priority
from hypnotrust.studio.ui_common import OPERATION_ERRORS
from .contracts import REVIEW_BUDGETS, FindingsQuery, filter_findings
from .fixtures import synthetic_findings_fixture
from .integration import RegistryReview, ReviewSource, WorkstationReview, group_finding
from .shell import UXContext, jump_to_ux_lab, paginated_table, set_selected_evidence
from .timeline import TimeWindow
from .tokens import status_pill_html, ux_plot, ux_plot_layout

GROUP_BUDGETS = (("count", 10), ("count", 25), ("count", 50), ("count", 100),
                 ("percent", 5), ("percent", 10), ("percent", 20), ("minutes", 5),
                 ("minutes", 15), ("minutes", 30), ("minutes", 60), ("all", 1))
GROUP_PAGE_SIZE = 25


def _review_label(ui, row) -> str:
    status = row["review_status"]
    return ui.t("review_state_" + status if row.get("review_group") else status)


def _group_queue(ui, review: WorkstationReview):
    lane_column, budget_column = st.columns(2)
    lane = lane_column.selectbox(ui.t("review_lane"), (None, *dict.fromkeys(LANES.values())),
                                 format_func=lambda key: ui.t("review_lane_" + key if key else "review_all_queues"),
                                 key="ux_group_lane")
    kind, amount = budget_column.selectbox(
        ui.t("review_budget"), GROUP_BUDGETS, index=1,
        format_func=lambda pair: ui.t("review_" + pair[0], amount=pair[1]), key="ux_group_budget",
    )
    budget = ReviewBudget(kind, amount)
    page_key = "ux_group_page_" + review.context["recording"]
    page = st.session_state.get(page_key, 1)
    queue = review.queue(budget, lane=lane, offset=(page - 1) * GROUP_PAGE_SIZE, limit=GROUP_PAGE_SIZE)
    summary = queue["selection"]["budget"]
    pages = max(1, ceil(summary["selected_groups"] / GROUP_PAGE_SIZE))
    if page > pages:
        st.session_state[page_key] = 1
        queue = review.queue(budget, lane=lane, limit=GROUP_PAGE_SIZE)
    if pages > 1:
        st.number_input(ui.t("review_page"), 1, pages, step=1, key=page_key)
    return [group_finding(item) for item in queue["groups"]], queue["selection"]


def _open_group_report(context, selection) -> None:
    identifier = context["recording"]
    st.session_state["ux_report_selection_" + identifier] = {"context": context, "selection": selection}
    st.session_state["ux_report_scope_" + identifier] = "review_selected_only"
    st.session_state["studio_page"] = "report"


def _save_group(review, identifier, expected_revision, key) -> None:
    try:
        review.decide(identifier, st.session_state[key + "_state"], expected_revision=expected_revision,
                      notes=st.session_state[key + "_notes"], correction=st.session_state[key + "_correction"])
    except OPERATION_ERRORS as error:
        st.session_state[key + "_error"] = str(error)
    else:
        st.session_state["studio_flash"] = "saved"


def _group_decision(ui, review, detail) -> None:
    group, history = detail["group"], detail["history"]
    current = history[0] if history else {}
    key = "ux_group_" + group["id"]
    if error := st.session_state.pop(key + "_error", None):
        st.error(ui.t(error if error == "review_conflict" else "operation_failed"))
    with st.form(key + "_review"):
        st.selectbox(ui.t("review_group_decision"), GROUP_STATES, index=GROUP_STATES.index(group["review_status"]),
                     format_func=lambda state: ui.t("review_state_" + state), key=key + "_state")
        st.text_area(ui.t("review_notes"), current.get("notes", ""), max_chars=4000, key=key + "_notes")
        st.text_area(ui.t("review_correction"), current.get("correction", ""), max_chars=4000, key=key + "_correction")
        st.form_submit_button(ui.t("save_review"), width="stretch", on_click=_save_group,
                              args=(review, group["id"], current.get("id"), key))


def _step_finding(key: str, ids: list[str], delta: int) -> None:
    if not ids:
        return
    cur = st.session_state.get(key)
    idx = ids.index(cur) if cur in ids else 0
    new_idx = max(0, min(len(ids) - 1, idx + delta))
    st.session_state[key] = ids[new_idx]


def findings_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens
    review: ReviewSource = RegistryReview(ui.registry)
    rec = ui.need_recording()
    if rec is None:
        return
    science = WorkstationReview.capture(ui.registry, rec["id"])

    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;margin-bottom:0.45rem;">'
        f'{status_pill_html(ui.t("ux_workflow_ribbon"), "info", tk)}'
        f'<span style="font-size:0.8rem;color:{tk.ink_muted};">{escape(ui.t("ux_priority_note"))}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c_src, c_obs = st.columns((2.5, 1.3), vertical_alignment="center")
    src_mode = c_src.segmented_control(
        ui.t("ux_findings_source"),
        ("grouped", "live", "synthetic_fixture"),
        default="grouped",
        format_func=lambda k: ui.t({"grouped": "ux_consolidated_groups", "live": "ux_live_registry",
                                    "synthetic_fixture": "ux_synthetic_fixture"}[k]),
        key="ux_findings_source_mode",
    ) or "grouped"

    if c_obs.button(ui.t("run_observations"), icon=":material/playlist_add_check:", width="stretch", key="ux_run_obs"):
        ensure_observations(ui.registry, rec)
        st.success(ui.t("saved"))

    grouped = src_mode == "grouped"
    if grouped:
        visible, selection = _group_queue(ui, science)
        summary = selection["budget"]
        result_count, total_count = summary["selected_groups"], summary["eligible_groups"]
        st.caption(ui.t("review_realized", seconds=summary["unique_seconds"], epochs=summary["unique_full_epochs"],
                        intersecting=summary["unique_intersecting_epochs"]))
        if result_count:
            st.button(ui.t("review_open_report"), key="ux_open_group_report", on_click=_open_group_report,
                      args=(science.context, selection))
    else:
        if src_mode == "live":
            all_rows = review.findings(rec)
            if not all_rows:
                st.info(ui.t("no_events"))
                st.caption(ui.t("findings_scope"))
                return
        else:
            all_rows = synthetic_findings_fixture(rec["id"], rec["participant"])
            st.caption(f"{status_pill_html(ui.t('ux_synthetic_demo'), 'synthetic', tk)} · {ui.t('ux_synthetic_fixture')}",
                       unsafe_allow_html=True)
        f1, f2, f3, f4, f5 = st.columns((1.6, 1.3, 1.1, 1.1, 1.1))
        search_text = f1.text_input(ui.t("ux_search_findings"), key="ux_find_search")
        sel_cats = tuple(f2.multiselect(ui.t("category"), CATEGORIES, format_func=ui.t, key="ux_find_cats"))
        sel_prios = tuple(f3.multiselect(ui.t("priority"), ("priority_high", "review", "informational"), format_func=ui.t, key="ux_find_prios"))
        sel_revs = tuple(f4.multiselect(ui.t("review_status"), REVIEW_STATES, format_func=ui.t, key="ux_find_revs"))
        budget = f5.selectbox(ui.t("ux_review_budget"), REVIEW_BUDGETS, index=1,
                              format_func=lambda key: ui.t("ux_" + key), key="ux_find_budget")
        visible = filter_findings(all_rows, FindingsQuery(sel_cats, sel_prios, sel_revs, search_text, budget))
        result_count, total_count = len(visible), len(all_rows)

    m1, m2, m3 = st.columns(3)
    m1.metric(ui.t("review_selected_groups" if grouped else "findings"), f"{result_count} / {total_count}")
    m2.metric(ui.t("priority_high"), sum(r["priority"] == "priority_high" for r in visible))
    m3.metric(ui.t("unreviewed"), sum(r["review_status"] == "unreviewed" for r in visible))

    if not visible:
        st.info(ui.t("no_events"))
        return

    # Timeline across visible budgeted findings
    timeline = go.Figure()
    for name in CATEGORIES:
        pts = [r for r in visible if r["category"] == name]
        if pts:
            timeline.add_scattergl(
                x=[(r["start"] + r["end"]) * 0.5 for r in pts],
                y=[ui.t(name)] * len(pts),
                mode="markers",
                name=ui.t(name),
                marker={"size": 8, "color": tk.event_colors.get(name, tk.accent)},
                customdata=[[r["start"], r["end"], ui.t(r["channel"]), _review_label(ui, r)] for r in pts],
                hovertemplate="%{customdata[0]:.1f}–%{customdata[1]:.1f} s · %{customdata[2]}<br>%{customdata[3]}<extra></extra>",
            )
    ux_plot(ui, ux_plot_layout(timeline, ui.t("elapsed"), None, height=250, tokens=tk, show_legend=False), "ux_findings_timeline")

    # Searchable paginated table
    tbl_rows = [
        {
            ui.t("start"): round(r["start"], 2),
            ui.t("duration"): round(r["end"] - r["start"], 2),
            ui.t("category"): ", ".join(ui.t(category) for category in r.get("categories", (r["category"],))),
            ui.t("method"): ui.t(r["method"]),
            ui.t("channel"): ui.t(r["channel"]),
            ui.t("value"): round(r["value"], 4) if isinstance(r["value"], (int, float)) else r["value"],
            ui.t("priority"): ui.t(r["priority"]),
            ui.t("review_status"): _review_label(ui, r),
        }
        for r in visible
    ]
    paginated_table(ui, tbl_rows, "ux_findings_tbl", default_page_size=25)

    # Finding selector + Previous/Next navigation + Supporting Signal Preview + Review
    by_id = {r["id"]: r for r in visible}
    ordered_ids = list(by_id)
    sel_key = f"ux_active_finding_{rec['id']}_{src_mode}"
    if st.session_state.get(sel_key) not in by_id:
        st.session_state[sel_key] = ordered_ids[0]

    nav_sel, nav_prev, nav_next = st.columns((3.6, 0.9, 0.9), vertical_alignment="bottom")
    chosen_id = nav_sel.selectbox(
        ui.t("selected_event"),
        ordered_ids,
        format_func=lambda fid: (
            f"{by_id[fid]['start']:.1f}–{by_id[fid]['end']:.1f} s · "
            f"{ui.t(by_id[fid]['channel'])} · {ui.t(by_id[fid]['method'])} "
            f"[{ui.t(by_id[fid]['priority'])} · {_review_label(ui, by_id[fid])}]"
        ),
        key=sel_key,
    )
    cur_idx = ordered_ids.index(chosen_id)
    nav_prev.button(
        ui.t("ux_prev_finding"),
        on_click=_step_finding,
        args=(sel_key, ordered_ids, -1),
        disabled=cur_idx == 0,
        icon=":material/arrow_back:",
        width="stretch",
        key="ux_find_prev_btn",
    )
    nav_next.button(
        ui.t("ux_next_finding"),
        on_click=_step_finding,
        args=(sel_key, ordered_ids, 1),
        disabled=cur_idx >= len(ordered_ids) - 1,
        icon=":material/arrow_forward:",
        width="stretch",
        key="ux_find_next_btn",
    )

    finding = dict(by_id[chosen_id])
    if grouped:
        detail = science.group(chosen_id)
        group = detail["group"]
        finding = group_finding(group) | {"explanation": describe_priority(group, ui.language),
                                        "is_synthetic": rec["dataset"] == "synthetic"}
    else:
        finding["explanation"] = explanation(finding, ui.language)
    set_selected_evidence(finding)

    det_col, sig_col = st.columns((1.15, 1.35), gap="small")
    with det_col:
        with st.container(border=True):
            st.subheader(ui.t("explanation"))
            st.write(finding["explanation"])
            st.caption(f"{ui.t('priority')} `{ui.t(finding['priority'])}` · {ui.t('review_status')} `{_review_label(ui, finding)}`")
            ch_idx = finding["channel_index"]
            st.button(
                ui.t("open_lab"),
                on_click=jump_to_ux_lab,
                args=(rec, finding["start"], finding["end"], ch_idx if ch_idx >= 0 else None),
                type="primary",
                icon=":material/ecg_heart:",
                width="stretch",
                key="ux_find_open_lab",
            )
            if grouped:
                _group_decision(ui, science, detail)
            elif not finding.get("is_synthetic"):
                with st.form(f"ux_find_rev_{chosen_id}"):
                    r_stat = st.selectbox(
                        ui.t("review_status"),
                        REVIEW_STATES,
                        index=REVIEW_STATES.index(finding["review_status"]),
                        format_func=ui.t,
                        key=f"ux_find_rstat_{chosen_id}",
                    )
                    r_notes = st.text_area(ui.t("review_notes"), finding.get("review_notes") or "", max_chars=2000)
                    if st.form_submit_button(ui.t("save_review"), width="stretch"):
                        review.save(chosen_id, r_stat, r_notes)
                        st.session_state["studio_flash"] = "saved"
                        st.rerun()
            else:
                st.caption(ui.t("synthetic_warning"))

            with st.expander(ui.t("provenance")):
                if grouped:
                    st.json({"recording_sha256": science.context["recording_sha256"], **detail})
                else:
                    st.json({"id": finding["id"], "analysis": finding["analysis"],
                             "threshold": finding["threshold"], "reference": finding["reference"],
                             "configuration": finding["analysis_config"]})

    with sig_col:
        with st.container(border=True):
            st.subheader(ui.t("ux_supporting_evidence"))
            ch_map = {c["index"]: c for c in rec["channels"]}
            target_ch = ch_map.get(finding["channel_index"]) or next((c for c in rec["channels"] if c["kind"] == "EEG"), None)
            if target_ch and src_mode != "synthetic_fixture":
                p_start = max(0.0, float(finding["start"]) - 5.0)
                p_end = min(float(rec["duration"]), max(p_start + 15.0, float(finding["end"]) + 5.0))
                try:
                    win = science.native_trace(TimeWindow(p_start, min(60.0, p_end - p_start)), target_ch["index"])
                    sig_fig = go.Figure(
                        go.Scattergl(
                            x=win.time,
                            y=win.values,
                            mode="lines",
                            line={"color": tk.raw_trace, "width": 1.2},
                            name=target_ch["label"],
                        )
                    )
                    sig_fig.add_vrect(
                        x0=finding["start"],
                        x1=min(finding["end"], win.time[-1]),
                        fillcolor=tk.event_colors.get(finding["category"], tk.palette[5]),
                        opacity=0.22,
                        line_width=1,
                    )
                    ux_plot(ui, ux_plot_layout(sig_fig, ui.t("elapsed"), win.unit or "", height=255, tokens=tk, show_legend=False), f"ux_find_sig_{chosen_id}")
                except OPERATION_ERRORS:
                    st.caption(ui.t("no_measurable"))
            else:
                st.caption(ui.t("no_measurable"))
