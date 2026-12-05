"""Intelligent Findings workspace (HT-P3-004 Codex contract presentation + live registry findings)."""

from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

from hypnotrust.studio.findings import CATEGORIES, explanation
from hypnotrust.studio.registry import REVIEW_STATES
from .page_specialist import review_workspace
from .contracts import REVIEW_BUDGETS, FindingsQuery, filter_findings
from .fixtures import synthetic_findings_fixture
from .shell import UXContext, paginated_table, set_selected_evidence
from .tokens import status_pill_html, ux_plot, ux_plot_layout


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
    rec = ui.need_recording()
    if rec is None:
        return

    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;margin-bottom:0.45rem;">'
        f'{status_pill_html(ui.t("ux_workflow_ribbon"), "info", tk)}'
        f'<span style="font-size:0.8rem;color:{tk.ink_muted};">{escape(ui.t("ux_priority_note"))}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    saved_source = "ht007_findings_source"
    source_key = "ux_findings_source_mode" if ui.language == "en" else "ux_findings_source_mode_bg"
    st.session_state.setdefault(source_key, st.session_state.get(saved_source, "live"))
    src_mode = st.segmented_control(
        ui.t("ux_findings_source"),
        ("live", "synthetic_fixture"),
        format_func=lambda k: ui.t("ux_live_registry") if k == "live" else ui.t("ux_synthetic_fixture"),
        key=source_key,
    ) or "live"
    st.session_state[saved_source] = src_mode

    if src_mode == "live":
        review_workspace(ctx, rec)
        return

    all_rows = synthetic_findings_fixture(rec["id"], rec["participant"])
    st.caption(f"{status_pill_html(ui.t('ux_synthetic_demo'), 'synthetic', tk)} · {ui.t('ux_synthetic_fixture')}", unsafe_allow_html=True)

    # Search, Filters & Review Budget Bar
    f1, f2, f3, f4, f5 = st.columns((1.6, 1.3, 1.1, 1.1, 1.1))
    search_text = f1.text_input(ui.t("ux_search_findings"), key="ux_find_search")
    sel_cats = tuple(f2.multiselect(ui.t("category"), CATEGORIES, format_func=ui.t, key="ux_find_cats"))
    sel_prios = tuple(f3.multiselect(ui.t("priority"), ("priority_high", "review", "informational"), format_func=ui.t, key="ux_find_prios"))
    sel_revs = tuple(f4.multiselect(ui.t("review_status"), REVIEW_STATES, format_func=ui.t, key="ux_find_revs"))
    budget = f5.selectbox(
        ui.t("ux_review_budget"),
        REVIEW_BUDGETS,
        index=1,
        format_func=lambda k: ui.t("ux_" + k),
        key="ux_find_budget",
    )

    visible = filter_findings(
        all_rows,
        FindingsQuery(
            categories=sel_cats,
            priorities=sel_prios,
            review_statuses=sel_revs,
            search_text=search_text,
            budget=budget,
        ),
    )

    m1, m2, m3 = st.columns(3)
    m1.metric(ui.t("findings"), f"{len(visible)} / {len(all_rows)}")
    m2.metric(ui.t("priority_high"), sum(r["priority"] == "priority_high" for r in visible))
    m3.metric(ui.t("unreviewed"), sum(r["review_status"] == "unreviewed" for r in visible))

    sel_key = f"ux_active_finding_{rec['id']}_{src_mode}"
    if not visible:
        set_selected_evidence(None)
        st.session_state.pop(sel_key, None)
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
                customdata=[[r["start"], r["end"], ui.t(r["channel"]), ui.t(r["review_status"])] for r in pts],
                hovertemplate="%{customdata[0]:.1f}–%{customdata[1]:.1f} s · %{customdata[2]}<br>%{customdata[3]}<extra></extra>",
            )
    ux_plot(ui, ux_plot_layout(timeline, ui.t("elapsed"), None, height=250, tokens=tk, show_legend=False), "ux_findings_timeline")

    # Searchable paginated table
    tbl_rows = [
        {
            ui.t("start"): round(r["start"], 2),
            ui.t("duration"): round(r["end"] - r["start"], 2),
            ui.t("category"): ui.t(r["category"]),
            ui.t("method"): ui.t(r["method"]),
            ui.t("channel"): ui.t(r["channel"]),
            ui.t("value"): round(r["value"], 4) if isinstance(r["value"], (int, float)) else r["value"],
            ui.t("priority"): ui.t(r["priority"]),
            ui.t("review_status"): ui.t(r["review_status"]),
        }
        for r in visible
    ]
    paginated_table(ui, tbl_rows, "ux_findings_tbl", default_page_size=25)

    # Finding selector + Previous/Next navigation + Supporting Signal Preview + Review
    by_id = {r["id"]: r for r in visible}
    ordered_ids = list(by_id)
    if st.session_state.get(sel_key) not in by_id:
        st.session_state[sel_key] = ordered_ids[0]

    nav_sel, nav_prev, nav_next = st.columns((3.6, 0.9, 0.9), vertical_alignment="bottom")
    chosen_id = nav_sel.selectbox(
        ui.t("selected_event"),
        ordered_ids,
        format_func=lambda fid: (
            f"{by_id[fid]['start']:.1f}–{by_id[fid]['end']:.1f} s · "
            f"{ui.t(by_id[fid]['channel'])} · {ui.t(by_id[fid]['method'])} "
            f"[{ui.t(by_id[fid]['priority'])} · {ui.t(by_id[fid]['review_status'])}]"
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

    finding = dict(by_id[chosen_id], standalone_fixture=True)
    finding["explanation"] = explanation(finding, ui.language)
    set_selected_evidence(finding)
    with st.container(border=True):
        st.subheader(ui.t("explanation"))
        st.write(finding["explanation"])
        st.caption(ui.t("ht007_fixture_detached"))
        with st.expander(ui.t("provenance")):
            st.json({key: finding[key] for key in ("id", "analysis", "threshold", "reference", "analysis_config")})
