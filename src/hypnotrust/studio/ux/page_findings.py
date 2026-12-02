"""Intelligent Findings workspace (HT-P3-004 Codex contract presentation + live registry findings)."""

from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

from hypnotrust.studio.findings import CATEGORIES, ensure_observations, explanation
from hypnotrust.studio.registry import REVIEW_STATES
from hypnotrust.studio.signal_io import open_edf, read_window
from .contracts import REVIEW_BUDGETS, FindingsQuery, filter_findings
from .fixtures import synthetic_findings_fixture
from .integration import RegistryReview, ReviewSource
from .shell import UXContext, jump_to_ux_lab, paginated_table, set_selected_evidence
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
    review: ReviewSource = RegistryReview(ui.registry)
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

    c_src, c_obs = st.columns((2.5, 1.3), vertical_alignment="center")
    src_mode = c_src.segmented_control(
        ui.t("ux_findings_source"),
        ("live", "synthetic_fixture"),
        default="live",
        format_func=lambda k: ui.t("ux_live_registry") if k == "live" else ui.t("ux_synthetic_fixture"),
        key="ux_findings_source_mode",
    ) or "live"

    if c_obs.button(ui.t("run_observations"), icon=":material/playlist_add_check:", width="stretch", key="ux_run_obs"):
        ensure_observations(ui.registry, rec)
        st.success(ui.t("saved"))

    if src_mode == "live":
        all_rows = review.findings(rec)
        if not all_rows:
            st.info(ui.t("no_events"))
            st.caption(ui.t("findings_scope"))
            return
    else:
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

    finding = dict(by_id[chosen_id])
    finding["explanation"] = explanation(finding, ui.language)
    set_selected_evidence(finding)

    det_col, sig_col = st.columns((1.15, 1.35), gap="small")
    with det_col:
        with st.container(border=True):
            st.subheader(ui.t("explanation"))
            st.write(finding["explanation"])
            st.caption(f"{ui.t('priority')}: `{ui.t(finding['priority'])}` · {ui.t('review_status')}: `{ui.t(finding['review_status'])}`")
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
            if not finding.get("is_synthetic"):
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
                st.json({
                    "id": finding["id"],
                    "analysis": finding["analysis"],
                    "threshold": finding["threshold"],
                    "reference": finding["reference"],
                    "configuration": finding["analysis_config"],
                })

    with sig_col:
        with st.container(border=True):
            st.subheader(ui.t("ux_supporting_evidence"))
            ch_map = {c["index"]: c for c in rec["channels"]}
            target_ch = ch_map.get(finding["channel_index"]) or next((c for c in rec["channels"] if c["kind"] == "EEG"), None)
            if target_ch:
                p_start = max(0.0, float(finding["start"]) - 5.0)
                p_end = min(float(rec["duration"]), max(p_start + 15.0, float(finding["end"]) + 5.0))
                try:
                    edf = open_edf(ui.raw(rec))
                    win = read_window(edf, target_ch, p_start, min(60.0, p_end - p_start))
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
                except Exception:
                    st.caption(ui.t("no_measurable"))
            else:
                st.caption(ui.t("no_measurable"))
