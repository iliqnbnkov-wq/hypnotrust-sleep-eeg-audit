"""Local findings timeline, evidence grouping and adjudication."""

import plotly.graph_objects as go
import streamlit as st

from .findings import CATEGORIES, ensure_observations, explanation, findings, group_findings
from .registry import REVIEW_STATES
from .ui_common import UI, jump_to_lab, layout, review_form


def findings_page(ui: UI):
    record = ui.need_recording()
    if record is None:
        return
    st.caption(ui.t("findings_scope"))
    if st.button(ui.t("run_observations")):
        ensure_observations(ui.registry, record)
        st.success(ui.t("saved"))
    rows = findings(ui.registry, record)
    if not rows:
        st.info(ui.t("no_events"))
        return
    a, b, c = st.columns(3)
    category = a.multiselect(ui.t("category"), CATEGORIES, format_func=ui.t)
    priority = b.multiselect(ui.t("priority"), ("priority_high", "review", "informational"), format_func=ui.t)
    review = c.multiselect(ui.t("review_status"), REVIEW_STATES, format_func=ui.t)
    visible = [row for row in rows if (not category or row["category"] in category)
               and (not priority or row["priority"] in priority) and (not review or row["review_status"] in review)]
    if not visible:
        st.info(ui.t("no_events"))
        return
    # Group membership is invariant under display filters.
    active = {row["id"] for row in visible}
    groups = [group for group in group_findings(rows) if any(row["id"] in active for row in group["evidence"])]
    st.metric(ui.t("findings"), len(visible))
    timeline = go.Figure()
    for name in CATEGORIES:
        points = [row for row in visible if row["category"] == name]
        if points:
            timeline.add_scattergl(
                x=[(row["start"] + row["end"]) * 0.5 for row in points],
                y=[ui.t(name)] * len(points), mode="markers", name=ui.t(name),
                customdata=[[row["start"], row["end"], ui.t(row["channel"]), ui.t(row["review_status"])] for row in points],
                hovertemplate="%{customdata[0]:.1f}–%{customdata[1]:.1f} s · %{customdata[2]}<br>"
                              "%{customdata[3]}<extra></extra>")
    st.plotly_chart(layout(timeline, ui.t("elapsed"), height=340).update_layout(showlegend=False),
                    width="stretch", theme=None, key="findings_timeline")
    by_group = {group["id"]: group for group in groups}

    def label(key):
        group = by_group[key]
        first = group["evidence"][0]
        return (f"{group['start']:.1f}–{group['end']:.1f} s · {ui.t(first['channel'])} · "
                f"{ui.t(first['method'])} ({len(group['evidence'])})")

    chosen = st.selectbox(ui.t("finding_group"), list(by_group), format_func=label)
    group = by_group[chosen]
    by_event = {row["id"]: row for row in group["evidence"]}
    selected = st.selectbox(ui.t("selected_event"), list(by_event),
                            format_func=lambda key: ui.t(by_event[key]["method"]), key="evidence_" + chosen)
    evidence = by_event[selected]
    st.write(explanation(evidence, ui.language))
    st.caption(f"{ui.t('priority')} · {ui.t(evidence['priority'])}   |   "
               f"{ui.t('review_status')} · {ui.t(evidence['review_status'])}")
    with st.expander(ui.t("provenance")):
        st.json({"id": evidence["id"], "analysis": evidence["analysis"], "threshold": evidence["threshold"],
                 "reference": evidence["reference"], "configuration": evidence["analysis_config"]})
    index = evidence["channel_index"]
    st.button(ui.t("open_lab"), on_click=jump_to_lab,
              args=(record, evidence["start"], evidence["end"], index if index >= 0 else None))
    if evidence["end"] - evidence["start"] > 300:
        st.caption(ui.t("finding_interval_preview"))
    review_form(ui, evidence, prefix="findings_")
