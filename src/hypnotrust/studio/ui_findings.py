"""Specialist research review in the existing Findings workspace."""

from dataclasses import asdict

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .findings import CATEGORIES, ensure_observations
from .review_budget import ReviewBudget, select_budget
from .review_capabilities import assess_capabilities
from .review_engine import LANES, GroupPolicy, REVIEW_STATES
from .review_explanation import describe_evidence, describe_priority
from .review_priority import PriorityPolicy
from .review_signals import source_fingerprint, window_response
from .review_store import (
    build_groups, evidence_detail, evidence_revisions, group_history, ranked_groups, review_mapping,
    save_group_review, saved_group_reviews,
)
from .ui_common import OPERATION_ERRORS, UI, jump_to_lab, layout, plot, review_form


PAGE_SIZE = 25
BUDGETS = tuple(("count", n) for n in (10, 25, 50, 100)) + tuple(("percent", n) for n in (5, 10, 20)) + (
    tuple(("minutes", n) for n in (5, 15, 30, 60)) + (("all", 1),)
)


@st.cache_data(max_entries=8, show_spinner=False)
def _collection(_registry, root, record, revisions, grouping, priority):
    return ranked_groups(build_groups(_registry, record, grouping, revisions), {}, priority)


@st.cache_data(max_entries=32, show_spinner=False)
def _preview(_registry, fingerprint, record, start, end, indices):
    return window_response(_registry, record, start, end, indices, fingerprint=fingerprint)


@st.cache_data(max_entries=8, show_spinner=False)
def _capabilities(_registry, fingerprint, record, revisions, reference_revision):
    return assess_capabilities(_registry, record, revisions=revisions)


def _recording(ui: UI) -> dict | None:
    if not ui.recordings:
        st.info(ui.t("empty_records"))
        return None
    participants = sorted({row["participant"] for row in ui.recordings})
    current = ui.recording["participant"] if ui.recording else participants[0]
    a, b = st.columns(2)
    participant = a.selectbox(ui.t("participant"), participants, index=participants.index(current),
                              key="review_participant_" + current)
    records = {row["id"]: row for row in ui.recordings if row["participant"] == participant}
    ids = list(records)
    selected = ui.recording["id"] if ui.recording and ui.recording["id"] in ids else ids[0]
    identifier = b.selectbox(ui.t("recording"), ids, index=ids.index(selected),
                             format_func=lambda key: ui.label(records[key]), key="review_recording_" + participant)
    return records[identifier]


def _open_saved_report(recording_id: str):
    st.session_state["active_recording"] = recording_id
    st.session_state["review_scope_" + recording_id] = "review_selected_only"
    st.session_state["studio_page"] = "report"


def _policies(ui: UI) -> tuple[GroupPolicy, PriorityPolicy]:
    with st.expander(ui.t("review_grouping_settings")):
        a, b = st.columns(2)
        gap = a.number_input(ui.t("review_gap"), 0.0, 10.0, 2.0, step=0.5)
        span = b.number_input(ui.t("review_max_span"), 15.0, 300.0, 90.0, step=15.0)
        cross = a.checkbox(ui.t("review_cross_eeg"), value=True)
        related = a.checkbox(ui.t("review_related_categories"), value=True)
        stage = b.checkbox(ui.t("review_stage_context"), value=True)
        flagged = b.slider(ui.t("review_flagged_weight"), 0.0, 1.0, 0.25, step=0.05)
    return GroupPolicy(gap, span, cross, related, stage), PriorityPolicy(flagged_deviation=flagged)


def _filters(ui: UI, groups: list[dict]):
    a, b, c = st.columns(3)
    lanes = tuple(dict.fromkeys(LANES.values()))
    lane = a.selectbox(ui.t("review_lane"), ("all", *lanes),
                       format_func=lambda k: ui.t("review_all_queues" if k == "all" else "review_lane_" + k))
    categories = b.multiselect(ui.t("category"), CATEGORIES, format_func=ui.t)
    levels = c.multiselect(ui.t("priority"), ("high", "medium", "low"),
                           format_func=lambda k: ui.t("review_level_" + k))
    states = a.multiselect(ui.t("review_status"), REVIEW_STATES, format_func=lambda k: ui.t("review_state_" + k))
    query = b.text_input(ui.t("review_search")).strip().casefold()
    kind, amount = c.selectbox(ui.t("review_budget"), BUDGETS, index=0,
                              format_func=lambda pair: ui.t("review_" + pair[0], amount=pair[1]))
    visible = []
    for group in groups:
        if (lane != "all" and lane != group["lane"] or categories and not set(categories).intersection(group["categories"])
                or levels and group["priority"]["level"] not in levels or states and group["review_status"] not in states):
            continue
        if query:
            methods = {row["method"] for row in group["evidence"]}
            fields = (*group["channels"], *(ui.t(k) for k in methods), *methods,
                      group["id"], f"{group['start']:.3f} {group['end']:.3f}", *group["evidence_ids"])
            if not all(word in " ".join(fields).casefold() for word in query.split()):
                continue
        visible.append(group)
    return visible, ReviewBudget(kind, amount), {"lane": lane, "categories": categories, "levels": levels,
                                                 "states": states, "query": query}


def _timeline(ui: UI, record: dict, groups: list[dict], chosen: dict):
    counts, bins = np.histogram([g["start"] for g in groups], bins=100, range=(0, record["duration"]))
    chart = go.Figure(go.Bar(x=(bins[1:] + bins[:-1]) * 0.5, y=counts, width=np.diff(bins),
                            hovertemplate="%{x:.1f} s · %{y}<extra></extra>"))
    chart.add_vrect(x0=chosen["start"], x1=chosen["end"], fillcolor="#b86a35", opacity=0.28, line_width=0)
    plot(ui, layout(chart, ui.t("elapsed"), ui.t("review_timeline_count"), height=235), "specialist_timeline")


def _choose(ui: UI, record: dict, selected: list[dict]) -> dict:
    key = "review_offset_" + record["id"]
    offset = min(max(0, st.session_state.get(key, 0)), len(selected) - 1)
    first = (offset // PAGE_SIZE) * PAGE_SIZE
    page = selected[first:first + PAGE_SIZE]
    left, middle, right = st.columns((1, 3, 1))
    if left.button(ui.t("review_previous"), disabled=offset == 0):
        st.session_state[key] = offset - 1
        st.rerun()
    if right.button(ui.t("review_next"), disabled=offset == len(selected) - 1):
        st.session_state[key] = offset + 1
        st.rerun()
    chosen = middle.selectbox(
        ui.t("finding_group"), list(range(first, first + len(page))), index=offset - first,
        key=f"review_select_{record['id']}_{offset}_{selected[offset]['id']}",
        format_func=lambda i: f"{i + 1} · {selected[i]['start']:.1f}–{selected[i]['end']:.1f} s · "
                              + ui.t("review_lane_" + selected[i]["lane"]),
    )
    if chosen != offset:
        st.session_state[key] = chosen
        st.rerun()
    page_count = (len(selected) + PAGE_SIZE - 1) // PAGE_SIZE
    if page_count > 1:
        current_page = first // PAGE_SIZE + 1
        requested = st.number_input(ui.t("review_page"), 1, page_count, current_page, step=1,
                                    key=f"review_page_{record['id']}_{current_page}")
        if requested != current_page:
            st.session_state[key] = (requested - 1) * PAGE_SIZE
            st.rerun()
    ui.show([{"start": row["start"], "end": row["end"], "channels": ", ".join(row["channels"]),
              "category": ", ".join(ui.t(k) for k in row["categories"]),
              "review_rank": round(row["priority"]["value"], 2),
              "review_status": ui.t("review_state_" + row["review_status"])} for row in page])
    return selected[offset]


def _signals(ui: UI, record: dict, group: dict):
    st.subheader(ui.t("review_preview_title"))
    indices = tuple(i for i in group["channel_indices"] if i >= 0)
    if not indices:
        indices = tuple(c["index"] for c in record["channels"] if c["kind"] == "EEG")[:2]
    if not indices:
        st.info(ui.t("review_signal_evidence_unavailable"))
        return
    start = max(0.0, group["start"] - 2)
    end = min(record["duration"], start + 120.0, group["end"] + 2.0)
    try:
        fingerprint = source_fingerprint(ui.registry, record)
        preview = _preview(ui.registry, fingerprint, record, start, end, indices[:4])
    except OPERATION_ERRORS as error:
        ui.error(error)
        return
    if end < group["end"] or len(indices) > 4:
        st.caption(ui.t("review_preview_subset"))
    spectra = go.Figure()
    band_rows = []
    # Separate physical units by labeling each trace and using an independent y-axis.
    from plotly.subplots import make_subplots

    waves = make_subplots(rows=len(preview["channels"]), cols=1, shared_xaxes=True,
                          vertical_spacing=min(0.08, 0.40 / len(preview["channels"])))
    for i, channel in enumerate(preview["channels"], start=1):
        waves.add_scatter(x=channel["elapsed_s"], y=channel["values"], name=channel["label"],
                          mode="lines", row=i, col=1)
        waves.update_yaxes(title_text=channel["unit"], row=i, col=1)
        if channel["spectrum"] is not None:
            spectrum = channel["spectrum"]
            spectra.add_scatter(x=spectrum["frequency_hz"], y=spectrum["power_uv2_per_hz"], name=channel["label"])
            band_rows.append({"channels": channel["label"], "review_delta": spectrum["delta_uv2"]})
    waves.add_vrect(x0=group["start"], x1=min(group["end"], end), fillcolor="#b86a35", opacity=0.12, line_width=0)
    plot(ui, layout(waves, ui.t("elapsed"), height=max(250, 125 * len(preview["channels"]))), "specialist_signals")
    if band_rows:
        st.subheader(ui.t("review_spectrum"))
        plot(ui, layout(spectra, "Hz", ui.t("review_psd"), height=255), "specialist_spectrum")
        ui.show(band_rows)


def _decisions(ui: UI, group: dict, history: dict):
    stored = history.get(group["id"], {})
    with st.form("review_current_group_" + group["id"]):
        state = st.selectbox(ui.t("review_group_decision"), REVIEW_STATES,
                             index=REVIEW_STATES.index(group["review_status"]),
                             format_func=lambda k: ui.t("review_state_" + k))
        notes = st.text_area(ui.t("review_notes"), value=stored.get("notes", ""), max_chars=4000)
        correction = st.text_area(ui.t("review_correction"), value=stored.get("correction", ""), max_chars=4000)
        if st.form_submit_button(ui.t("review_save_group")):
            save_group_review(ui.registry, group, state, notes, correction)
            st.success(ui.t("saved"))
            st.rerun()
    past = group_history(ui.registry, group["id"])
    if past:
        with st.expander(ui.t("review_history")):
            ui.show([{**row, "status": ui.t("review_state_" + row["status"])} for row in past])


def findings_page(ui: UI):
    record = _recording(ui)
    if record is None:
        return
    st.caption(ui.t("review_scope_note"))
    if st.button(ui.t("run_observations")):
        ensure_observations(ui.registry, record)
        st.success(ui.t("saved"))
    grouping, priority = _policies(ui)
    revisions = evidence_revisions(ui.registry, record["id"])
    capability = st.expander(ui.t("review_capabilities"), on_change="rerun")
    if capability.open:
        with capability:
            try:
                fingerprint = source_fingerprint(ui.registry, record)
                reference = ui.registry.latest_annotations(record["id"])
                checks = _capabilities(ui.registry, fingerprint, record, revisions, reference["id"] if reference else None)
            except OPERATION_ERRORS:
                checks = assess_capabilities(ui.registry, record, revisions=revisions)
            ui.show([{"kind": ui.t("capability_" + key), "status": ui.t("capability_status_" + item["status"]),
                      "review_reasons": ", ".join(ui.t(reason) for reason in item["reasons"])}
                     for key, item in checks["checks"].items()])
    groups = _collection(ui.registry, str(ui.registry.root), record, revisions, grouping, priority)
    if not groups:
        st.info(ui.t("no_events"))
        return
    history = saved_group_reviews(ui.registry, record["id"])
    if history:
        groups = ranked_groups(groups, history, priority)
    eligible, budget, filters = _filters(ui, groups)
    selected, summary = select_budget(eligible, budget)
    a, b, c = st.columns(3)
    a.metric(ui.t("review_original_total"), sum(len(g["evidence_ids"]) for g in groups))
    b.metric(ui.t("review_groups_total"), len(groups))
    c.metric(ui.t("review_selected_groups"), len(selected))
    st.caption(ui.t("review_realized", seconds=summary["unique_seconds"], epochs=summary["unique_full_epochs"],
                    intersecting=summary["unique_intersecting_epochs"]))
    if summary["unused_seconds"] is not None:
        st.caption(ui.t("review_unused", seconds=summary["unused_seconds"]))
    if st.button(ui.t("review_store_selection")):
        st.session_state["review_report_" + record["id"]] = {
            "schema": "ht-review-selection/1", "recording": record["id"], "revisions": revisions,
            "grouping": asdict(grouping), "priority": asdict(priority), "filters": filters,
            "budget": summary, "selected_ids": [group["id"] for group in selected],
        }
        st.success(ui.t("review_selection_ready"))
    if "review_report_" + record["id"] in st.session_state:
        st.button(ui.t("review_open_report"), on_click=_open_saved_report, args=(record["id"],))
    if history:
        with st.expander(ui.t("review_historical_groups")):
            ui.show([{"id": identifier, "review_status": ui.t("review_state_" + row["status"]),
                      "created": row["created"], "start": row["snapshot"]["start"], "end": row["snapshot"]["end"]}
                     for identifier, row in list(history.items())[:PAGE_SIZE]])
    if not selected:
        st.info(ui.t("no_events"))
        return
    group = _choose(ui, record, selected)
    _timeline(ui, record, eligible, group)
    st.write(describe_priority(group, ui.language))
    if group["oversized"]:
        st.caption(ui.t("review_indivisible"))
    related = review_mapping([group], history).get(group["id"], [])
    for prior in related:
        st.warning(f"{ui.t(prior['mapping'])} · {ui.t('review_state_' + prior['status'])} · {prior['created']}")
    _signals(ui, record, group)
    index = next((i for i in group["channel_indices"] if i >= 0), None)
    st.button(ui.t("open_lab"), on_click=jump_to_lab, args=(record, group["start"], group["end"], index))
    _decisions(ui, group, history)

    original = st.expander(ui.t("review_original_detail"), on_change="rerun")
    if original.open:
        with original:
            rows = evidence_detail(ui.registry, record, group)
            by_id = {row["id"]: row for row in rows}
            if by_id:
                choice = st.selectbox(ui.t("selected_event"), tuple(by_id),
                                      format_func=lambda k: f"{ui.t(by_id[k]['method'])} · {by_id[k]['start']:.1f} s")
                row = by_id[choice]
                st.write(describe_evidence(row, group, ui.language))
                st.json({key: row.get(key) for key in ("id", "analysis", "threshold", "reference", "analysis_config")})
                review_form(ui, row, prefix="findings_")
