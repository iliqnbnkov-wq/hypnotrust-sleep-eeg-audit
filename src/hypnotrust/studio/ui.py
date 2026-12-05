"""The persistent Research Studio shell and overview."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .design import workspace_style
from .i18n import translate
from .registry import Registry, default_root
from .sleep import MODEL_RELEASE, model_status
from .ui_common import OPERATION_ERRORS, UI

NAVIGATION = {
    "research_area": ("overview", "participants", "registry", "lab", "sleep", "quality", "deviations", "findings", "analytics",
                      "reliability", "report"),
    "clinical_area": ("breathing", "biomarkers"),
    "system_area": ("datasets", "settings", "docs"),
}
RECORDING_PAGES = {"registry", "lab", "sleep", "quality", "deviations", "findings", "report", "breathing", "biomarkers"}
WORKFLOWS = ("spectral", "staging", "quality", "deviations")


@st.cache_resource
def registry_at(path: str) -> Registry:
    return Registry(Path(path))


def _coverage(intervals) -> float:
    current_end = total = 0.0
    for start, end in sorted(intervals):
        if end > current_end:
            total += end - max(start, current_end)
            current_end = end
    return total


def overview(ui: UI):
    scope = st.segmented_control(ui.t("data_scope"), ("all_scope", "imported_scope", "synthetic_data"),
                                 default="all_scope", format_func=ui.t)
    records = [
        r for r in ui.recordings
        if scope in {None, "all_scope"} or (r["dataset"] == "synthetic") == (scope == "synthetic_data")
    ]
    identifiers = {r["id"] for r in records}
    people = ui.registry.participants()
    count = len(people) if scope in {None, "all_scope"} else len({r["participant"] for r in records})
    with ui.registry.connect() as db:
        history = [dict(row) for row in db.execute(
            "SELECT id,recording,kind,status,created, "
            "CASE kind WHEN 'spectral' THEN json_extract(settings,'$.start') "
            "WHEN 'quality' THEN json_extract(result,'$.scan_start') "
            "WHEN 'staging' THEN COALESCE(json_extract(result,'$.epochs[0].start'),0) END AS start, "
            "CASE kind WHEN 'spectral' THEN json_extract(settings,'$.end') "
            "WHEN 'quality' THEN json_extract(result,'$.scan_end') "
            "WHEN 'staging' THEN 30+json_extract(result,'$.epochs[#-1].start') END AS end "
            "FROM analyses ORDER BY created DESC,id"
        ) if row["recording"] in identifiers]
        review_counts = {r["analysis"]: r["n"] for r in db.execute(
            "SELECT e.analysis,COUNT(*) n FROM events e "
            "LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE event=e.id) "
            "WHERE r.status IS NULL OR r.status IN ('unreviewed','expert') GROUP BY e.analysis"
        )}
    latest_complete = {}
    intervals: dict[str, list] = {}
    for entry in history:
        if entry["status"] == "complete":
            latest_complete.setdefault((entry["recording"], entry["kind"]), entry["id"])
            start, end = entry["start"], entry["end"]
            if start is not None and end is not None and end > start:
                intervals.setdefault(entry["recording"], []).append((start, end))
    uncertain = quality_flags = quality_windows = 0
    with ui.registry.connect() as db:
        for (_, kind), analysis in latest_complete.items():
            if kind == "quality":
                row = db.execute(
                    "SELECT json_extract(result,'$.flag_count'),json_extract(result,'$.window_count') "
                    "FROM analyses WHERE id=?", (analysis,)
                ).fetchone()
                quality_flags += row[0] or 0
                quality_windows += row[1] or 0
            elif kind == "staging":
                uncertain += db.execute(
                    "SELECT COUNT(*) FROM analyses a,json_each(a.result,'$.epochs') "
                    "WHERE a.id=? AND json_extract(value,'$.review')=1 "
                    "AND NOT EXISTS (SELECT 1 FROM events e WHERE e.analysis=a.id)", (analysis,)
                ).fetchone()[0]
    completed = sum(h["status"] == "complete" for h in history)
    latest_status = {}
    for entry in history:
        latest_status.setdefault((entry["recording"], entry["kind"]), entry["status"])
    incomplete = sum(latest_status.get((r["id"], kind)) != "complete"
                     for r in records for kind in WORKFLOWS)
    review = sum(review_counts.get(i, 0) for i in latest_complete.values()) + uncertain
    metrics = [
        ("participants", count), ("recordings", len(records)),
        ("analyzed_h", f"{sum(_coverage(x) for x in intervals.values())/3600:.2f}"),
        ("completed", completed), ("incomplete", incomplete), ("review_segments", review),
    ]
    with st.container(key="overview_metrics"):
        for column, (key, value) in zip(st.columns(len(metrics)), metrics):
            column.metric(ui.t(key), value)
    st.caption(ui.t("overview_scope"))
    activity, signal = st.columns((2.3, 1))
    with activity:
        st.subheader(ui.t("recent"))
        if history:
            by_id = {r["id"]: ui.label(r) for r in records}
            ui.show([
                {"recording": by_id[h["recording"]], "kind": ui.t(h["kind"]),
                 "status": ui.t(h["status"]), "created": h["created"]} for h in history[:12]
            ])
        else:
            st.info(ui.t("empty_history"))
    with signal.container(border=True):
        st.subheader(ui.t("model"))
        st.write(f"{MODEL_RELEASE} · {ui.t(model_status())}")
        st.subheader(ui.t("quality_status"))
        st.write(f"{sum((r['id'], 'quality') in latest_complete for r in records)} / {len(records)}")
        st.caption(f"{ui.t('flag_count')} {quality_flags} · {ui.t('window_count')} {quality_windows}")
        st.caption(f"{ui.t('channels')} · "
                   + (", ".join(sorted({ui.t(c["kind"]) for r in records for c in r["channels"]})) or "—"))
    if not records:
        st.info(ui.t("empty_records"))


def _change_page(page: str):
    st.session_state["studio_page"] = page


def _sidebar(db: Registry, lang: str, records: list[dict], page: str) -> UI:
    with st.sidebar:
        st.markdown('<div class="ht-brand"><strong>HypnoTrust</strong><span>Research Studio</span></div>',
                    unsafe_allow_html=True)
        ui = UI(db, lang, records, None)
        by_id = {rec["id"]: rec for rec in records}
        selected = None
        if by_id:
            imported = st.session_state.pop("studio_imported_recording", None)
            current = st.session_state.get("active_recording")
            previous = st.session_state.get("studio_saved_active")
            if imported in by_id:
                st.session_state["active_recording"] = imported
            elif current not in by_id:
                st.session_state["active_recording"] = previous if previous in by_id else next(iter(by_id))
            selected = st.selectbox(ui.t("active_recording"), list(by_id), index=None,
                                    format_func=lambda key: ui.label(by_id[key], compact=True), key="active_recording")
            if selected:
                st.session_state["studio_saved_active"] = selected
        else:
            st.selectbox(ui.t("active_recording"), [], key="empty_active_recording", disabled=True)
        with st.container(key="studio_nav"):
            for group, routes in NAVIGATION.items():
                st.caption(ui.t(group))
                for route in routes:
                    st.button(ui.t(route), key=f"nav_{route}", type="primary" if route == page else "tertiary",
                              width="stretch", on_click=_change_page, args=(route,))
        language = st.selectbox(ui.t("language"), ("en", "bg"), index=int(lang == "bg"),
                                format_func={"en": "English", "bg": "Български"}.get, key="studio_language")
        if language != lang:
            db.set_setting("language", language)
            st.rerun()
        st.caption(ui.t("prototype"))
    return UI(db, lang, records, by_id.get(selected))


def main():
    from .ui_analysis import deviations_page, quality_page, sleep_page
    from .ui_datasets import dataset_page
    from .ui_findings import findings_page
    from .ui_lab import lab_page
    from .ui_records import participants_page, recording_library
    from .ui_reliability import reliability_page
    from .ui_research import analytics_page, biomarkers_page, breathing_page, documentation_page, report_page, settings_page

    st.set_page_config(page_title="HypnoTrust Research Studio", page_icon=":material/monitoring:", layout="wide")
    workspace_style()
    try:
        db = registry_at(str(default_root()))
        lang = db.setting("language", "en")
        records = db.recordings()
    except OPERATION_ERRORS as error:
        st.title("HypnoTrust Research Studio")
        st.error(translate("en", str(error) if isinstance(error, ValueError) else "registry_storage"))
        return
    render = {
        "overview": overview, "participants": participants_page, "registry": recording_library,
        "lab": lab_page, "sleep": sleep_page, "quality": quality_page, "deviations": deviations_page, "findings": findings_page,
        "analytics": analytics_page, "reliability": reliability_page, "report": report_page, "breathing": breathing_page,
        "biomarkers": biomarkers_page, "datasets": dataset_page, "settings": settings_page, "docs": documentation_page,
    }
    page = st.session_state.get("studio_page", "overview")
    if page not in render:
        page = "overview"
    ui = _sidebar(db, lang, records, page)
    with st.container(key="studio_context"):
        st.title(ui.t(page))
        if ui.recording and page in RECORDING_PAGES:
            rec = ui.recording
            st.caption(
                f"{ui.label(rec)}  ·  {ui.dataset(rec['dataset'])}  ·  {ui.cohort(rec['cohort'], rec['dataset'])}"
                f"  ·  {rec['duration'] / 3600:.2f} h  ·  {ui.t('channels')} {len(rec['channels'])}"
            )
    if flash := st.session_state.pop("studio_flash", None):
        st.success(ui.t(flash))
    try:
        render[page](ui)
    except OPERATION_ERRORS as error:
        ui.error(error)
