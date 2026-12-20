"""Main Streamlit application shell for HypnoTrust Research Studio UX."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from hypnotrust.studio.findings import REVIEW_KINDS
from hypnotrust.studio.i18n import translate
from hypnotrust.studio.registry import Registry, default_root
from hypnotrust.studio.review_store import evidence_revisions
from hypnotrust.studio.ui_common import OPERATION_ERRORS
from .page_findings import findings_page
from .page_lab import lab_page
from .page_night_overview import night_overview_page
from .page_signal_map import signal_map_page
from .pages_analysis import deviations_page, quality_page, reliability_page, sleep_page
from .pages_research import (
    analytics_page,
    biomarkers_page,
    breathing_page,
    documentation_page,
    report_page,
    settings_page,
    transitions_page,
)
from .pages_workspace import datasets_page, overview_page, participants_page, recording_library_page
from .shell import (
    EVIDENCE_PAGES,
    UXContext,
    get_selected_evidence,
    recording_coverage_pct,
    render_bottom_status_bar,
    render_evidence_panel,
    render_mode_bar,
    render_sidebar,
    render_top_workspace_bar,
    set_selected_evidence,
)
from .tokens import get_tokens, inject_workstation_css


@st.cache_resource
def ux_registry_at(path: str) -> Registry:
    return Registry(Path(path))


def _clear_invalid_evidence(db: Registry, recording: dict | None) -> None:
    evidence = get_selected_evidence()
    if evidence is None:
        return
    if evidence.get("standalone_fixture") or recording is None or evidence.get("recording") != recording["id"]:
        set_selected_evidence(None)
        return
    if evidence.get("group_review"):
        if evidence.get("evidence_revisions") != evidence_revisions(db, recording["id"]):
            set_selected_evidence(None)
    elif evidence.get("source") in REVIEW_KINDS and evidence.get("analysis"):
        if evidence["analysis"] != evidence_revisions(db, recording["id"]).get(evidence["source"]):
            set_selected_evidence(None)


def main() -> None:
    st.set_page_config(
        page_title="HypnoTrust Research Studio",
        page_icon=":material/monitoring:",
        layout="wide",
    )
    tokens = get_tokens()
    inject_workstation_css(tokens)
    focused = st.session_state.get("ux_focus", False)
    if focused:
        st.html("""<style>
            [data-testid="stSidebar"], [data-testid="stExpandSidebarButton"] { display: none; }
        </style>""")

    try:
        db = ux_registry_at(str(default_root()))
        lang = db.setting("language", "en")
        records = db.recordings()
    except OPERATION_ERRORS as error:
        st.title("HypnoTrust Research Studio")
        st.error(translate("en", str(error) if isinstance(error, ValueError) else "registry_storage"))
        return

    routes = {
        "overview": overview_page,
        "participants": participants_page,
        "registry": recording_library_page,
        "datasets": datasets_page,
        "lab": lab_page,
        "signal_map": signal_map_page,
        "sleep": sleep_page,
        "night_overview": night_overview_page,
        "quality": quality_page,
        "deviations": deviations_page,
        "findings": findings_page,
        "reliability": reliability_page,
        "analytics": analytics_page,
        "transitions": transitions_page,
        "breathing": breathing_page,
        "biomarkers": biomarkers_page,
        "report": report_page,
        "settings": settings_page,
        "docs": documentation_page,
    }

    page = st.session_state.get("studio_page", "overview")
    if page not in routes:
        page = "overview"
    st.session_state["studio_page"] = page

    ui = render_sidebar(db, lang, records, page)
    _clear_invalid_evidence(db, ui.recording)
    progress = db.progress()
    cov_pct = recording_coverage_pct(db, ui.recording) if ui.recording else None
    annot_digests = db.annotation_digests()
    has_annot = bool(ui.recording and ui.recording["id"] in annot_digests)

    ctx = UXContext(
        ui=ui,
        tokens=tokens,
        page=page,
        progress=progress,
        coverage_pct=cov_pct,
        has_annotations=has_annot,
    )

    with st.container(key="ux_record_context"):
        render_top_workspace_bar(ctx)
        render_mode_bar(ctx)

    if flash := st.session_state.pop("studio_flash", None):
        st.success(ui.t(flash))

    evidence_open = not focused and page in EVIDENCE_PAGES and st.session_state.get("ux_evidence_open", True)
    try:
        if evidence_open:
            main_col, ev_col = st.columns((3.25, 1.15), gap="small")
            with main_col:
                routes[page](ctx)
            with ev_col:
                render_evidence_panel(ctx)
        else:
            routes[page](ctx)
    except OPERATION_ERRORS as error:
        ui.error(error)

    render_bottom_status_bar(ctx)
