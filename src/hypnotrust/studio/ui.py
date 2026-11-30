"""Application navigation and local participant/recording workflows."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .datasets import CHANNEL_KINDS, DATASETS
from .i18n import translate
from .registry import MAX_ANNOTATIONS, Registry, default_root
from .signal_io import synthetic_edf
from .sleep import MODEL_RELEASE, model_status
from .ui_common import OPERATION_ERRORS, UI

PAGES = ("overview", "registry", "lab", "sleep", "quality", "deviations", "analytics", "report", "clinical", "settings")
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
            "WHEN 'quality' THEN json_extract(result,'$.scan_start') WHEN 'staging' THEN 0 END AS start, "
            "CASE kind WHEN 'spectral' THEN json_extract(settings,'$.end') "
            "WHEN 'quality' THEN json_extract(result,'$.scan_end') "
            "WHEN 'staging' THEN 30*json_array_length(result,'$.epochs') END AS end "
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
    for pos in range(0, len(metrics), 3):
        for column, (key, value) in zip(st.columns(3), metrics[pos:pos + 3]):
            column.metric(ui.t(key), value, border=True)
    st.caption(ui.t("overview_scope"))
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader(ui.t("model"))
        st.write(MODEL_RELEASE)
        st.caption(ui.t(model_status()))
    with b.container(border=True):
        st.subheader(ui.t("quality_status"))
        st.write(f"{sum((r['id'], 'quality') in latest_complete for r in records)} / {len(records)}")
        st.caption(f"{ui.t('flag_count')} {quality_flags} · {ui.t('window_count')} {quality_windows}")
        st.caption(f"{ui.t('channels')} · "
                   + (", ".join(sorted({ui.t(c["kind"]) for r in records for c in r["channels"]})) or "—"))
    st.subheader(ui.t("recent"))
    if history:
        by_id = {r["id"]: ui.label(r) for r in records}
        ui.show([
            {"recording": by_id[h["recording"]], "kind": ui.t(h["kind"]),
             "status": ui.t(h["status"]), "created": h["created"]} for h in history[:12]
        ])
    else:
        st.info(ui.t("empty_history"))
    if not records:
        st.info(ui.t("empty_records"))


def _flash(key: str):
    st.session_state["studio_flash"] = key
    st.rerun()


def _load_demo(ui: UI):
    people = {p["id"] for p in ui.registry.participants()}
    for variant, name in enumerate(("DEMO-A", "DEMO-B")):
        if name not in people:
            ui.registry.register(name, "Synthetic")
        try:
            ui.registry.import_recording(name, f"studio-{variant}.edf", synthetic_edf(variant), "synthetic")
        except ValueError as error:
            if str(error) != "duplicate_recording":
                raise
    _flash("record_saved")


def recording_registry(ui: UI):
    people = ui.registry.participants()
    st.caption(ui.t("privacy_note"))
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader(ui.t("register"))
        with st.form("register"):
            participant = st.text_input(ui.t("participant_id"), max_chars=32)
            cohort = st.text_input(ui.t("cohort"), max_chars=64)
            notes = st.text_area(ui.t("notes"), max_chars=2000)
            if st.form_submit_button(ui.t("create_participant"), type="primary"):
                try:
                    ui.registry.register(participant, cohort, notes)
                    _flash("participant_saved")
                except OPERATION_ERRORS as error:
                    ui.error(error)
    with b.container(border=True):
        st.subheader(ui.t("import_edf"))
        with st.form("import_recording", clear_on_submit=False):
            person = st.selectbox(ui.t("participant"), [p["id"] for p in people])
            dataset = st.selectbox(
                ui.t("dataset"), [k for k, v in DATASETS.items() if v["state"] == "manual"],
                format_func=lambda key: DATASETS[key]["label"],
            )
            upload = st.file_uploader(ui.t("edf_file"), type=["edf", "edf+"], max_upload_size=512)
            recording_notes = st.text_area(ui.t("notes"), max_chars=2000)
            if st.form_submit_button(ui.t("save_record"), type="primary", disabled=not person):
                if upload is None:
                    st.info(ui.t("select_edf_file"))
                else:
                    try:
                        upload.seek(0)
                        identifier = ui.registry.import_recording(
                            person, upload.name, upload, dataset, recording_notes,
                        )
                        st.session_state["studio_imported_recording"] = identifier
                        _flash("record_saved")
                    except OPERATION_ERRORS as error:
                        ui.error(error)
    with st.expander(ui.t("synthetic_data")):
        st.write(ui.t("synthetic_info"))
        if st.button(ui.t("synthetic_setup")):
            try:
                _load_demo(ui)
            except OPERATION_ERRORS as error:
                ui.error(error)
    if people:
        st.subheader(ui.t("participants"))
        ui.show([{"participant": p["id"], "cohort": p["cohort"], "notes": p["notes"]} for p in people])
    rec = ui.recording
    if not rec:
        return
    st.subheader(ui.t("record_details"))
    st.write(f"{ui.label(rec)} · {DATASETS[rec['dataset']]['label']} · {rec['duration']:.2f} s")
    st.caption(f"{ui.t('digest')} · {rec['digest']}")
    ui.show([{"channel": channel["label"], "channel_kind": channel["kind"],
              "fs": channel["fs"], "unit": channel["unit"] or ui.t("unknown_unit")}
             for channel in rec["channels"]])
    absent = [kind for kind in CHANNEL_KINDS if kind not in {ch["kind"] for ch in rec["channels"]} and kind != "Other"]
    st.caption(f"{ui.t('missing_kinds')} · {', '.join(ui.t(kind) for kind in absent) or '—'}")
    annotations = ui.registry.latest_annotations(rec["id"])
    with st.expander(ui.t("attach_hypnogram")):
        if annotations:
            st.caption(f"{ui.t('annotations_companion')} · {annotations['created']} · {annotations['digest']}")
        with st.form("attach_hypnogram_" + rec["id"]):
            hypnogram = st.file_uploader(ui.t("hypnogram_file"), type=["edf", "edf+"],
                                         max_upload_size=MAX_ANNOTATIONS // (1024 * 1024))
            confirmed = st.checkbox(ui.t("confirm_annotation"))
            if st.form_submit_button(ui.t("attach_hypnogram")):
                if hypnogram is None:
                    st.info(ui.t("select_hypnogram_file"))
                else:
                    try:
                        hypnogram.seek(0)
                        ui.registry.attach_annotations(rec["id"], hypnogram.name, hypnogram, confirmed=confirmed)
                        _flash("annotation_saved")
                    except OPERATION_ERRORS as error:
                        ui.error(error)
    history = ui.registry.history(rec["id"], limit=30)
    if history:
        st.subheader(ui.t("analysis_history"))
        ui.show([{"kind": ui.t(h["kind"]), "status": ui.t(h["status"]), "created": h["created"]} for h in history])
    with st.form("record_notes_" + rec["id"]):
        updated = st.text_area(ui.t("notes"), value=rec["notes"], max_chars=2000)
        if st.form_submit_button(ui.t("save_notes")):
            try:
                ui.registry.notes(rec["id"], updated)
                _flash("saved")
            except OPERATION_ERRORS as error:
                ui.error(error)
    with st.expander(ui.t("remove")):
        confirmed = st.checkbox(ui.t("remove_confirm"), key="remove_confirm_" + rec["id"])
        if st.button(ui.t("remove"), disabled=not confirmed):
            try:
                ui.registry.remove_recording(rec["id"], confirmed=confirmed)
                _flash("record_removed")
            except OPERATION_ERRORS as error:
                ui.error(error)


def main():
    from .ui_analysis import deviations_page, quality_page, sleep_page
    from .ui_lab import lab_page
    from .ui_research import analytics_page, clinical_page, report_page, settings_page

    st.set_page_config(page_title="HypnoTrust Research Studio", page_icon="🌙", layout="wide")
    st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width: 1340px; padding-top: 2rem;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {margin-bottom: .14rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color: #d7e4e6;}
</style>
""", unsafe_allow_html=True)
    path = str(default_root())
    try:
        db = registry_at(path)
        lang = db.setting("language", "en")
        records = db.recordings()
    except OPERATION_ERRORS as error:
        st.title("HypnoTrust Research Studio")
        st.error(translate("en", str(error) if isinstance(error, ValueError) else "registry_storage"))
        return
    with st.sidebar:
        st.markdown("### HypnoTrust\nResearch Studio")
        language = st.selectbox(translate(lang, "language"), ("en", "bg"),
                                index=int(lang == "bg"), format_func={"en": "English", "bg": "Български"}.get,
                                key="studio_language")
        if language != lang:
            db.set_setting("language", language)
            st.rerun()
        ui = UI(db, language, records, None)
        page = st.radio(ui.t("workspace"), PAGES, format_func=ui.t, key="studio_page")
        by_id = {r["id"]: r for r in records}
        if by_id:
            imported = st.session_state.pop("studio_imported_recording", None)
            if imported in by_id:
                st.session_state["active_recording"] = imported
            elif st.session_state.get("active_recording") not in by_id:
                st.session_state["active_recording"] = next(iter(by_id))
            picked = st.selectbox(ui.t("active_recording"), list(by_id), index=None,
                                  format_func=lambda key: ui.label(by_id[key]), key="active_recording")
        else:
            picked = None
            st.selectbox(ui.t("active_recording"), [], key="empty_active_recording", disabled=True)
        ui = UI(db, language, records, by_id.get(picked))
        st.caption(ui.t("prototype"))
    st.title(ui.t(page))
    flash = st.session_state.pop("studio_flash", None)
    if flash:
        st.success(ui.t(flash))
    if ui.recording and ui.recording["dataset"] == "synthetic" and page not in {"overview", "settings"}:
        st.caption(ui.t("synthetic_warning"))
    render = {
        "overview": overview, "registry": recording_registry, "lab": lab_page,
        "sleep": sleep_page, "quality": quality_page, "deviations": deviations_page,
        "analytics": analytics_page, "report": report_page, "clinical": clinical_page,
        "settings": settings_page,
    }
    try:
        render[page](ui)
    except OPERATION_ERRORS as error:
        ui.error(error)
