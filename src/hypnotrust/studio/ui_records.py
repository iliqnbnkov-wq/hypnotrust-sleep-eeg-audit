"""Searchable participant and recording workspaces."""

from __future__ import annotations

from collections import defaultdict

import streamlit as st

from .datasets import CHANNEL_KINDS, DATASETS
from .registry import MAX_ANNOTATIONS
from .signal_io import synthetic_edf
from .ui_common import OPERATION_ERRORS, UI, jump_to_lab


def _flash(key: str):
    st.session_state["studio_flash"] = key
    st.rerun()


def _register(ui: UI):
    with st.expander(ui.t("register"), expanded=not ui.recordings):
        with st.form("register"):
            a, b = st.columns(2)
            participant = a.text_input(ui.t("participant_id"), max_chars=32)
            cohort = b.text_input(ui.t("cohort"), max_chars=64)
            notes = st.text_area(ui.t("notes"), max_chars=2000)
            if st.form_submit_button(ui.t("create_participant"), type="primary"):
                try:
                    ui.registry.register(participant, cohort, notes)
                    _flash("participant_saved")
                except OPERATION_ERRORS as error:
                    ui.error(error)


def _filters(ui: UI, key: str):
    a, b, c = st.columns((2, 1, 1))
    query = a.text_input(ui.t("search_registry"), key=f"{key}_search").strip().casefold()
    datasets = sorted({rec["dataset"] for rec in ui.recordings})
    cohorts = sorted({rec["cohort"] for rec in ui.recordings} | {""})
    dataset = b.selectbox(ui.t("dataset"), [None, *datasets],
                          format_func=lambda value: ui.t("all_options") if value is None else ui.dataset(value),
                          key=f"{key}_dataset")
    cohort = c.selectbox(ui.t("cohort_filter_registry"), [None, *cohorts],
                         format_func=lambda value: ui.t("all_options") if value is None else ui.cohort(value),
                         key=f"{key}_cohort")
    return query, dataset, cohort


def _matches(query: str, *fields) -> bool:
    text = " ".join(str(value).casefold() for value in fields)
    return all(token in text for token in query.split())


def _checked(status: dict) -> int:
    return sum(value == "complete" for value in status.get("kinds", {}).values())


def participants_page(ui: UI):
    st.caption(ui.t("privacy_note"))
    _register(ui)
    query, dataset, cohort = _filters(ui, "people")
    registered = ui.registry.participants()
    by_person = defaultdict(list)
    for rec in ui.recordings:
        by_person[rec["participant"]].append(rec)
    progress = ui.registry.progress()
    rows = []
    for person in registered:
        records = by_person.get(person["id"], [])
        datasets = sorted({r["dataset"] for r in records})
        names = ", ".join(ui.dataset(key) for key in datasets)
        channels = ", ".join(sorted({ch["kind"] for row in records for ch in row["channels"]}))
        cohort_name = ui.cohort(person["cohort"], "synthetic" if datasets == ["synthetic"] else None)
        if ((dataset is not None and dataset not in datasets) or (cohort is not None and cohort != person["cohort"])
                or not _matches(query, person["id"], names, channels, cohort_name,
                                *(ch["label"] for row in records for ch in row["channels"]))):
            continue
        states = [progress.get(r["id"], {}) for r in records]
        rows.append({"participant": person["id"], "cohort": cohort_name, "dataset": names or "—",
                     "recordings": len(records), "duration_hours": round(sum(r["duration"] for r in records) / 3600, 2),
                     "channels": channels or "—", "analysis_state": sum(_checked(state) for state in states),
                     "quality_state": f"{sum(state.get('kinds', {}).get('quality') == 'complete' for state in states)}/{len(records)}",
                     "reviews_pending": sum(state.get("pending", 0) for state in states)})
    st.caption(f"{len(rows)} / {len(registered)} · {ui.t('participants_local')}")
    if not rows:
        st.info(ui.t("none_found"))
        return
    ui.show(rows)
    with st.expander(ui.t("notes")):
        selected = {row["participant"] for row in rows}
        ui.show([{"participant": person["id"], "notes": person["notes"]}
                 for person in registered if person["id"] in selected])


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


def _manual_import(ui: UI):
    people = ui.registry.participants()
    with st.expander(ui.t("import_edf"), expanded=not ui.recordings):
        if not people:
            st.info(ui.t("create_first_participant"))
        with st.form("import_recording", clear_on_submit=False):
            a, b = st.columns(2)
            person = a.selectbox(ui.t("participant"), [p["id"] for p in people])
            dataset = b.selectbox(ui.t("dataset"), [k for k, v in DATASETS.items() if v["state"] == "manual"],
                                  format_func=ui.dataset)
            upload = st.file_uploader(ui.t("edf_file"), type=["edf", "edf+"], max_upload_size=512)
            recording_notes = st.text_area(ui.t("notes"), max_chars=2000)
            if st.form_submit_button(ui.t("save_record"), type="primary", disabled=not person):
                if upload is None:
                    st.info(ui.t("select_edf_file"))
                else:
                    try:
                        upload.seek(0)
                        identifier = ui.registry.import_recording(person, upload.name, upload, dataset, recording_notes)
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


def _set_active(identifier: str):
    st.session_state["active_recording"] = identifier


def recording_library(ui: UI):
    query, dataset, cohort = _filters(ui, "library")
    progress = ui.registry.progress()
    records = [
        rec for rec in ui.recordings if (dataset is None or rec["dataset"] == dataset)
        and (cohort is None or rec["cohort"] == cohort)
        and _matches(query, ui.label(rec), ui.dataset(rec["dataset"]), ui.cohort(rec["cohort"], rec["dataset"]),
                     *(ch["label"] for ch in rec["channels"]), *(ch["kind"] for ch in rec["channels"]))
    ]
    rows = []
    for rec in records:
        status = progress.get(rec["id"], {})
        rows.append({"recording": ui.label(rec), "dataset": ui.dataset(rec["dataset"]),
                     "cohort": ui.cohort(rec["cohort"], rec["dataset"]), "duration": round(rec["duration"]),
                     "channels": ", ".join(sorted({ch["kind"] for ch in rec["channels"]})),
                     "analysis_state": _checked(status),
                     "quality_state": ui.t(status.get("kinds", {}).get("quality", "pending")),
                     "reviews_pending": status.get("pending", 0)})
    st.caption(f"{len(rows)} / {len(ui.recordings)} · {ui.t('recordings_local')}")
    if records:
        ui.show(rows)
        by_id = {r["id"]: r for r in records}
        a, b, c = st.columns((3, 1, 1), vertical_alignment="bottom")
        selected = a.selectbox(ui.t("library_selection"), list(by_id),
                               format_func=lambda identifier: ui.label(by_id[identifier]),
                               index=next((i for i, r in enumerate(records)
                                           if ui.recording and ui.recording["id"] == r["id"]), 0),
                               key="library_record")
        if selected:
            b.button(ui.t("activate_record"), on_click=_set_active, args=(selected,))
            c.button(ui.t("open_lab"), on_click=jump_to_lab, args=(by_id[selected], 0, 30, None),
                     key="library_open_lab")
    else:
        st.info(ui.t("none_found"))
    _manual_import(ui)
    if ui.recording:
        with st.expander(ui.t("record_details")):
            _record_details(ui, ui.recording)


def _record_details(ui: UI, rec: dict):
    st.write(f"{ui.label(rec)} · {ui.dataset(rec['dataset'])} · {rec['duration']:.2f} s")
    st.caption(f"{ui.t('digest')} · {rec['digest']}")
    ui.show([{"channel": channel["label"], "channel_kind": channel["kind"],
              "fs": channel["fs"], "unit": channel["unit"] or ui.t("unknown_unit")}
             for channel in rec["channels"]])
    absent = [kind for kind in CHANNEL_KINDS if kind not in {ch["kind"] for ch in rec["channels"]} and kind != "Other"]
    st.caption(f"{ui.t('missing_kinds')} · {', '.join(ui.t(kind) for kind in absent) or '—'}")
    annotations = ui.registry.latest_annotations(rec["id"])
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
    confirmed = st.checkbox(ui.t("remove_confirm"), key="remove_confirm_" + rec["id"])
    if st.button(ui.t("remove"), disabled=not confirmed):
        try:
            ui.registry.remove_recording(rec["id"], confirmed=confirmed)
            _flash("record_removed")
        except OPERATION_ERRORS as error:
            ui.error(error)
