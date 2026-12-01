"""Cohort inventory and explicit batch operations."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .development import batch_analyze, import_development, inventory
from .sleep_edf import RELEASE_URL, SUBSETS, VERSION, default_cache, default_source, download_development
from .ui_common import OPERATION_ERRORS, UI


def _result_table(ui: UI, rows: list[dict]):
    fields = ("file", "participant", "night", "kind", "status", "recording_status", "annotation_status")
    labels = {"status", "recording_status", "annotation_status", "kind"}
    ui.show([{key: ui.t(row[key]) if key in labels else row[key] for key in fields if key in row} for row in rows])


def _notify(ui: UI, total: int):
    bar = st.progress(0.0, text=ui.t("processing"))
    count = 0

    def step(_):
        nonlocal count
        count += 1
        bar.progress(min(1.0, count / max(1, total)), text=ui.t("processing"))

    return bar, step


def _catalog(ui: UI):
    with st.expander(ui.t("catalog_scope")):
        st.write(f"Sleep-EDF Expanded {VERSION}")
        ui.show([{"subset": name, "participants": participants, "recordings": recordings}
                 for name, participants, recordings in SUBSETS])
        st.link_button("PhysioNet", RELEASE_URL)
        st.caption(ui.t("cohort_policy"))


def dataset_page(ui: UI):
    st.caption(ui.t("allowed_scope"))
    a, b = st.columns((2, 1))
    path = a.text_input(ui.t("source_directory"), key="development_directory").strip()
    b.caption(ui.t("source_hint"))
    cache = default_cache()
    roots = [*([Path(path).expanduser()] if path else []), default_source(), cache]
    rows = inventory(ui.registry, roots, ui.recordings)
    metrics = [
        ("available_participants", len({row["participant"] for row in rows if row["local_psg"]})),
        ("available_psg", sum(row["local_psg"] for row in rows)),
        ("imported_participants", len({row["participant"] for row in rows if row["stored"]})),
        ("imported_psg", sum(row["stored"] for row in rows)),
        ("missing_psg", sum(not row["local_psg"] and not row["stored"] for row in rows)),
        ("managed_storage", f"{sum(row['bytes'] for row in rows) / 1024**3:.2f} GiB"),
    ]
    with st.container(key="overview_metrics"):
        for cell, (key, value) in zip(st.columns(len(metrics)), metrics):
            cell.metric(ui.t(key), value)
    a, b = st.columns(2)
    if a.button(ui.t("import_development"), type="primary"):
        bar, step = _notify(ui, len(rows))
        try:
            st.session_state["dataset_import_result"] = import_development(ui.registry, roots, progress=step)
            st.rerun()
        except OPERATION_ERRORS as error:
            ui.error(error)
        finally:
            bar.empty()
    if b.button(ui.t("download_development")):
        bar, step = _notify(ui, len(rows) * 2)
        try:
            st.session_state["dataset_download_result"] = download_development(roots, cache, progress=step)
            st.rerun()
        except OPERATION_ERRORS as error:
            ui.error(error)
        finally:
            bar.empty()
    for name in ("dataset_import_result", "dataset_download_result"):
        if result := st.session_state.pop(name, None):
            with st.expander(ui.t("batch_complete", count=len(result)), expanded=True):
                _result_table(ui, result)

    st.subheader(ui.t("inventory_data"))
    ui.show([{
        "participant": row["participant"], "night": row["night"], "cohort": ui.cohort(row["cohort"]),
        "psg": row["psg"], "local_psg": row["local_psg"], "local_hypnogram": row["local_hypnogram"],
        "stored": row["stored"], "verified_hypnogram": row["verified_hypnogram"],
        "quality_state": ui.t(row["quality"]), "staging": ui.t(row["staging"]),
        "reviews_pending": row["reviews_pending"],
    } for row in rows])
    _batch_controls(ui, rows)
    _catalog(ui)


def _batch_controls(ui: UI, rows: list[dict]):
    eligible = {row["recording"]: row for row in rows if row["stored"]}
    with st.expander(ui.t("batch_analysis")):
        a, b = st.columns(2)
        kind = a.selectbox(ui.t("batch_kind"), ("quality", "staging"), format_func=ui.t)
        width = b.number_input(ui.t("batch_seconds"), min_value=5, max_value=7200, value=300,
                               step=60, disabled=kind != "quality")
        selected = st.multiselect(
            ui.t("batch_records"), list(eligible),
            format_func=lambda key: f"{eligible[key]['participant']} · {ui.t('night')} {eligible[key]['night']}",
        )
        if st.button(ui.t("run_batch"), disabled=not selected):
            bar, step = _notify(ui, len(selected))
            try:
                st.session_state["dataset_analysis_result"] = batch_analyze(
                    ui.registry, kind, seconds=width, record_ids=set(selected), progress=step,
                )
                st.rerun()
            except OPERATION_ERRORS as error:
                ui.error(error)
            finally:
                bar.empty()
        if result := st.session_state.pop("dataset_analysis_result", None):
            _result_table(ui, result)
