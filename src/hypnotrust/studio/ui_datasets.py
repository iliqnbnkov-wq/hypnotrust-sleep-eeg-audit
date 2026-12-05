"""Cohort inventory and explicit batch operations."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys

import streamlit as st

from .development import batch_analyze, import_development, inventory
from .full_night import NightJobs
from .sleep_edf import RELEASE_URL, SUBSETS, VERSION, default_cache, default_source, download_development
from .ui_common import OPERATION_ERRORS, UI


def _result_table(ui: UI, rows: list[dict]):
    fields = ("file", "participant", "night", "kind", "status", "recording_status", "annotation_status")
    labels = {"status", "recording_status", "annotation_status", "kind"}
    display = [
        row | {"status": "saved"} if "kind" in row and row.get("status") == "complete" else row
        for row in rows
    ]
    ui.show([{key: ui.t(row[key]) if key in labels else row[key] for key in fields if key in row} for row in display])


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


def _start_worker(ui: UI):
    repo = Path(__file__).resolve().parents[3]
    env = os.environ.copy() | {"PYTHONPATH": os.pathsep.join(map(str, (repo, repo / "src"))),
                              "PYTHONIOENCODING": "utf-8"}
    log = ui.registry.root / "night-worker.log"
    if log.is_symlink():
        raise ValueError("registry_storage")
    with log.open("ab") as output:
        subprocess.Popen([sys.executable, "-B", "-m", "hypnotrust.studio.full_night",
                          "--root", str(ui.registry.root), "work"],
                         cwd=repo, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                         start_new_session=os.name != "nt")


@st.fragment(run_every=4)
def _full_night_status(ui: UI, jobs: NightJobs):
    rows = jobs.status()
    if not rows:
        return
    ui.show([{"participant": job["participant"], "night": job["night"], "status": ui.t(job["state"]),
              "start": job["config"]["start"], "end": job["config"]["end"],
              "analyzed_h": round(job["analyzed_seconds"] / 3600, 3),
              "recording_coverage": round(100 * job["coverage"], 2),
              "interval_progress": round(100 * job["interval_progress"], 2),
              "elapsed_processing": round(job["elapsed"], 1),
              "error": ui.t(job["error"]) if job["error"] else "",
              "missing_information": ", ".join(ui.t(e) for e in job["summary"].get("problems", {}).values())}
             for job in rows])
    actionable = {job["id"]: job for job in rows if job["state"] not in {"complete", "partial"}}
    if actionable:
        identifier = st.selectbox(ui.t("night_job"), list(actionable), key="night_job_selected",
                                 format_func=lambda key: f"{actionable[key]['participant']} · "
                                 f"{ui.t('night')} {actionable[key]['night']} · {key[:8]}")
        job = actionable[identifier]
        a, b = st.columns(2)
        if a.button(ui.t("cancel_analysis"), disabled=job["state"] not in {"pending", "running", "interrupted"}
                    or bool(job["cancellation"])):
            jobs.cancel(identifier)
            st.rerun()
        if b.button(ui.t("resume_analysis")):
            jobs.resume(identifier)
            _start_worker(ui)
            st.rerun()


def _full_night_controls(ui: UI, eligible: dict):
    with st.expander(ui.t("full_night"), expanded=True):
        st.caption(ui.t("full_night_scope"))
        rows = [rec for rec in ui.recordings if rec["id"] in eligible]
        by_id = {rec["id"]: rec for rec in rows}
        selected = st.multiselect(ui.t("batch_records"), list(by_id), default=list(by_id),
                                  format_func=lambda key: ui.label(by_id[key], compact=True), key="night_records")
        interval = st.checkbox(ui.t("custom_interval"))
        start, end = 0.0, None
        if interval:
            a, b = st.columns(2)
            start = a.number_input(ui.t("start"), min_value=0.0, step=30.0, key="night_start")
            end = b.number_input(ui.t("end"), min_value=0.0, value=300.0, step=30.0, key="night_end")
        jobs = NightJobs(ui.registry)
        if st.button(ui.t("enqueue_analysis"), type="primary", disabled=not selected):
            scheduled = 0
            for key in selected:
                try:
                    jobs.enqueue(by_id[key], start=start, end=end)
                    scheduled += 1
                except OPERATION_ERRORS as error:
                    st.caption(ui.label(by_id[key]))
                    ui.error(error)
            if scheduled:
                _start_worker(ui)
        _full_night_status(ui, jobs)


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
    inventory_rows = [{
        "participant": row["participant"], "night": row["night"], "cohort": ui.cohort(row["cohort"]),
        "psg": row["psg"], "local_psg": row["local_psg"], "local_hypnogram": row["local_hypnogram"],
        "stored": row["stored"], "verified_hypnogram": row["verified_hypnogram"],
        "quality_state": ui.t(row["quality"]), "quality_coverage": row["quality_coverage"],
        "staging": ui.t(row["staging"]), "staging_coverage": row["staging_coverage"],
        "reviews_pending": row["reviews_pending"],
    } for row in rows]
    st.dataframe(
        inventory_rows,
        column_config={key: st.column_config.NumberColumn(ui.t(key), format="percent")
                       if key in ("quality_coverage", "staging_coverage") else ui.t(key)
                       for key in inventory_rows[0]},
        hide_index=True,
        width="stretch",
    )
    _batch_controls(ui, rows)
    _catalog(ui)


def _batch_controls(ui: UI, rows: list[dict]):
    eligible = {row["recording"]: row for row in rows if row["stored"]}
    _full_night_controls(ui, eligible)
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
