"""Overview, Participants, Recording Library, and Dataset Management UX workspaces."""

from __future__ import annotations

from collections import defaultdict
from html import escape

import streamlit as st

from hypnotrust.studio.datasets import CHANNEL_KINDS, DATASETS
from hypnotrust.studio.registry import MAX_ANNOTATIONS
from hypnotrust.studio.signal_io import synthetic_edf
from hypnotrust.studio.sleep import MODEL_RELEASE, model_status
from hypnotrust.studio.ui_common import OPERATION_ERRORS
from hypnotrust.studio.ui_datasets import dataset_page as _legacy_dataset_page
from ..scientific_integrity import analysis_coverage, coverage_rows
from .shell import WORKFLOWS, UXContext, jump_to_ux_lab, paginated_table, union_coverage_seconds
from .tokens import status_pill_html


def _flash(key: str) -> None:
    st.session_state["studio_flash"] = key
    st.rerun()


def _load_demo(ctx: UXContext) -> None:
    ui = ctx.ui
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


def _coverage_table(ctx, records, key):
    ui = ctx.ui
    rows = []
    for rec in records:
        observed = ctx.progress.get(rec["id"], {}).get("details", [])
        kinds = {row["kind"] for row in observed}
        pending = [row for row in analysis_coverage({}, rec)["details"] if row["kind"] not in kinds]
        for row in coverage_rows({"details": observed + pending}, ui.t):
            rows.append({ui.t("participant"): rec["participant"], ui.t("recording"): ui.label(rec)} | row)
    if rows:
        with st.expander(ui.t("recording_coverage")):
            paginated_table(ui, rows, key, default_page_size=15)


def overview_page(ctx: UXContext) -> None:
    ui = ctx.ui
    tk = ctx.tokens

    scope_col, cta_col = st.columns((3, 1.5), vertical_alignment="center")
    with scope_col:
        scope = st.segmented_control(
            ui.t("data_scope"),
            ("all_scope", "imported_scope", "synthetic_data"),
            default="all_scope",
            format_func=ui.t,
            key="ux_overview_scope",
        )
    with cta_col:
        if not ui.recordings:
            if st.button(ui.t("ux_load_demo_cta"), type="primary", icon=":material/science:", width="stretch"):
                _load_demo(ctx)

    records = [
        r for r in ui.recordings
        if scope in {None, "all_scope"} or (r["dataset"] == "synthetic") == (scope == "synthetic_data")
    ]
    _coverage_table(ctx, records, "ux_overview_measured")
    identifiers = {r["id"] for r in records}
    people = ui.registry.participants()
    participant_count = len(people) if scope in {None, "all_scope"} else len({r["participant"] for r in records})

    with ui.registry.connect() as db:
        history = [
            dict(row)
            for row in db.execute(
                "SELECT id,recording,kind,status,created "
                "FROM analyses ORDER BY created DESC,id"
            )
            if row["recording"] in identifiers
        ]
        review_counts = {
            r["analysis"]: r["n"]
            for r in db.execute(
                "SELECT e.analysis,COUNT(*) n FROM events e "
                "LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE event=e.id) "
                "WHERE r.status IS NULL OR r.status IN ('unreviewed','expert') GROUP BY e.analysis"
            )
        }

    latest_complete: dict[tuple[str, str], str] = {}
    intervals = {r["id"]: ctx.progress.get(r["id"], {}).get("intervals", []) for r in records}
    for entry in history:
        if entry["status"] == "complete":
            latest_complete.setdefault((entry["recording"], entry["kind"]), entry["id"])

    uncertain = quality_flags = quality_windows = 0
    with ui.registry.connect() as db:
        for (_, kind), analysis in latest_complete.items():
            if kind == "quality":
                row = db.execute(
                    "SELECT json_extract(result,'$.flag_count'),json_extract(result,'$.window_count') "
                    "FROM analyses WHERE id=?",
                    (analysis,),
                ).fetchone()
                quality_flags += row[0] or 0
                quality_windows += row[1] or 0
            elif kind == "staging":
                uncertain += db.execute(
                    "SELECT COUNT(*) FROM analyses a,json_each(a.result,'$.epochs') "
                    "WHERE a.id=? AND json_extract(value,'$.review')=1 "
                    "AND NOT EXISTS (SELECT 1 FROM events e WHERE e.analysis=a.id)",
                    (analysis,),
                ).fetchone()[0]

    completed = sum(h["status"] == "complete" for h in history)
    latest_status = {}
    for entry in history:
        latest_status.setdefault((entry["recording"], entry["kind"]), entry["status"])
    pending_workflows = sum(latest_status.get((r["id"], kind)) != "complete" for r in records for kind in WORKFLOWS)
    review_awaiting = sum(review_counts.get(i, 0) for i in latest_complete.values()) + uncertain

    avail_seconds = sum(float(r["duration"]) for r in records)
    rec_by_id = {r["id"]: r for r in records}
    analyzed_seconds = sum(
        union_coverage_seconds(spans, float(rec_by_id[rid]["duration"]))
        for rid, spans in intervals.items()
        if rid in rec_by_id
    )
    coverage_pct = (100.0 * analyzed_seconds / avail_seconds) if avail_seconds > 0 else 0.0

    # Compact high-density KPI strip
    kpis = [
        (ui.t("participants"), str(participant_count), ui.t("participants_local")),
        (ui.t("recordings"), str(len(records)), ui.t("recordings_local")),
        (ui.t("ux_avail_hours"), f"{avail_seconds / 3600:.2f} h", f"{avail_seconds:.0f} s"),
        (ui.t("ux_actual_coverage"), f"{analyzed_seconds / 3600:.2f} h", f"{coverage_pct:.1f}%"),
        (ui.t("completed"), f"{completed} / {completed + pending_workflows}", f"{ui.t('ux_pending_workflows')}: {pending_workflows}"),
        (ui.t("ux_findings_awaiting"), str(review_awaiting), f"{ui.t('flag_count')}: {quality_flags}"),
    ]
    cards_html = "".join(
        f'<div class="ht-kpi-card">'
        f'<div class="ht-kpi-label">{escape(lbl)}</div>'
        f'<div class="ht-kpi-value">{escape(val)}</div>'
        f'<div class="ht-kpi-sub">{escape(sub)}</div>'
        f'</div>'
        for lbl, val, sub in kpis
    )
    st.markdown(f'<div class="ht-kpi-grid">{cards_html}</div>', unsafe_allow_html=True)

    # Dataset composition & System readiness
    left_col, right_col = st.columns((2.1, 1.1), gap="small")

    with left_col:
        st.subheader(ui.t("ux_dataset_composition"))
        by_ds: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            by_ds[r["dataset"]].append(r)
        comp_rows = []
        for ds_key, ds_recs in sorted(by_ds.items()):
            ds_dur = sum(float(x["duration"]) for x in ds_recs)
            ds_cov = sum(
                union_coverage_seconds(intervals.get(x["id"], []), float(x["duration"]))
                for x in ds_recs
            )
            ds_pending = sum(ctx.progress.get(x["id"], {}).get("pending", 0) for x in ds_recs)
            comp_rows.append({
                ui.t("dataset"): ui.dataset(ds_key),
                ui.t("source"): ui.t("ux_synthetic_demo") if ds_key == "synthetic" else ui.t("ux_real_research"),
                ui.t("recordings"): len(ds_recs),
                ui.t("duration_hours"): round(ds_dur / 3600.0, 2),
                ui.t("ux_coverage"): f"{(100.0 * ds_cov / ds_dur):.1f}%" if ds_dur > 0 else "0.0%",
                ui.t("reviews_pending"): ds_pending,
            })
        if comp_rows:
            paginated_table(ui, comp_rows, "ux_overview_comp")
        else:
            st.info(ui.t("empty_records"))

        st.subheader(ui.t("recent"))
        if history:
            by_id = {r["id"]: ui.label(r) for r in records}
            act_rows = [
                {
                    ui.t("recording"): by_id[h["recording"]],
                    ui.t("kind"): ui.t(h["kind"]),
                    ui.t("status"): ui.t(h["status"]),
                    ui.t("created"): h["created"][:19].replace("T", " "),
                }
                for h in history[:60]
            ]
            paginated_table(ui, act_rows, "ux_overview_activity", default_page_size=15)
        else:
            st.caption(ui.t("empty_history"))

    with right_col:
        with st.container(border=True):
            st.subheader(ui.t("model"))
            m_stat = model_status()
            m_tone = "ok" if m_stat == "model_available" else "warn"
            st.markdown(
                f"{MODEL_RELEASE} &nbsp; {status_pill_html(ui.t(m_stat), m_tone, tk)}",
                unsafe_allow_html=True,
            )
            st.subheader(ui.t("quality_status"))
            scanned = sum((r["id"], "quality") in latest_complete for r in records)
            st.write(f"**{scanned} / {len(records)}** · {ui.t('flag_count')}: `{quality_flags}` · {ui.t('window_count')}: `{quality_windows}`")
            ch_kinds = sorted({ui.t(c["kind"]) for r in records for c in r["channels"]})
            st.caption(f"{ui.t('channels')}: {', '.join(ch_kinds) if ch_kinds else '—'}")

        with st.container(border=True):
            st.subheader(ui.t("ux_research_limitations"))
            st.caption(ui.t("ux_limit_banner"))
            st.caption(ui.t("overview_scope"))


def _filters(ui: UXContext, key: str) -> tuple[str, str | None, str | None]:
    a, b, c = st.columns((2.2, 1, 1))
    query = a.text_input(ui.t("search_registry"), key=f"{key}_search").strip().casefold()
    datasets = sorted({rec["dataset"] for rec in ui.ui.recordings})
    cohorts = sorted({rec["cohort"] for rec in ui.ui.recordings} | {""})
    dataset = b.selectbox(
        ui.t("dataset"),
        [None, *datasets],
        format_func=lambda v: ui.t("all_options") if v is None else ui.ui.dataset(v),
        key=f"{key}_dataset",
    )
    cohort = c.selectbox(
        ui.t("cohort_filter_registry"),
        [None, *cohorts],
        format_func=lambda v: ui.t("all_options") if v is None else ui.ui.cohort(v),
        key=f"{key}_cohort",
    )
    return query, dataset, cohort


def _matches(query: str, *fields) -> bool:
    if not query:
        return True
    text = " ".join(str(v).casefold() for v in fields)
    return all(token in text for token in query.split())


def _checked(status: dict) -> int:
    return sum(v == "complete" for v in status.get("kinds", {}).values())


def participants_page(ctx: UXContext) -> None:
    ui = ctx.ui
    st.caption(ui.t("privacy_note"))
    with st.expander(ui.t("register"), expanded=not ui.recordings):
        with st.form("ux_register"):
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

    query, dataset, cohort = _filters(ctx, "people")
    registered = ui.registry.participants()
    by_person = defaultdict(list)
    for rec in ui.recordings:
        by_person[rec["participant"]].append(rec)

    rows = []
    for person in registered:
        records = by_person.get(person["id"], [])
        ds_list = sorted({r["dataset"] for r in records})
        names = ", ".join(ui.dataset(k) for k in ds_list)
        channels = ", ".join(sorted({ch["kind"] for row in records for ch in row["channels"]}))
        cohort_name = ui.cohort(person["cohort"], "synthetic" if ds_list == ["synthetic"] else None)
        if (
            (dataset is not None and dataset not in ds_list)
            or (cohort is not None and cohort != person["cohort"])
            or not _matches(
                query, person["id"], names, channels, cohort_name,
                *(ch["label"] for row in records for ch in row["channels"]),
            )
        ):
            continue
        states = [ctx.progress.get(r["id"], {}) for r in records]
        rows.append({
            ui.t("participant"): person["id"],
            ui.t("cohort"): cohort_name,
            ui.t("dataset"): names or "—",
            ui.t("recordings"): len(records),
            ui.t("duration_hours"): round(sum(r["duration"] for r in records) / 3600, 2),
            ui.t("channels"): channels or "—",
            ui.t("analysis_state"): sum(_checked(s) for s in states),
            ui.t("quality_state"): f"{sum(s.get('kinds', {}).get('quality') == 'complete' for s in states)}/{len(records)}",
            ui.t("reviews_pending"): sum(s.get("pending", 0) for s in states),
        })

    st.caption(f"{len(rows)} / {len(registered)} · {ui.t('participants_local')}")
    if not rows:
        st.info(ui.t("none_found"))
        return
    paginated_table(ui, rows, "ux_participants_tbl", default_page_size=25)
    selected_ids = {row[ui.t("participant")] for row in rows}
    _coverage_table(ctx, [r for r in ui.recordings if r["participant"] in selected_ids], "ux_people_measured")
    with st.expander(ui.t("notes")):
        note_rows = [
            {ui.t("participant"): p["id"], ui.t("notes"): p["notes"] or "—"}
            for p in registered if p["id"] in selected_ids
        ]
        paginated_table(ui, note_rows, "ux_participants_notes", default_page_size=15)


def recording_library_page(ctx: UXContext) -> None:
    ui = ctx.ui
    query, dataset, cohort = _filters(ctx, "library")
    annot_digests = ui.registry.annotation_digests()

    records = [
        rec for rec in ui.recordings
        if (dataset is None or rec["dataset"] == dataset)
        and (cohort is None or rec["cohort"] == cohort)
        and _matches(
            query, ui.label(rec), ui.dataset(rec["dataset"]),
            ui.cohort(rec["cohort"], rec["dataset"]),
            *(ch["label"] for ch in rec["channels"]),
            *(ch["kind"] for ch in rec["channels"]),
        )
    ]

    rows = []
    for rec in records:
        status = ctx.progress.get(rec["id"], {})
        checked = _checked(status)
        q_state = status.get("kinds", {}).get("quality", "pending")
        pending = status.get("pending", 0)
        has_ann = rec["id"] in annot_digests
        rows.append({
            ui.t("participant"): rec["participant"],
            ui.t("ux_night_info"): rec.get("night") or "—",
            ui.t("recording"): rec["id"][:8],
            ui.t("dataset"): ui.dataset(rec["dataset"]),
            ui.t("cohort"): ui.cohort(rec["cohort"], rec["dataset"]),
            ui.t("duration"): f"{rec['duration']:.0f} s ({rec['duration']/3600:.2f} h)",
            ui.t("channels"): ", ".join(sorted({ch["kind"] for ch in rec["channels"]})),
            ui.t("ux_annotations_avail"): ui.t("available") if has_ann else ui.t("pending"),
            ui.t("ux_import_status"): ui.t("imported"),
            ui.t("analysis_state"): f"{checked}/{len(WORKFLOWS)} ({ui.t(q_state)})",
            ui.t("ux_review_progress"): ui.t("ux_pending_reviews", count=pending) if pending else ui.t("complete"),
        })

    st.caption(f"{len(rows)} / {len(ui.recordings)} · {ui.t('recordings_local')}")
    if records:
        sel_ev, page_rows = paginated_table(
            ui, rows, "ux_library_tbl", default_page_size=25, selection_mode="single-row",
        )
        sel_idx = sel_ev.selection.rows[0] if sel_ev and sel_ev.selection.rows else None
        by_id = {r["id"]: r for r in records}
        default_idx = next((i for i, r in enumerate(records) if ui.recording and ui.recording["id"] == r["id"]), 0)
        if sel_idx is not None:
            # Map page row back to records index
            chosen_short = page_rows[sel_idx][ui.t("recording")]
            default_idx = next((i for i, r in enumerate(records) if r["id"][:8] == chosen_short), default_idx)

        a, b, c = st.columns((3.2, 1.0, 1.2), vertical_alignment="bottom")
        selected = a.selectbox(
            ui.t("library_selection"),
            list(by_id),
            format_func=lambda identifier: ui.label(by_id[identifier]),
            index=default_idx,
            key="ux_library_record",
        )
        if selected:
            b.button(
                ui.t("activate_record"),
                on_click=lambda sid=selected: st.session_state.__setitem__("active_recording", sid),
                width="stretch",
                key="ux_lib_activate",
            )
            c.button(
                ui.t("open_lab"),
                on_click=jump_to_ux_lab,
                args=(by_id[selected], 0.0, min(30.0, by_id[selected]["duration"]), None),
                type="primary",
                width="stretch",
                key="ux_lib_open_lab",
            )
    else:
        st.info(ui.t("none_found"))

    # Import & Demo controls
    people = ui.registry.participants()
    c_imp, c_syn = st.columns(2)
    with c_imp:
        with st.expander(ui.t("import_edf"), expanded=not ui.recordings):
            if not people:
                st.info(ui.t("create_first_participant"))
            with st.form("ux_import_recording", clear_on_submit=False):
                a, b = st.columns(2)
                person = a.selectbox(ui.t("participant"), [p["id"] for p in people])
                ds = b.selectbox(
                    ui.t("dataset"),
                    [k for k, v in DATASETS.items() if v["state"] == "manual"],
                    format_func=ui.dataset,
                )
                upload = st.file_uploader(ui.t("edf_file"), type=["edf", "edf+"], max_upload_size=512)
                recording_notes = st.text_area(ui.t("notes"), max_chars=2000)
                if st.form_submit_button(ui.t("save_record"), type="primary", disabled=not person):
                    if upload is None:
                        st.info(ui.t("select_edf_file"))
                    else:
                        try:
                            upload.seek(0)
                            identifier = ui.registry.import_recording(person, upload.name, upload, ds, recording_notes)
                            st.session_state["studio_imported_recording"] = identifier
                            _flash("record_saved")
                        except OPERATION_ERRORS as error:
                            ui.error(error)
    with c_syn:
        with st.expander(ui.t("synthetic_data"), expanded=not ui.recordings):
            st.write(ui.t("synthetic_info"))
            if st.button(ui.t("synthetic_setup"), key="ux_load_demo_btn", icon=":material/science:", width="stretch"):
                try:
                    _load_demo(ctx)
                except OPERATION_ERRORS as error:
                    ui.error(error)

    _coverage_table(ctx, records, "ux_library_measured")
    if ui.recording:
        with st.expander(ui.t("record_details"), expanded=False):
            _record_details(ui, ui.recording)


def _record_details(ui, rec: dict) -> None:
    st.write(f"**{ui.label(rec)}** · {ui.dataset(rec['dataset'])} · `{rec['duration']:.2f} s`")
    st.caption(f"{ui.t('digest')}: `{rec['digest']}`")
    ch_rows = [
        {
            ui.t("channel"): ch["label"],
            ui.t("channel_kind"): ch["kind"],
            ui.t("fs"): ch["fs"],
            ui.t("unit"): ch["unit"] or ui.t("unknown_unit"),
        }
        for ch in rec["channels"]
    ]
    paginated_table(ui, ch_rows, f"ux_rec_ch_{rec['id']}", default_page_size=15)
    absent = [k for k in CHANNEL_KINDS if k not in {ch["kind"] for ch in rec["channels"]} and k != "Other"]
    st.caption(f"{ui.t('missing_kinds')}: {', '.join(ui.t(k) for k in absent) or '—'}")
    annotations = ui.registry.latest_annotations(rec["id"])
    if annotations:
        st.caption(f"{ui.t('annotations_companion')}: {annotations['created']} · `{annotations['digest'][:16]}…`")
    with st.form("ux_attach_hypnogram_" + rec["id"]):
        hypnogram = st.file_uploader(
            ui.t("hypnogram_file"), type=["edf", "edf+"], max_upload_size=MAX_ANNOTATIONS // (1024 * 1024)
        )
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
        hist_rows = [{ui.t("kind"): ui.t(h["kind"]), ui.t("status"): ui.t(h["status"]), ui.t("created"): h["created"]} for h in history]
        paginated_table(ui, hist_rows, f"ux_rec_hist_{rec['id']}", default_page_size=15)
    with st.form("ux_record_notes_" + rec["id"]):
        updated = st.text_area(ui.t("notes"), value=rec["notes"], max_chars=2000)
        if st.form_submit_button(ui.t("save_notes")):
            try:
                ui.registry.notes(rec["id"], updated)
                _flash("saved")
            except OPERATION_ERRORS as error:
                ui.error(error)
    confirmed_rm = st.checkbox(ui.t("remove_confirm"), key="ux_remove_confirm_" + rec["id"])
    if st.button(ui.t("remove"), disabled=not confirmed_rm, key="ux_remove_btn_" + rec["id"]):
        try:
            ui.registry.remove_recording(rec["id"], confirmed=confirmed_rm)
            _flash("record_removed")
        except OPERATION_ERRORS as error:
            ui.error(error)


def datasets_page(ctx: UXContext) -> None:
    _coverage_table(ctx, ctx.ui.recordings, "ux_datasets_measured")
    _legacy_dataset_page(ctx.ui)
