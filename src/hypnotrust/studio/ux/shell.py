"""Persistent biomedical workstation shell: sidebar, top workspace bar, evidence panel, and status bar."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from typing import Any

import pandas as pd
import streamlit as st

from hypnotrust.studio.findings import explanation
from hypnotrust.studio.registry import REVIEW_STATES, Registry
from hypnotrust.studio.ui_common import UI
from .i18n import UX_MESSAGES, ux_translate
from .integration import RegistryReview
from .timeline import focus_interval, recording_window
from .tokens import WorkstationTokens, active_theme_mode, get_tokens, status_pill_html

NAVIGATION: dict[str, tuple[str, ...]] = {
    "research": ("overview", "participants", "registry", "datasets", "analytics", "biomarkers"),
    "signal": ("lab", "signal_map", "sleep", "night_overview", "breathing", "transitions"),
    "review": ("findings", "quality", "deviations", "reliability"),
    "report": ("report", "settings", "docs"),
}
MODE_FOR_PAGE = {route: mode for mode, routes in NAVIGATION.items() for route in routes}

NAV_ICONS: dict[str, str] = {
    "overview": ":material/space_dashboard:",
    "participants": ":material/group:",
    "registry": ":material/folder_managed:",
    "datasets": ":material/database:",
    "lab": ":material/ecg_heart:",
    "sleep": ":material/bedtime:",
    "night_overview": ":material/nights_stay:",
    "signal_map": ":material/psychology:",
    "quality": ":material/verified:",
    "deviations": ":material/troubleshoot:",
    "findings": ":material/fact_check:",
    "reliability": ":material/query_stats:",
    "analytics": ":material/analytics:",
    "transitions": ":material/compare_arrows:",
    "breathing": ":material/pulmonology:",
    "biomarkers": ":material/neurology:",
    "report": ":material/description:",
    "settings": ":material/tune:",
    "docs": ":material/menu_book:",
}

RECORDING_PAGES = {
    "registry", "lab", "signal_map", "sleep", "night_overview", "quality", "deviations",
    "findings", "report", "breathing", "biomarkers",
}
EVIDENCE_PAGES = {"lab", "sleep", "quality", "deviations", "findings", "breathing"}
WORKFLOWS = ("spectral", "staging", "quality", "deviations")


class UXUI(UI):
    """UI adapter overriding translate() with extended biomedical workstation vocabulary."""

    def t(self, key: str, **values) -> str:
        return ux_translate(self.language, key, **values)

    def error(self, error: Exception) -> None:
        if isinstance(error, ValueError) and str(error) in UX_MESSAGES:
            st.error(self.t(str(error)))
        else:
            super().error(error)


@dataclass
class UXContext:
    ui: UXUI
    tokens: WorkstationTokens
    page: str
    progress: dict[str, dict]
    coverage_pct: float | None
    has_annotations: bool

    def t(self, key: str, **values) -> str:
        return self.ui.t(key, **values)


def union_coverage_seconds(intervals: list[tuple[float, float]], duration: float) -> float:
    current_end = 0.0
    total = 0.0
    for start, end in sorted(intervals):
        clipped = min(float(end), duration)
        if clipped > current_end and clipped > start:
            total += clipped - max(float(start), current_end)
            current_end = clipped
    return total


def recording_coverage_pct(db: Registry, rec: dict) -> float:
    """Compute actual analyzed time union % from completed analyses without modifying backend."""
    if not rec or rec.get("duration", 0) <= 0:
        return 0.0
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT kind, settings, result FROM analyses WHERE recording=? AND status='complete' "
            "AND kind IN ('spectral', 'quality', 'staging')",
            (rec["id"],),
        ).fetchall()
    intervals: list[tuple[float, float]] = []
    for row in rows:
        kind = row["kind"]
        if kind == "staging":
            res = json.loads(row["result"])
            epochs = res.get("epochs", [])
            if epochs:
                intervals.append((float(epochs[0]["start"]), float(epochs[-1]["start"]) + 30.0))
        elif kind == "quality":
            res = json.loads(row["result"])
            s, e = res.get("scan_start"), res.get("scan_end")
            if s is not None and e is not None and e > s:
                intervals.append((float(s), float(e)))
        elif kind == "spectral":
            cfg = json.loads(row["settings"])
            s, e = cfg.get("start"), cfg.get("end")
            if s is not None and e is not None and e > s:
                intervals.append((float(s), float(e)))
    covered = union_coverage_seconds(intervals, float(rec["duration"]))
    return round(100.0 * covered / float(rec["duration"]), 1)


def set_selected_evidence(evidence: dict[str, Any] | None) -> None:
    if evidence is None:
        st.session_state.pop("ux_selected_evidence", None)
    else:
        st.session_state["ux_selected_evidence"] = evidence


def get_selected_evidence() -> dict[str, Any] | None:
    val = st.session_state.get("ux_selected_evidence")
    return val if isinstance(val, dict) else None


def jump_to_ux_lab(rec: dict, start: float, end: float, channel_index: int | None) -> None:
    """Navigate cleanly to the UX EEG Laboratory focused on the requested interval and channel."""
    st.session_state["active_recording"] = rec["id"]
    key = "lab_" + rec["id"]
    focus_interval(key, float(rec["duration"]), start, end)
    if channel_index is not None and channel_index in {ch["index"] for ch in rec["channels"]}:
        cur = st.session_state.get(key + "_channels", [])
        st.session_state[key + "_channels"] = [channel_index, *[i for i in cur if i != channel_index]][:8]
    _change_page("lab")


def paginated_table(
    ui: UXUI,
    rows: list[dict],
    key: str,
    *,
    default_page_size: int = 25,
    column_config: dict | None = None,
    selection_mode: str | None = None,
) -> tuple[Any, list[dict]]:
    """Render a dense paginated dataframe so large cohorts/findings never stall the browser."""
    if not rows:
        return None, []
    total = len(rows)
    if total > 15:
        c1, c2, c3 = st.columns((1.2, 1.0, 2.5), vertical_alignment="center")
        page_size = c1.selectbox(
            ui.t("ux_page_size"),
            (15, 25, 50, 100),
            index=(15, 25, 50, 100).index(default_page_size) if default_page_size in (15, 25, 50, 100) else 1,
            key=f"{key}_psize",
        )
        max_page = max(1, (total + page_size - 1) // page_size)
        page_num = c2.number_input(ui.t("ux_page"), 1, max_page, 1, step=1, key=f"{key}_pnum")
        start_idx = (page_num - 1) * page_size
        end_idx = min(total, start_idx + page_size)
        c3.caption(ui.t("ux_page_info", start=start_idx + 1, end=end_idx, total=total))
    else:
        start_idx, end_idx = 0, total
    page_rows = rows[start_idx:end_idx]
    frame = pd.DataFrame(page_rows)
    kwargs: dict[str, Any] = {"hide_index": True, "width": "stretch", "key": f"{key}_df"}
    if column_config:
        kwargs["column_config"] = column_config
    if selection_mode:
        kwargs["on_select"] = "rerun"
        kwargs["selection_mode"] = selection_mode
    event = st.dataframe(frame, **kwargs)
    return event, page_rows


def _change_page(page: str) -> None:
    st.session_state["studio_page"] = page


def _change_mode() -> None:
    mode = st.session_state["ux_mode_control"]
    if mode:
        _change_page(st.session_state.get("ux_mode_page_" + mode, NAVIGATION[mode][0]))


def render_mode_bar(ctx: UXContext) -> None:
    mode = MODE_FOR_PAGE[ctx.page]
    st.session_state["ux_mode_page_" + mode] = ctx.page
    st.session_state["ux_mode_control"] = mode
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.segmented_control(
            ctx.t("ux_mode"), tuple(NAVIGATION), format_func=lambda key: ctx.t("ux_mode_" + key),
            key="ux_mode_control", on_change=_change_mode, label_visibility="collapsed",
        )
        focused = st.session_state.get("ux_focus", False)
        st.button(
            ctx.t("ux_focus_exit" if focused else "ux_focus_enter"),
            key="ux_focus_toggle",
            icon=":material/close_fullscreen:" if focused else ":material/open_in_full:",
            on_click=lambda: st.session_state.__setitem__("ux_focus", not focused),
        )
    # The pages of the current mode, so they stay reachable when the sidebar is collapsed.
    st.session_state["ux_page_control"] = ctx.page
    st.segmented_control(
        ctx.t("ux_mode_" + mode), NAVIGATION[mode], format_func=ctx.t, key="ux_page_control",
        on_change=_change_subpage, label_visibility="collapsed",
    )


def _change_subpage() -> None:
    if page := st.session_state["ux_page_control"]:
        _change_page(page)



def render_sidebar(db: Registry, lang: str, records: list[dict], page: str) -> UXUI:
    with st.sidebar:
        ui = UXUI(db, lang, records, None)
        st.markdown(
            f'<div class="ht-sidebar-brand">'
            f'<div class="ht-sidebar-brand-title">HypnoTrust</div>'
            f'<div class="ht-sidebar-brand-sub">{escape(ui.t("ux_brand_sub"))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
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
            selected = st.selectbox(
                ui.t("active_recording"),
                list(by_id),
                index=None,
                format_func=lambda key: ui.label(by_id[key], compact=True),
                key="active_recording",
            )
            if selected:
                st.session_state["studio_saved_active"] = selected
        else:
            st.selectbox(ui.t("active_recording"), [], key="empty_active_recording", disabled=True)

        with st.container(key="ux_nav"):
            for group_key, routes in NAVIGATION.items():
                st.caption(ui.t("ux_mode_" + group_key))
                for route in routes:
                    st.button(
                        ui.t(route),
                        key=f"nav_{route}",
                        icon=NAV_ICONS.get(route),
                        type="primary" if route == page else "tertiary",
                        width="stretch",
                        on_click=_change_page,
                        args=(route,),
                    )

        st.caption(ui.t("prototype"))
    return UXUI(db, lang, records, by_id.get(selected))


def render_top_workspace_bar(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.recording
    tk = ctx.tokens

    # Controls column on the right for Language, Theme, and Evidence Panel toggle
    bar_left, ctrl_lang, ctrl_theme, ctrl_ev = st.columns((4.3, 0.9, 1.05, 1.15), vertical_alignment="center")

    with ctrl_lang:
        new_lang = st.segmented_control(
            ui.t("language"),
            ("en", "bg"),
            default=ui.language,
            format_func={"en": "EN", "bg": "BG"}.get,
            key="ux_top_language",
            label_visibility="visible",
        )
        if new_lang and new_lang != ui.language:
            ui.registry.set_setting("language", new_lang)
            st.rerun()

    with ctrl_theme:
        current_mode = active_theme_mode()
        new_theme = st.segmented_control(
            ui.t("ux_theme"),
            ("light", "dark"),
            default=current_mode,
            format_func={"light": ui.t("ux_light"), "dark": ui.t("ux_dark")}.get,
            key="ux_top_theme",
            label_visibility="visible",
        )
        if new_theme and new_theme != current_mode:
            st.session_state["ux_theme_mode"] = new_theme
            st.rerun()

    with ctrl_ev:
        if ctx.page in EVIDENCE_PAGES and not st.session_state.get("ux_focus", False):
            ev_open = st.session_state.get("ux_evidence_open", True)
            lbl = ui.t("ux_hide_evidence") if ev_open else ui.t("ux_show_evidence")
            if st.button(lbl, key="ux_toggle_evidence", icon=":material/dock_to_left:", width="stretch"):
                st.session_state["ux_evidence_open"] = not ev_open
                st.rerun()

    with bar_left:
        if rec:
            prog = ctx.progress.get(rec["id"], {})
            pending = prog.get("pending", 0)
            is_synth = rec["dataset"] == "synthetic"
            dataset_pill = status_pill_html(
                ui.dataset(rec["dataset"]),
                "synthetic" if is_synth else "info",
                tk,
            )
            status_text = (
                ui.t("ux_pending_reviews", count=pending)
                if pending > 0
                else (ui.t("ux_annotations_ok") if ctx.has_annotations else ui.t("ux_ready"))
            )
            status_tone = "warn" if pending > 0 else ("ok" if ctx.has_annotations else "neutral")
            status_pill = status_pill_html(status_text, status_tone, tk)
            dur_h = rec["duration"] / 3600.0
            cov_text = f"{ctx.coverage_pct:.1f}%" if ctx.coverage_pct is not None else "—"
            night_text = f" · {ui.t('night')} {rec['night']}" if rec.get("night") else ""
            meta_html = (
                f'<div class="ht-topbar-meta">'
                f'<span class="ht-kv"><span class="ht-kv-k">{escape(ui.t("participant"))}</span>'
                f'<span class="ht-kv-v">{escape(rec["participant"])}</span></span>'
                f'<span class="ht-kv"><span class="ht-kv-k">{escape(ui.t("recording"))}</span>'
                f'<span class="ht-kv-v">{escape(rec["id"][:8])}{escape(night_text)}</span></span>'
                f'{dataset_pill}'
                f'<span class="ht-kv"><span class="ht-kv-k">{escape(ui.t("duration"))}</span>'
                f'<span class="ht-kv-v">{dur_h:.2f} h ({rec["duration"]:.0f} s)</span></span>'
                f'<span class="ht-kv"><span class="ht-kv-k">{escape(ui.t("ux_coverage"))}</span>'
                f'<span class="ht-kv-v">{cov_text}</span></span>'
                f'{status_pill}'
                f'</div>'
            )
        else:
            meta_html = f'<div class="ht-topbar-meta">{status_pill_html(ui.t("ux_no_active_record"), "neutral", tk)}</div>'

        st.markdown(
            f'<div class="ht-topbar">'
            f'<div class="ht-topbar-left"><span class="ht-topbar-title">{escape(ui.t(ctx.page))}</span></div>'
            f'{meta_html}'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_evidence_panel(ctx: UXContext) -> None:
    """Collapsible right-side biomedical evidence inspector."""
    ui = ctx.ui
    tk = ctx.tokens
    ev = get_selected_evidence()

    with st.container(border=True, key="ux_evidence_inspector"):
        st.markdown(
            f'<div class="ht-evidence-header">'
            f'<span>{escape(ui.t("ux_evidence_panel"))}</span>'
            f'{status_pill_html(ui.t("ux_synthetic_demo") if ev and ev.get("is_synthetic") else ui.t("ux_selected_event"), "synthetic" if ev and ev.get("is_synthetic") else "info", tk)}'
            f'</div>',
            unsafe_allow_html=True,
        )
        if not ev:
            st.caption(ui.t("ux_no_event_selected"))
            return

        method_label = ui.t(str(ev.get("method", "—")))
        channel_label = ui.t(str(ev.get("channel", "—")))
        start = float(ev.get("start", 0.0))
        end = float(ev.get("end", start))
        val = ev.get("value")
        unit = ux_translate(ui.language, str(ev.get("unit") or "")) if ev.get("unit") else ""
        val_str = f"{val:.4g} {unit}".strip() if isinstance(val, (int, float)) else str(val or "—")
        value_label = ui.t("ux_measured_value")
        if "priority_score" in ev:
            value_label = ui.t("review_rank")
            val_str = f"{ev['priority_score']:.2f} {ui.t('ht007_priority_unit')}"

        ref = ev.get("reference")
        if isinstance(ref, dict):
            if ref.get("median") is not None:
                ref_str = f"med {ref['median']:.4g}, MAD {ref.get('mad', '—')}"
            elif ref.get("rule"):
                ref_str = str(ref["rule"])
            else:
                ref_str = "—"
        else:
            ref_str = str(ref or "—")

        rstat = str(ev.get("review_status", "unreviewed"))
        r_tone = {"reviewed": "ok", "artifact": "warn", "variation": "info", "expert": "danger"}.get(rstat, "neutral")

        rows_html = "".join([
            f'<div class="ht-evidence-row"><span class="k">{escape(ui.t("ux_selected_event"))}</span><span class="v">{escape(method_label)}</span></div>',
            f'<div class="ht-evidence-row"><span class="k">{escape(ui.t("channel"))}</span><span class="v">{escape(channel_label)}</span></div>',
            f'<div class="ht-evidence-row"><span class="k">{escape(ui.t("ux_time_interval"))}</span><span class="v">{start:.2f}–{end:.2f} s ({end - start:.2f} s)</span></div>',
            f'<div class="ht-evidence-row"><span class="k">{escape(value_label)}</span><span class="v">{escape(val_str)}</span></div>',
            f'<div class="ht-evidence-row"><span class="k">{escape(ui.t("ux_reference_value"))}</span><span class="v">{escape(ref_str)}</span></div>',
            f'<div class="ht-evidence-row"><span class="k">{escape(ui.t("ux_detection_method"))}</span><span class="v">{escape(str(ev.get("source", ev.get("origin", "—"))))}</span></div>',
            f'<div class="ht-evidence-row"><span class="k">{escape(ui.t("review_status"))}</span><span class="v">{status_pill_html(ui.t(rstat), r_tone, tk)}</span></div>',
        ])
        st.markdown(f'<div class="ht-evidence-card">{rows_html}</div>', unsafe_allow_html=True)

        # Supporting explanation
        if "threshold" in ev and "limitations" in ev and ev.get("limitations", "").startswith("finding_limit_"):
            try:
                expl = explanation(ev, ui.language)
            except Exception:
                expl = str(ev.get("explanation") or "")
        else:
            expl = str(ev.get("explanation") or ev.get("limitations") or "")
        if expl:
            st.caption(f"**{ui.t('ux_supporting_evidence')}:** {expl}")

        lim = ev.get("limitations_text") or (ui.t(ev["limitations"]) if isinstance(ev.get("limitations"), str) else "")
        if lim:
            st.caption(f"**{ui.t('ux_limitations_label')}:** {lim}")

        # Jump to EEG Lab button if recording active
        if ui.recording and ev.get("recording") == ui.recording["id"] and not ev.get("standalone_fixture"):
            ch_idx = ev.get("channel_index")
            st.button(
                ui.t("open_lab"),
                key=f"ev_panel_jump_{ev.get('id', 'sel')}",
                icon=":material/ecg_heart:",
                width="stretch",
                on_click=jump_to_ux_lab,
                args=(ui.recording, start, end, ch_idx if isinstance(ch_idx, int) and ch_idx >= 0 else None),
            )

        if ev.get("group_review") and ctx.page != "findings":
            st.button(ui.t("ht007_return_group"), key="ht007_return_group", width="stretch",
                      on_click=_change_page, args=("findings",))

        # Real registry review form (skip saving on synthetic fixtures)
        if ev.get("id") and not (ev.get("is_synthetic") or ev.get("group_review")) and not ev["id"].startswith(("synth-", "resp-", "epoch-", "epoch:")):
            with st.expander(ui.t("review_status"), expanded=False):
                with st.form(f"panel_review_{ev['id']}"):
                    cur_status = rstat if rstat in REVIEW_STATES else "unreviewed"
                    new_state = st.selectbox(
                        ui.t("review_status"),
                        REVIEW_STATES,
                        index=REVIEW_STATES.index(cur_status),
                        format_func=ui.t,
                        key=f"panel_rstate_{ev['id']}",
                    )
                    notes = st.text_area(ui.t("review_notes"), ev.get("review_notes") or "", max_chars=2000)
                    if st.form_submit_button(ui.t("save_review"), type="primary", width="stretch"):
                        RegistryReview(ui.registry).save(ev["id"], new_state, notes)
                        ev["review_status"] = new_state
                        ev["review_notes"] = notes
                        set_selected_evidence(ev)
                        st.session_state["studio_flash"] = "saved"
                        st.rerun()


def render_bottom_status_bar(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.recording
    if rec:
        key = "lab_" + rec["id"]
        window = recording_window(rec)
        win_str = f"{window.start:.3f}–{window.end:.3f} s / {rec['duration']:.3f} s"
        sel_indices = st.session_state.get(key + "_channels")
        by_idx = {ch["index"]: ch for ch in rec["channels"]}
        if sel_indices:
            sel_chs = [by_idx[i] for i in sel_indices if i in by_idx]
        else:
            sel_chs = [ch for ch in rec["channels"] if ch["kind"] == "EEG"][:2]
        ch_str = ", ".join(ch["label"] for ch in sel_chs) if sel_chs else "—"
        fs_vals = sorted({f"{ch['fs']:g} Hz" for ch in (sel_chs or rec["channels"])})
        fs_str = " / ".join(fs_vals) if fs_vals else "—"
        kinds = ctx.progress.get(rec["id"], {}).get("kinds", {})
        complete_count = sum(v == "complete" for v in kinds.values())
        analysis_str = f"{complete_count}/{len(WORKFLOWS)} {ui.t('complete').casefold()}" if kinds else ui.t("pending")
        source_str = ui.dataset(rec["dataset"])
    else:
        win_str = "—"
        fs_str = "—"
        ch_str = "—"
        analysis_str = "—"
        source_str = ui.t("ux_unavailable")

    st.markdown(
        f'<div class="ht-statusbar">'
        f'<div class="ht-statusbar-group">'
        f'<span><strong>{escape(ui.t("ux_status_window"))}:</strong> {escape(win_str)}</span>'
        f'<span class="ht-sep">|</span>'
        f'<span><strong>{escape(ui.t("ux_status_fs"))}:</strong> {escape(fs_str)}</span>'
        f'<span class="ht-sep">|</span>'
        f'<span><strong>{escape(ui.t("ux_status_channels"))}:</strong> {escape(ch_str)}</span>'
        f'</div>'
        f'<div class="ht-statusbar-group">'
        f'<span><strong>{escape(ui.t("ux_status_analysis"))}:</strong> {escape(analysis_str)}</span>'
        f'<span class="ht-sep">|</span>'
        f'<span><strong>{escape(ui.t("ux_status_source"))}:</strong> {escape(source_str)}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
