"""Signal Map workspace: 10-20 head schematic, channel cards and the current epoch's quality and band powers."""

from __future__ import annotations

import textwrap

import plotly.graph_objects as go
import streamlit as st

from hypnotrust.studio.brain_context import (EVIDENCE, STRUCTURE_REGIONS, electrode_info, epoch_hints,
                                              features_for_channel, load as load_brain, source_link)
from hypnotrust.studio.signal_io import open_edf
from hypnotrust.studio.signal_map import BANDS, EPOCH_S, ON_SCALP, POSITIONS, describe_channel, epoch_snapshot
from .shell import UXContext
from .timeline import recording_window, set_window
from .tokens import ux_plot

PAIR_COLORS = ("#2E86DE", "#E67E22", "#27AE60", "#8E44AD", "#C0392B", "#16A085", "#D4AC0D", "#7F8C8D")
QUALITY_TONE = {"good": "🟢", "noisy": "🟠", "clipped": "🔴", "flat": "⚪", "unavailable": "⚫", "not_assessed": "▫️"}


def head_figure(ctx: UXContext, cards: list[dict]) -> go.Figure:
    tk, ui = ctx.tokens, ctx.ui
    used = {name for card in cards for name in card["electrodes"]}
    fig = go.Figure()
    outline = dict(type="circle", x0=-1, y0=-1, x1=1, y1=1, line=dict(color=tk.ink_muted, width=1.5))
    fig.add_shape(**outline)
    fig.add_shape(type="path", path="M -0.12 0.99 L 0 1.13 L 0.12 0.99", line=dict(color=tk.ink_muted, width=1.5))
    for side in (-1, 1):
        fig.add_shape(type="path", path=f"M {side} 0.12 Q {side * 1.08} 0 {side} -0.12",
                      line=dict(color=tk.ink_muted, width=1.5))
    idle = [name for name in POSITIONS if name not in used and name in ON_SCALP + ("M1", "M2")]
    fig.add_trace(go.Scatter(x=[POSITIONS[n][0] for n in idle], y=[POSITIONS[n][1] for n in idle],
                             mode="markers+text", text=idle, textposition="bottom center",
                             marker=dict(size=9, color="rgba(150,150,150,0.25)", line=dict(width=0)),
                             textfont=dict(size=9, color=tk.ink_muted), hoverinfo="skip",
                             name=ui.t("sm_unused_sites")))
    for index, card in enumerate(c for c in cards if c["electrodes"]):
        color = tk.palette[index % len(tk.palette)] if tk.palette else PAIR_COLORS[index % len(PAIR_COLORS)]
        xs = [POSITIONS[n][0] for n in card["electrodes"]]
        ys = [POSITIONS[n][1] for n in card["electrodes"]]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers+text" if card["bipolar"] else "markers+text",
            text=card["electrodes"], textposition="top center",
            line=dict(color=color, width=3), marker=dict(size=15, color=color, line=dict(color="white", width=1)),
            textfont=dict(size=11, color=color), name=f"{card['label']} · {card['fs']:g} Hz",
            hovertext=[_electrode_hover(ui, card, name) for name in card["electrodes"]],
            hovertemplate="%{hovertext}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[-1.45, 1.45], scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False, range=[-1.2, 1.65])
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.02, font=dict(size=11)),
                      font=dict(color=tk.ink))
    return fig


def _electrode_hover(ui, card: dict, site: str) -> str:
    """Channel, montage note and the literature's cortex under the site (adult averages), wrapped for hover."""
    lines = [card["label"], ui.t("sm_" + ("pair" if card["bipolar"] else "single"))]
    if info := electrode_info(site):
        data = load_brain()
        cortex = ", ".join(f"{ui.t(f'sm_brain_s_{name}')} {share}%" for name, share in info["cortex"])
        spread = sum(info["mni_sd"]) / len(info["mni_sd"])
        lines.append(ui.t("sm_brain_hover", site=site, cortex=cortex, brodmann=info["brodmann"], sd=f"{spread:.0f}",
                          cite=data["sources"][data["electrode_sources"][0]]["cite"]))
        if card["bipolar"]:
            lines.append(ui.t("sm_brain_pair_two_areas"))
    return "<br>".join(textwrap.fill(line, 70).replace("\n", "<br>") for line in lines)


def _stage_at(series: dict | None, start: float) -> str | None:
    if not series:
        return None
    return next((epoch["stage"] for epoch in series["epochs"] if epoch["start"] == start), None)


def signal_map_page(ctx: UXContext) -> None:
    ui = ctx.ui
    rec = ui.need_recording()
    if rec is None:
        return
    st.caption(ui.t("sm_intro"))
    cards = [describe_channel(ch) for ch in rec["channels"]]
    head, notes = st.columns((1.25, 1), gap="medium")
    with head:
        st.subheader(ui.t("sm_head_title"))
        ux_plot(ui, head_figure(ctx, cards), "sm_head", export=True, fixed_axes=True)
    with notes:
        st.info(ui.t("sm_bipolar_note"))
        st.warning(ui.t("sm_no_topography"))
        st.caption(ui.t("sm_aasm_note"))

    st.subheader(ui.t("sm_cards_title"))
    columns = st.columns(3)
    order = {"EEG": 0, "EOG": 1, "EMG": 2}
    for index, card in enumerate(sorted(cards, key=lambda c: order.get(c["kind"], 3))):
        with columns[index % 3].container(border=True):
            sites = " – ".join(card["electrodes"]) or ui.t("sm_off_head")
            st.markdown(f"**{card['label']}** · {ui.t(card['kind'])}")
            st.caption(f"{ui.t('sm_sites')}: {sites} · {ui.t('sm_rate')}: {card['fs']:g} Hz · {card['unit'] or '—'}")
            st.write(ui.t(card["measures"]))
            if card["features"]:
                st.markdown("\n".join(f"- {ui.t(key)}" for key in card["features"]))
            if card["band_note"]:
                st.caption(ui.t(card["band_note"], fs=f"{card['fs']:g}"))

    st.subheader(ui.t("sm_epoch_title"))
    count = int(rec["duration"] // EPOCH_S)
    window = recording_window(rec)
    default = min(count - 1, int(window.start // EPOCH_S))
    key = "sm_epoch_" + rec["id"]
    if st.session_state.get(key + "_synced") != window.start:
        st.session_state[key] = default
        st.session_state[key + "_synced"] = window.start
    index = st.slider(ui.t("epoch"), 0, max(0, count - 1), key=key,
                      format="%d", help=ui.t("sm_epoch_help"))
    start = float(index * EPOCH_S)
    if int(window.start // EPOCH_S) != index:
        set_window("lab_" + rec["id"], float(rec["duration"]), start, max(window.span, 30.0))
        st.session_state[key + "_synced"] = recording_window(rec).start
    clock = f"{int(start // 3600)}:{int(start % 3600 // 60):02d}:{int(start % 60):02d}"
    try:
        from .integration import WorkstationReview
        found = WorkstationReview(ui.registry, rec).stages()
        stages = {"annotated": _stage_at(found.get("annotated"), start),
                  "predicted": _stage_at(found.get("predicted"), start)}
    except Exception:  # noqa: BLE001 - stage context is optional on this page
        stages = {}
    st.caption(f"{start:.0f}–{start + EPOCH_S:.0f} s ({clock}) · {ui.t('ux_reference_stages')}: "
               f"{ui.t(stages.get('annotated') or 'Unknown')} · {ui.t('ux_predicted_stages')}: "
               f"{ui.t(stages.get('predicted') or 'Unknown')}")
    try:
        rows = epoch_snapshot(open_edf(ui.raw(rec)), rec["channels"], start)
    except ValueError as error:
        ui.error(error)
        return
    table = []
    for row in rows:
        entry = {ui.t("channel"): row["label"], ui.t("sm_quality"): f"{QUALITY_TONE[row['quality']]} {ui.t('sm_q_' + row['quality'])}",
                 ui.t("sm_range"): None if row["range"] is None else round(row["range"], 1)}
        for band in BANDS:
            entry[f"{band} %"] = None if row["bands"] is None else round(100 * row["bands"][band], 1)
        table.append(entry)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(ui.t("sm_bands_note"))
    banded = [row for row in rows if row["bands"]]
    if banded:
        fig = go.Figure([go.Bar(name=row["label"], x=list(BANDS), y=[100 * row["bands"][b] for b in BANDS])
                         for row in banded])
        fig.update_layout(barmode="group", height=300, margin=dict(l=10, r=10, t=10, b=10),
                          yaxis_title="%", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color=ctx.tokens.ink), legend=dict(orientation="h"))
        ux_plot(ui, fig, "sm_bands", export=True)
    _brain_section(ctx, rec, cards, rows, stages.get("annotated") or stages.get("predicted"))
    _reliance_section(ctx, rec, index)


def _reliance_section(ctx: UXContext, rec: dict, index: int) -> None:
    """Which channels the frozen models lean on: whole night and the current epoch (occlusion)."""
    from hypnotrust.studio.channel_reliance import cached_channel_reliance, cached_reliance_if_present
    from hypnotrust.studio.sleep_edf import approved_night

    ui = ctx.ui
    st.subheader(ui.t("sm_rel_title"))
    st.caption(ui.t("sm_rel_intro"))
    if approved_night(rec) is None:
        st.info(ui.t("sm_rel_unavailable"))
        return
    result = cached_reliance_if_present(ui.registry, rec)
    if result is None:
        if not st.button(ui.t("sm_rel_compute"), key="reliance_run_" + rec["id"], icon=":material/model_training:"):
            return
        try:
            with st.spinner(ui.t("sm_rel_running")):
                result = cached_channel_reliance(ui.registry, rec)
        except ValueError as error:
            ui.error(error)
            return
    models = result["models"]
    names = {"v2": ui.t("sm_rel_model_v2"), "t3": ui.t("sm_rel_model_t3")}
    groups = list(next(iter(models.values()))["groups"])
    fig = go.Figure([go.Bar(name=names[key], x=groups,
                            y=[100 * model["groups"][g]["mean_shift"] for g in groups],
                            customdata=[100 * model["groups"][g]["changed_fraction"] for g in groups],
                            hovertemplate="%{x}: %{y:.1f}%<br>" + ui.t("sm_rel_changed") + ": %{customdata:.1f}%<extra></extra>")
                     for key, model in models.items()])
    fig.update_layout(barmode="group", height=300, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title=ui.t("sm_rel_shift") + " (%)", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=ctx.tokens.ink), legend=dict(orientation="h"))
    ux_plot(ui, fig, "channel_reliance_chart", export=True)
    st.dataframe([{ui.t("sm_rel_model"): names[key], ui.t("channel"): g,
                   ui.t("sm_rel_shift"): f"{100 * model['groups'][g]['mean_shift']:.1f}%",
                   ui.t("sm_rel_changed"): f"{100 * model['groups'][g]['changed_fraction']:.1f}% "
                                           f"({model['groups'][g]['changed_epochs']})"}
                  for key, model in models.items() for g in groups], hide_index=True, width="stretch")

    st.markdown(f"**{ui.t('sm_rel_epoch_title')}**")
    rows = []
    for key, model in models.items():
        if index >= model["epochs"]:
            continue
        shifts = {g: model["groups"][g]["shift"][index] for g in groups}
        top = max(shifts, key=shifts.get)
        for g in groups:
            rows.append({ui.t("sm_rel_model"): names[key], ui.t("channel"): g,
                         ui.t("sm_rel_model_stage"): ui.t(model["stages"][index]),
                         ui.t("sm_rel_shift"): f"{100 * shifts[g]:.1f}%",
                         ui.t("sm_rel_epoch_changes"): ui.t("yes" if model["groups"][g]["changed"][index] else "no"),
                         ui.t("sm_rel_top"): "★" if g == top and shifts[g] > 0.05 else ""})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(ui.t("sm_rel_limits"))


# Schematic sagittal view (face to the left), arbitrary units; shapes only, never intensity.
BRAIN_REGIONS: dict[str, tuple[float, float, float, float]] = {  # region: (x, y, rx, ry)
    "prefrontal": (1.5, 5.6, 1.0, 1.1), "motor": (4.8, 7.8, 0.9, 0.55), "precuneus": (7.0, 6.9, 1.0, 0.75),
    "occipital": (8.9, 5.0, 0.75, 1.0), "cingulate": (4.9, 6.15, 2.2, 0.32), "hippocampus": (5.9, 3.75, 0.8, 0.3),
    "pons": (5.75, 2.25, 0.55, 0.45), "medulla": (6.0, 1.05, 0.32, 0.55),
}
THALAMUS = {"TRN": (3.6, 4.15), "MD": (4.2, 4.75), "LP/LD/CL": (4.8, 5.55), "Pulv": (5.6, 6.15), "LGN": (6.2, 6.75)}
THALAMUS_Y = (4.45, 5.35)
EVIDENCE_STYLE = {"established": (0.85, "solid"), "probable": (0.4, "dash"), "disputed": (0.0, "dot")}


def brain_figure(ctx: UXContext, feature: dict) -> go.Figure:
    tk, ui = ctx.tokens, ctx.ui
    accent = tk.palette[0] if tk.palette else PAIR_COLORS[0]
    marked: dict[str, str] = {}
    for structure in feature["structures"]:
        for region in STRUCTURE_REGIONS[structure["id"]]:
            current = marked.get(region)
            if current is None or EVIDENCE.index(structure["evidence"]) < EVIDENCE.index(current):
                marked[region] = structure["evidence"]
    fig = go.Figure()
    fig.add_shape(type="path", line=dict(color=tk.ink_muted, width=1.5),
                  path="M 0.4 5.2 C 0.4 8.6, 4 9.4, 6.5 8.9 C 9.2 8.4, 10.1 6.4, 9.7 4.2 C 9.4 3.0, 8.2 2.9, 7.1 3.1 "
                       "C 6.6 3.2, 6.4 3.0, 6.3 2.6 L 6.3 0.2 L 5.7 0.2 L 5.5 2.0 C 4.5 3.2, 2.5 3.0, 1.2 3.6 C 0.6 3.9, 0.4 4.5, 0.4 5.2 Z")
    fig.add_shape(type="path", line=dict(color=tk.ink_muted, width=1.2),
                  path="M 7.4 3.1 C 8.4 2.6, 9.4 2.9, 9.5 3.6")  # cerebellum outline
    labels = []
    for name, (x, y, rx, ry) in BRAIN_REGIONS.items():
        opacity, dash = EVIDENCE_STYLE.get(marked.get(name), (0.0, "solid"))
        on = name in marked
        filled = on and opacity > 0
        fig.add_shape(type="circle", x0=x - rx, x1=x + rx, y0=y - ry, y1=y + ry,
                      fillcolor=accent if filled else "rgba(0,0,0,0)", opacity=0.25 + 0.6 * opacity if filled else 1,
                      line=dict(color=accent if on else tk.ink_muted, width=2.5 if on else 1, dash=dash if on else "solid"))
        labels.append((x, y + ry + 0.25 if name not in ("cingulate", "pons", "medulla", "hippocampus") else y,
                       ui.t(f"sm_brain_r_{name}"), on))
    for sub, (x0, x1) in THALAMUS.items():
        region = "thalamus:" + sub
        on = region in marked
        opacity, dash = EVIDENCE_STYLE.get(marked.get(region), (0.0, "solid"))
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=THALAMUS_Y[0], y1=THALAMUS_Y[1],
                      fillcolor=accent if on and opacity else "rgba(0,0,0,0)", opacity=(0.25 + 0.6 * opacity) if on and opacity else 1,
                      line=dict(color=accent if on else tk.ink_muted, width=2.5 if on else 1, dash=dash if on else "solid"))
        labels.append(((x0 + x1) / 2, (THALAMUS_Y[0] + THALAMUS_Y[1]) / 2, sub, on, True))
    labels.append((5.15, THALAMUS_Y[0] - 0.25, ui.t("sm_brain_r_thalamus"), any(k.startswith("thalamus:") for k in marked)))
    fig.add_trace(go.Scatter(x=[l[0] for l in labels], y=[l[1] for l in labels], text=[l[2] for l in labels],
                             mode="text", hoverinfo="skip", showlegend=False,
                             textfont=dict(size=[(9 if l[3] else 8) if len(l) > 4 else (12 if l[3] else 10) for l in labels],
                                           color=[tk.ink if l[3] else tk.ink_muted for l in labels])))
    fig.add_annotation(x=0.5, y=9.6, text="← " + ui.t("sm_brain_front"), showarrow=False, font=dict(color=tk.ink_muted, size=11))
    fig.add_annotation(x=9.6, y=9.6, text=ui.t("sm_brain_back") + " →", showarrow=False, font=dict(color=tk.ink_muted, size=11))
    for level, (opacity, dash) in EVIDENCE_STYLE.items():  # legend entries for the three evidence levels
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=ui.t(f"sm_brain_ev_{level}"),
                                 marker=dict(symbol="square", size=14, color=accent if opacity else "rgba(0,0,0,0)",
                                             opacity=0.25 + 0.6 * opacity if opacity else 1.0,
                                             line=dict(color=accent, width=2))))
    fig.update_xaxes(visible=False, range=[-0.9, 10.6], scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False, range=[-0.2, 10.0])
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=tk.ink), legend=dict(orientation="h", y=-0.02))
    return fig


def _brain_section(ctx: UXContext, rec: dict, cards: list[dict], rows: list[dict], stage: str | None) -> None:
    """Literature background: structures linked to each sleep feature (not a measurement of this recording)."""
    ui = ctx.ui
    data = load_brain()
    st.subheader(ui.t("sm_brain_title"))
    st.caption(ui.t("sm_brain_intro"))
    by_label = {card["label"]: card for card in cards}
    hints = [hint for row in rows if row["label"] in by_label
             for hint in epoch_hints(row, stage, by_label[row["label"]])]
    recorded = [name for card in cards for name in features_for_channel(card)]
    options = [name for name in data["features"] if name in recorded] or list(data["features"])
    key = "brain_feature_" + rec["id"]
    default = hints[0]["feature"] if hints and hints[0]["feature"] in options else \
        ("slow_waves" if "slow_waves" in options else options[0])
    if st.session_state.get(key) not in options:
        st.session_state[key] = default
    left, right = st.columns((1.2, 1), gap="medium")
    with right:
        name = st.selectbox(ui.t("sm_brain_feature"), options, key=key, format_func=lambda f: ui.t(f"sm_brain_f_{f}"))
        feature = data["features"][name]
        if hint := next((h for h in hints if h["feature"] == name), None):
            st.info(ui.t("sm_brain_epoch_hint", band=hint["band"], share=hint["share"], channel=hint["channel"],
                         feature=ui.t(f"sm_brain_f_{name}")))
        freq = "–".join(f"{v:g}" for v in feature["freq_hz"]) + " Hz" if feature["freq_hz"] else "—"
        st.markdown(f"**{ui.t('sm_brain_freq')}:** {freq} · **{ui.t('sm_brain_stages')}:** "
                    f"{', '.join(feature['stages'])} · **{ui.t('sm_brain_best_channel')}:** {', '.join(feature['best_channels'])}")
        if feature.get("non_brain_signal"):
            st.warning(ui.t("sm_brain_non_brain"))
        st.markdown(f"**{ui.t('sm_brain_structures')}**")
        for structure in feature["structures"]:
            links = ", ".join(f"[{data['sources'][s]['cite']}]({source_link(s)})" for s in structure["sources"])
            label = ui.t(f"sm_brain_s_{structure['id']}")
            role = ui.t(f"sm_brain_role_{structure['role']}")
            level = ui.t(f"sm_brain_ev_{structure['evidence']}")
            st.markdown(f"- **{label}**: {role} · `{level}`  \n  {links}")
    with left:
        ux_plot(ui, brain_figure(ctx, feature), "brain_schematic", export=True, fixed_axes=True)
        st.caption(ui.t("sm_brain_ev_legend"))
    with st.expander(ui.t("sm_brain_electrodes_title")):
        sites = [s for card in cards for s in card["electrodes"] if electrode_info(s)]
        st.dataframe([{ui.t("sm_sites"): s, "Brodmann": electrode_info(s)["brodmann"],
                       ui.t("sm_brain_structures"): ", ".join(f"{ui.t(f'sm_brain_s_{n}')} {p}%" for n, p in electrode_info(s)["cortex"]),
                       "MNI x, y, z (mm)": ", ".join(f"{v:.1f}" for v in electrode_info(s)["mni_mean"]),
                       "± SD (mm)": ", ".join(f"{v:.1f}" for v in electrode_info(s)["mni_sd"])}
                      for s in dict.fromkeys(sites)], hide_index=True, width="stretch")
        st.caption(" · ".join(f"[{data['sources'][s]['cite']}]({source_link(s)})" for s in data["electrode_sources"]))
    with st.container(border=True):
        st.markdown(f"**{ui.t('sm_brain_not_inferable_title')}**")
        st.markdown("\n".join(f"- {ui.t(f'sm_brain_ni_{item}')}" for item in data["not_inferable"]))
    st.caption(ui.t("sm_brain_disclaimer"))