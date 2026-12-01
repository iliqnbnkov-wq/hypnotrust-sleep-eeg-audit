"""Matched development-only reliability views."""

import json

import plotly.graph_objects as go
import streamlit as st

from .reliability import VIEWS, run
from .ui_common import UI, layout, plot

MODELS = {"v2": "Temporal V2", "v3": "V3 · selective", "v3b": "V3b"}


def reliability_page(ui: UI):
    st.caption(ui.t("reliability_scope"))
    directory = ui.registry.root / "reliability"
    summary = directory / "reliability.json"
    if st.button(ui.t("compute_reliability")):
        with st.spinner(ui.t("processing")):
            run(ui.registry, directory)
    st.caption(ui.t("stage_aware_unavailable"))
    if not summary.is_file():
        st.info(ui.t("complete_staging_missing"))
        return
    results = json.loads(summary.read_text(encoding="utf-8"))
    st.write(f"{ui.t('participants')} {results['participants']} · {ui.t('recordings')} {results['recordings']} · "
             f"{ui.t('matched_epochs')} {results['matched_epochs']} · {ui.t('missing_psg')} {results['excluded_recordings']}")
    if not results["matched_epochs"]:
        return
    metrics = results["variants"]
    fields = ("accuracy", "macro_f1", "kappa", "ece", "brier", "log_loss", "scored", "coverage",
              "review_error_capture", "selective_accuracy")
    ui.show([{"model": MODELS[version]} | {key: metrics[version].get(key) for key in fields} for version in VIEWS])
    st.caption(ui.t("reliability_method"))
    graph = go.Figure()
    for version in ("v2", "v3b"):
        points = metrics[version]["risk_coverage"]
        graph.add_scatter(x=[r["coverage"] for r in points], y=[r["risk"] for r in points], name=MODELS[version])
    operating = metrics["v3"]
    if operating["selective_accuracy"] is not None:
        graph.add_scatter(x=[operating["coverage"]], y=[1 - operating["selective_accuracy"]],
                          name=MODELS["v3"], mode="markers", marker={"size": 10})
    plot(ui, layout(graph, ui.t("coverage"), ui.t("risk")), "risk_coverage_plot")
    version = st.selectbox(ui.t("model"), VIEWS, format_func=MODELS.get)
    labels = results["stage_order"]
    z = metrics[version]["confusion"]
    if z:
        matrix = go.Figure(go.Heatmap(z=z, x=labels, y=labels, text=z, texttemplate="%{text}", colorscale="Teal",
                                      showscale=False))
        plot(ui, layout(matrix, ui.t("predicted"), ui.t("annotated")), "reliability_confusion")
        ui.show(metrics[version]["per_stage"])
    for column, file in zip(st.columns(3), ("reliability.json", "reliability_by_participant.csv", "risk_coverage.csv")):
        column.download_button(file, (directory / file).read_bytes(), file_name=file, on_click="ignore")
