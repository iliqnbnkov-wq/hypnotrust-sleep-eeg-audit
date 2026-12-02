"""Use actual Workstation and science entry points on synthetic EDFs."""

import csv
from io import BytesIO, StringIO
import json
from pathlib import Path

import edfio
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from hypnotrust.studio.i18n import translate
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.ux.i18n import ux_translate
from hypnotrust.studio.ux.integration import WorkstationReview, group_finding
from hypnotrust.studio.ux.measurement import measure_interval
from hypnotrust.studio.ux.timeline import TimeWindow

APP = Path(__file__).resolve().parents[3] / "app" / "studio_ux.py"


def _saved_prediction(stage="N1"):
    return {"source": "predicted", "model": "Synthetic model fixture", "calibrated": False,
            "provenance": {"origin": "synthetic saved predictions"},
            "epochs": [{"start": tick, "stage": stage, "confidence": 0.75, "entropy": 0.2,
                        "margin": 0.5, "review": False} for tick in (0, 30, 90)]}


@pytest.fixture
def study(tmp_path):
    registry = Registry(tmp_path / "synthetic-007a")
    who = registry.register("SIM-007A", "Synthetic")
    t = np.arange(12000) / 100
    signals = [
        edfio.EdfSignal(0.02 * np.cos(2 * np.pi * 2 * t), 100, label="EEG Fpz-Cz",
                        physical_dimension="mV", physical_range=(-0.05, 0.05)),
        edfio.EdfSignal(np.full(120, 96.0), 1, label="SpO2", physical_dimension="%", physical_range=(0, 100)),
    ]
    psg = BytesIO()
    edfio.Edf(signals, data_record_duration=1).write(psg)
    psg.seek(0)
    record = registry.import_recording(who, "analytic.edf", psg, "synthetic")
    reference = BytesIO()
    edfio.Edf([], annotations=[edfio.EdfAnnotation(0, 30, "Sleep stage 2"),
                                edfio.EdfAnnotation(30, 90, "Sleep stage 3")]).write(reference)
    reference.seek(0)
    annotation = registry.attach_annotations(record, "reference.edf", reference, confirmed=True)
    staging = registry.save_analysis(record, "staging", {"fixture": True}, _saved_prediction())
    deviation = {"channel": 0, "method": "deviation_rms", "value": 8.0, "severity": "review",
                 "threshold": {"limit": 4.5, "unit": "robust z", "measured": 14.14, "measured_unit": "µV"}}
    spectral = deviation | {"method": "deviation_relative_delta",
                           "threshold": {"limit": 4.5, "unit": "robust z", "measured": .6, "measured_unit": "fraction"}}
    revision = registry.save_analysis(record, "deviations", {"fixture": True}, {}, [
        deviation | {"start": 29.997, "end": 34.002},
        spectral | {"start": 33.5, "end": 35.002},
        deviation | {"start": 90.0, "end": 100.0},
    ])
    registry.save_analysis(record, "quality", {"channel_ids": [0]},
                           {"scan_start": 0, "scan_end": 120, "window_count": 1, "flag_count": 1}, [
        {"channel": 0, "method": "flatline", "start": 31.0, "end": 34.0, "value": 0.1,
         "threshold": {"limit": .4, "unit": "µV"}, "severity": "review"},
    ])
    return registry, record, annotation, staging, revision


def test_native_measurements_and_hypnograms_share_elapsed_time(study):
    registry, record, annotation, staging, _ = study
    science = WorkstationReview.capture(registry, record)
    window = TimeWindow(29.997, 1.003)
    response = science.signal(window, (0, 1))
    eeg, ox = response["channels"]
    assert response["time_base"] == "elapsed_seconds"
    assert (response["start"], response["end"]) == (29.997, 31.0)
    assert (eeg["native_unit"], eeg["unit"], eeg["fs_hz"]) == ("mV", "µV", 100.0)
    assert (ox["native_unit"], ox["unit"], ox["fs_hz"]) == ("%", "%", 1.0)
    assert ox["elapsed_s"] == [30.0]
    trace = science.native_trace(window, 0)
    assert len(trace.values) == 100
    np.testing.assert_array_equal(trace.time, np.arange(3000, 3100) / 100)
    measurements = measure_interval(trace.time, trace.values, 0, 99, fs=trace.fs)
    assert measurements["A (s)"] == 30.0 and measurements["B (s)"] == 30.99
    assert measurements["Δt (s)"] == .99
    assert measurements["RMS"] == pytest.approx(20 / np.sqrt(2), abs=.002)
    assert measurements["peak-to-peak"] == pytest.approx(40, abs=.003)
    assert eeg["spectrum"]["density_unit"] == "µV²/Hz"

    series = science.hypnograms(window)
    assert (series["start"], series["end"]) == (response["start"], response["end"])
    assert series["recording_sha256"] == response["recording_sha256"]
    reference, prediction = series["reference"], series["prediction"]
    assert reference["source"] == "annotated" and prediction["source"] == "predicted"
    assert reference["provenance"]["revision"] == annotation
    assert prediction["provenance"]["revision"] == staging
    assert [(item["start"], item["stage"]) for item in reference["epochs"]] == [(0, "N2"), (30, "N3")]
    assert [(item["start"], item["stage"]) for item in prediction["epochs"]] == [(0, "N1"), (30, "N1")]


def test_selection_revisions_budgets_and_real_export_bytes(study):
    registry, record, annotation, staging, revision = study
    science = WorkstationReview.capture(registry, record)
    budget = ReviewBudget("minutes", 0.125)
    queue = science.queue(budget, limit=1)
    selection = queue["selection"]
    assert len(selection["selected_ids"]) == 2 and len(queue["groups"]) == 1
    assert science.queue(budget, limit=1, offset=1)["selection"] == selection
    assert selection["budget"]["unique_seconds"] == pytest.approx(5.005)
    assert selection["budget"]["selected_entries"] == 3
    assert selection["revisions"]["deviations"] == revision
    candidates = science.queue(ReviewBudget("count", 10), lane="deviation")["groups"]
    group = next(group for group in candidates if len(group["evidence_ids"]) == 2)
    identifier = group["id"]
    row = group_finding(group)
    assert row["review_group"] and row["value"] is None
    assert row["categories"] == ("spectral_deviation", "temporal_deviation")
    before = science.group(identifier)["group"]["evidence"]
    first = science.decide(identifier, "further", expected_revision=None, notes="First review", correction="")
    with pytest.raises(ValueError, match="review_conflict"):
        science.decide(identifier, "artifact", expected_revision=None, notes="", correction="")
    second = science.decide(identifier, "interesting", expected_revision=first,
                            notes="Second review", correction="Synthetic correction")
    detail = science.group(identifier)
    assert [row["id"] for row in detail["history"]] == [second, first]
    assert detail["group"]["evidence"] == before
    assert all(not registry.review_history(item["id"]) for item in before)

    reports = {fmt: science.report(fmt, "en", selection=selection) for fmt in ("json", "csv", "html", "pdf")}
    parsed = json.loads(reports["json"])
    review = parsed["review"]
    assert review["scope"] == "review_selected_only" and review["selected_groups"] == 2
    assert review["unique_seconds"] == pytest.approx(5.005)
    assert review["source_revisions"]["deviations"] == revision
    assert {row["id"] for row in parsed["findings"]} == {item for group in review["groups"] for item in group["evidence_ids"]}
    assert all(row["start"] < 90 for row in parsed["findings"])
    assert parsed["stages"]["annotated"]["provenance"]["revision"] == annotation
    assert parsed["analyses"]["staging"]["id"] == staging
    assert next(g for g in review["groups"] if g["id"] == identifier)["review_status"] == "interesting"
    table = list(csv.DictReader(StringIO(reports["csv"].decode("utf-8-sig"))))
    assert len(table) == 4
    assert float(table[0][translate("en", "review_unique_s")]) == pytest.approx(5.005)
    assert "Synthetic correction" in reports["html"].decode("utf-8")
    assert reports["pdf"].startswith(b"%PDF-") and b"/Type /Pages" in reports["pdf"]
    assert json.loads(science.report("json", "bg", selection=selection))["language"] == "bg"
    full = json.loads(science.report("json", "en"))
    assert full["review"]["original_entries"] == 4
    assert any(row["start"] == 90 for row in full["findings"])

    registry.save_analysis(record, "staging", {"fixture": True}, _saved_prediction("REM"))
    assert science.hypnograms()["prediction"]["epochs"][0]["stage"] == "N1"
    with pytest.raises(ValueError, match="review_context_stale"):
        science.report("json", "en", selection=selection)


def test_workstation_routes_group_to_measurements_and_report(study, monkeypatch):
    registry, record, _, _, _ = study
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(registry.root))
    app = AppTest.from_file(APP, default_timeout=90).run()

    def clean():
        assert not app.exception
        assert not app.error, [item.value for item in app.error]

    def plot(key):
        chart = next(item for item in app.get("plotly_chart") if item.proto.id.endswith("-" + key))
        return json.loads(chart.proto.spec)

    app.sidebar.button(key="nav_findings").click().run()
    clean()
    assert app.session_state["ux_findings_source_mode"] == "grouped"
    app.selectbox(key="ux_group_lane").set_value("deviation").run()
    queued = WorkstationReview.capture(registry, record).queue(ReviewBudget("count", 25), lane="deviation")
    group = next(g for g in queued["groups"] if len(g["evidence_ids"]) == 2)
    key = "ux_group_" + group["id"]
    app.selectbox(key=f"ux_active_finding_{record}_grouped").set_value(group["id"]).run()
    clean()
    app.selectbox(key=key + "_state").set_value("further")
    app.text_area(key=key + "_notes").set_value("Saved on the workstation")
    button = next(b for b in app.button if b.key and b.key.startswith("FormSubmitter:" + key + "_review"))
    button.click().run()
    clean()
    detail = WorkstationReview.capture(registry, record).group(group["id"])
    assert detail["history"][0]["notes"] == "Saved on the workstation"
    assert detail["history"][0]["status"] == "further"
    assert app.session_state["ux_selected_evidence"]["id"] == group["id"]

    app.button(key="ux_find_open_lab").click().run()
    clean()
    assert app.session_state["studio_page"] == "lab"
    assert app.session_state["ux_selected_evidence"]["id"] == group["id"]
    assert app.session_state[f"lab_{record}_start"] == group["start"]
    limits = plot("ux_lab_waveform")["layout"]["xaxis"]["range"]
    assert limits == [group["start"], group["start"] + 10]
    assert any(shape["x0"] == group["start"] and shape["x1"] == group["end"]
               for shape in plot("ux_lab_waveform")["layout"]["shapes"] if shape["type"] == "rect")
    assert "RMS (µV)" in set(app.table[-1].value["Measurement"])

    app.sidebar.button(key="nav_sleep").click().run()
    app.segmented_control(key="ux_sleep_source_" + record).set_value("compare").run()
    clean()
    combined = plot("ux_hypnogram_dual")
    assert len(combined["data"]) == 2
    assert [trace["name"] for trace in combined["data"]] == [
        ux_translate("en", "ux_reference_stages"), ux_translate("en", "ux_predicted_stages")]
    assert [trace["line"].get("dash", "solid") for trace in combined["data"]] == ["solid", "dot"]
    assert 60 in combined["data"][0]["x"] and None not in combined["data"][0]["x"]
    assert combined["data"][1]["x"] == [0, 30, 30, 60, None, 90, 120]
    assert any([shape["x0"], shape["x1"]] == limits for shape in combined["layout"]["shapes"])

    app.sidebar.button(key="nav_findings").click().run()
    app.button(key="ux_open_group_report").click().run()
    clean()
    assert app.session_state["studio_page"] == "report"
    assert app.radio(key="ux_report_scope_" + record).value == "review_selected_only"
    assert len(app.get("download_button")) == 4
    assert app.session_state["ux_report_selection_" + record]["context"]["recording"] == record
    registry.save_analysis(record, "staging", {"fixture": True}, _saved_prediction("REM"))
    app.run()
    clean()
    assert app.radio(key="ux_report_scope_" + record).value == "review_selected_only"
    assert not app.get("download_button")
    assert any("source revisions changed" in item.value for item in app.warning)
    app.radio(key="ux_report_scope_" + record).set_value("review_full_evidence").run()
    clean()
    assert len(app.get("download_button")) == 4
