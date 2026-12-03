"""Synthetic end-to-end verification for the unified Workstation."""

import csv
from io import StringIO
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from hypnotrust.studio.i18n import translate
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.signal_io import synthetic_edf


APP = Path(__file__).resolve().parents[3] / "app" / "studio_ux.py"


def seed_unified_registry(registry: Registry) -> tuple[str, str]:
    participant = registry.register("SIM-UNIFIED", "Synthetic")
    primary = registry.import_recording(participant, "synthetic-primary.edf", synthetic_edf(), "synthetic")
    other = registry.import_recording(participant, "synthetic-other.edf", synthetic_edf(variant=1), "synthetic")
    prediction = {
        "source": "predicted", "provenance": {"model": "deterministic synthetic fixture"},
        "epochs": [{"start": epoch * 30, "stage": "N1", "confidence": 0.8, "entropy": 0.2,
                    "margin": 0.6, "review": False} for epoch in range(12)],
    }
    registry.save_analysis(primary, "staging", {}, prediction)
    flags = [{"channel": 0, "method": "flatline", "start": 30, "end": 55, "value": 0.0,
              "threshold": {"limit": 0.4, "unit": "µV"}, "severity": "review"}]
    registry.save_analysis(primary, "quality", {"channel_ids": [0]},
                           {"scan_start": 0, "scan_end": 360}, flags)
    deviation = {"channel": 0, "method": "deviation_rms", "value": 6.0, "severity": "review",
                 "threshold": {"limit": 4, "unit": "robust z", "measured": 12, "measured_unit": "µV"}}
    registry.save_analysis(primary, "deviations", {}, {}, [
        deviation | {"start": 40, "end": 61}, deviation | {"start": 250, "end": 325},
    ])
    return primary, other


def test_synthetic_native_measurement_review_conflict_and_scoped_report(tmp_path, monkeypatch):
    root = tmp_path / "workstation"
    registry = Registry(root)
    primary, other = seed_unified_registry(registry)
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(root))
    app = AppTest.from_file(APP, default_timeout=90).run()

    def clean():
        assert not app.exception
        assert not app.error, [item.value for item in app.error]

    def go(view):
        app.sidebar.button(key="nav_" + view).click().run()
        clean()

    def plot(key):
        chart = next(c for c in app.get("plotly_chart") if c.proto.id.endswith("-" + key))
        return json.loads(chart.proto.spec)

    app.sidebar.selectbox(key="active_recording").set_value(primary).run()
    clean()
    go("lab")
    prefix = "lab_" + primary
    app.selectbox(key=prefix + "_source").set_value("compare").run()
    clean()
    waveform = plot("ux_lab_waveform")
    assert len({trace["name"] for trace in waveform["data"] if trace.get("line", {}).get("dash")}) == 2
    app.segmented_control(key=prefix + "_span_preset").set_value(5.0).run()
    app.button(key=prefix + "_nav_next_epoch").click().run()
    clean()
    assert plot("ux_lab_waveform")["layout"]["xaxis"]["range"] == [30, 35]
    measured = app.table[-1].value
    measurements = dict(zip(measured["Measurement"], measured["Measured value"]))
    assert float(measurements["Δt (s)"]) == 4.99
    assert float(measurements["Peak-to-peak (µV)"]) == 0.0

    go("findings")
    app.selectbox(key=f"ht007_{primary}_budget").set_value(("minutes", 1)).run()
    clean()
    backend = ReviewBackend(registry)
    context = backend.context(primary)
    queue = backend.queue(context, ReviewBudget("minutes", 1))
    assert queue["selection"]["budget"]["unique_seconds"] == 31
    assert len(queue["selection"]["selected_ids"]) == 2
    desired = next(group for group in queue["groups"] if group["start"] == 30)
    app.selectbox(key=f"ht007_{primary}_group").set_value(desired["id"]).run()
    clean()
    selected_evidence = app.session_state["ux_selected_evidence"]
    assert selected_evidence["group_review"] and selected_evidence["id"] == desired["id"]
    assert selected_evidence["priority_score"] == desired["priority"]["value"]
    assert "value" not in selected_evidence
    inspector, = [item.value for item in app.markdown if '<div class="ht-evidence-card">' in item.value]
    assert "Priority score" in inspector and "Measured value" not in inspector
    app.button(key="ht007_open_lab").click().run()
    clean()
    assert plot("ux_lab_waveform")["layout"]["xaxis"]["range"] == [30, 55]
    app.button(key="ht007_return_group").click().run()
    clean()

    group = desired["id"]
    key = "ht007_decision_" + group
    first = backend.decide(context, group, "further", expected_revision=None, notes="Concurrent synthetic decision")
    app.selectbox(key=key + "_status").set_value("artifact")
    app.text_area(key=key + "_notes").set_value("Synthetic inspection decision")
    next(button for button in app.button if button.label == "Save group decision").click().run()
    assert any("A newer decision was saved" in item.value for item in app.error)
    assert [row["id"] for row in backend.group(context, group)["history"]] == [first]
    app.selectbox(key=key + "_status").set_value("artifact")
    app.text_area(key=key + "_notes").set_value("Synthetic inspection decision")
    next(button for button in app.button if button.label == "Save group decision").click().run()
    clean()
    reloaded = ReviewBackend(Registry(root))
    history = reloaded.group(context, group)["history"]
    assert [row["status"] for row in history] == ["artifact", "further"]

    app.segmented_control(key="ux_top_language").set_value("bg").run()
    clean()
    assert app.segmented_control(key="ux_findings_source_mode_bg").value == "live"
    assert app.selectbox(key=f"ht007_{primary}_budget_bg").value == ("minutes", 1)
    assert app.selectbox(key=f"ht007_{primary}_group_bg").value == group
    assert any(item.label == "История на прегледа" for item in app.expander)

    app.button(key="ht007_open_report").click().run()
    clean()
    assert len(app.get("download_button")) == 4
    snapshot = app.session_state["ht007_report_" + primary]
    report = json.loads(backend.report(snapshot.context, "json", "bg", snapshot=snapshot))
    assert report["language"] == "bg" and report["recording"]["dataset"] == "synthetic"
    assert report["report_provenance"]["mode"] == "immutable_snapshot"
    assert report["report_provenance"]["decision_revisions"][group] == history[0]["id"]
    assert report["review"]["scope"] == "review_selected_only"
    assert report["review"]["unique_seconds"] == 31
    assert {row["id"] for row in report["review"]["groups"]} == set(snapshot.selection["selected_ids"])
    assert {row["review_group"] for row in report["findings"]} == set(snapshot.selection["selected_ids"])
    assert report["stages"]["annotated"]["provenance"]["origin"] == "annotations_embedded"
    assert report["stages"]["predicted"]["provenance"]["model"] == "deterministic synthetic fixture"
    assert report["stages"]["predicted"]["provenance"]["origin"] == "saved_staging"
    staging_revision = context["analysis_revisions"]["staging"]
    assert report["stages"]["predicted"]["provenance"]["revision"] == staging_revision
    assert report["analyses"]["staging"]["id"] == staging_revision
    assert backend.hypnograms(context)["prediction"]["provenance"]["revision"] == staging_revision

    assert b"Saved stage prediction" in backend.report(snapshot.context, "html", "en", snapshot=snapshot)
    assert backend.report(snapshot.context, "pdf", "bg", snapshot=snapshot).startswith(b"%PDF-")
    csv_export = backend.report(snapshot.context, "csv", "en", snapshot=snapshot).decode("utf-8-sig")
    csv_rows = list(csv.DictReader(StringIO(csv_export)))
    assert csv_rows[0]["Dataset"] == "synthetic"

    app.sidebar.selectbox(key="active_recording").set_value(other).run()
    clean()
    assert app.radio(key=f"ht007_report_scope_{other}_False").value == "review_full_evidence"
    app.sidebar.selectbox(key="active_recording").set_value(primary).run()
    clean()
    registry.save_analysis(primary, "spectral", {}, {})
    app.run()
    clean()
    assert any(item.value == translate("bg", "report_snapshot_older") for item in app.warning)
    assert len(app.get("download_button")) == 4
    assert snapshot.prepare(snapshot.context)["report_provenance"] == report["report_provenance"]
    app.radio(key=f"ht007_report_version_{primary}_review_selected_only").set_value("current_review").run()
    clean()
    assert any("Доказателствата за записа са променени" in item.value for item in app.warning)
    assert not app.get("download_button")


def test_stale_review_form_does_not_save_a_superseded_group(tmp_path, monkeypatch):
    registry = Registry(tmp_path / "workstation")
    primary, _ = seed_unified_registry(registry)
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(registry.root))
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.sidebar.selectbox(key="active_recording").set_value(primary).run()
    app.sidebar.button(key="nav_findings").click().run()
    old_group = app.session_state["ux_selected_evidence"]["id"]
    backend = ReviewBackend(registry)
    old_context = backend.context(primary)
    registry.save_analysis(primary, "quality", {"channel_ids": [0]}, {"scan_start": 0, "scan_end": 360}, [])

    app.text_area(key=f"ht007_decision_{old_group}_notes").set_value("Stale synthetic decision")
    next(button for button in app.button if button.label == "Save group decision").click().run()

    assert not app.exception
    assert any("The recording evidence changed" in item.value for item in app.error)
    assert not backend.group(old_context, old_group)["history"]
    assert old_context != backend.context(primary)


@pytest.mark.parametrize("language", ("en", "bg"))
def test_review_controls_follow_valid_selection(tmp_path, monkeypatch, language):
    registry = Registry(tmp_path / "workstation")
    primary, _ = seed_unified_registry(registry)
    registry.set_setting("language", language)
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(registry.root))
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.sidebar.selectbox(key="active_recording").set_value(primary).run()
    app.sidebar.button(key="nav_findings").click().run()
    suffix = "_bg" if language == "bg" else ""
    lane_key = f"ht007_{primary}_lane{suffix}"
    app.selectbox(key=lane_key).set_value("technical").run()
    selected = app.session_state["ux_selected_evidence"]
    group_id = selected["id"]
    assert selected["method"] == "review_lane_technical"
    assert any(button.label == translate(language, "review_save_group") for button in app.button)
    app.selectbox(key=lane_key).set_value("respiratory").run()
    assert not app.exception and not app.error
    assert "ux_selected_evidence" not in app.session_state
    assert not any(button.key in {"ht007_open_lab", "ht007_open_report", f"ev_panel_jump_{group_id}"}
                   or button.label == translate(language, "review_save_group") for button in app.button)
    assert any(item.value == translate(language, "no_events") for item in app.info)

    app.selectbox(key=lane_key).set_value("technical").run()
    app.button(key="ht007_open_lab").click().run()
    assert app.session_state["ux_selected_evidence"]["id"] == group_id
    app.button(key="ht007_return_group").click().run()
    assert app.session_state["ux_selected_evidence"]["id"] == group_id
    app.button(key="ht007_open_report").click().run()
    assert not app.exception and not app.error
    version = app.radio(key=f"ht007_report_version_{primary}_review_selected_only")
    assert version.label == translate(language, "report_review_mode") and version.value == "immutable_snapshot"
    assert app.checkbox(key="ux_rep_pdf_immutable_snapshot").value is True
    assert app.session_state["ux_selected_evidence"]["id"] == group_id
    app.button(key="ht007_report_back").click().run()
    assert app.session_state["ux_selected_evidence"]["id"] == group_id
    app.button(key="ht007_open_lab").click().run()
    registry.save_analysis(primary, "quality", {"channel_ids": [0]},
                           {"scan_start": 0, "scan_end": 360}, [])
    app.run()
    assert not app.exception and not app.error
    assert "ux_selected_evidence" not in app.session_state
    assert all(button.key not in {"ht007_return_group", f"ev_panel_jump_{group_id}"} for button in app.button)


def test_standalone_finding_cannot_highlight_real_signal_timeline(tmp_path, monkeypatch):
    registry = Registry(tmp_path / "workstation")
    person = registry.register("SIM-LOCAL-EDF")
    recording = registry.import_recording(person, "fixture.edf", synthetic_edf(), "local")
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(registry.root))
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.sidebar.selectbox(key="active_recording").set_value(recording).run()
    app.sidebar.button(key="nav_findings").click().run()
    app.segmented_control(key="ux_findings_source_mode").set_value("synthetic_fixture").run()
    assert app.session_state["ux_selected_evidence"]["standalone_fixture"] is True
    app.sidebar.button(key="nav_lab").click().run()
    assert not app.exception
    assert "ux_selected_evidence" not in app.session_state
    chart = next(c for c in app.get("plotly_chart") if c.proto.id.endswith("-ux_lab_waveform"))
    spec = json.loads(chart.proto.spec)
    assert not any(shape.get("line", {}).get("dash") == "dot" for shape in spec["layout"].get("shapes", []))
    app.sidebar.button(key="nav_findings").click().run()
    app.text_input(key="ux_find_search").set_value("no matching synthetic evidence").run()
    assert not app.exception and not app.error
    assert "ux_selected_evidence" not in app.session_state
    assert all(button.key not in {"ux_find_prev_btn", "ux_find_next_btn"} for button in app.button)


def test_full_report_preview_keeps_saved_results_without_raw_edf(tmp_path, monkeypatch):
    registry = Registry(tmp_path / "workstation")
    primary, _ = seed_unified_registry(registry)
    registry.raw_path(primary).unlink()
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(registry.root))
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.sidebar.selectbox(key="active_recording").set_value(primary).run()
    app.sidebar.button(key="nav_report").click().run()
    assert not app.exception and not app.error
    assert len(app.get("download_button")) == 4
    assert any(translate("en", "recording_missing") in item.value for item in app.caption)
    assert any(item.value == "3" and item.label == translate("en", "flag_count") for item in app.metric)
    app.button(key="ht007_capture_review_full_evidence").click().run()
    assert not app.exception and not app.error
    assert app.radio(key=f"ht007_report_version_{primary}_review_full_evidence").value == "immutable_snapshot"
    snapshot = app.session_state["ht007_report_full_" + primary]
    assert snapshot.selection is None
    assert snapshot.prepare(snapshot.context)["review"]["scope"] == "review_full_evidence"
