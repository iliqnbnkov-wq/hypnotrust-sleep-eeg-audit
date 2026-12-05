"""Independent expectations for development statistics and local evidence exports."""

import json

import pytest

from hypnotrust.studio.cap import decode_annotations, respiratory_endpoint_requirements
from hypnotrust.studio.cohort_analysis import QualityMask, aggregate, analyze_transitions
from hypnotrust.studio.findings import CATEGORIES, ensure_observations, explanation, findings, group_findings
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.reliability import evaluate, match_epochs
from hypnotrust.studio.report import build_report, findings_csv, html_report, json_report
from hypnotrust.studio.report_figures import pdf_report
from hypnotrust.studio.signal_io import open_edf, synthetic_edf
from hypnotrust.studio.sleep import recording_annotations


def test_matched_epoch_probability_order_calibration_scores_and_selective_queue():
    stages = ("N1", "Wake", "N2", "N3", "REM")
    epochs = [{"start": 0, "stage": "Wake", "review": False}, {"start": 30, "stage": "N1", "review": True},
              {"start": 60, "stage": "N3", "review": False}]
    product = {"epochs": epochs, "stage_order": stages,
               "probabilities": [[0.10, 0.90, 0, 0, 0], [0.55, 0.15, 0.30, 0, 0], [0, 0, 0, 1, 0]]}
    reference = [{"start": 0, "stage": "Wake"}, {"start": 30, "stage": "N2"}, {"start": 60, "stage": "Unknown"}]
    matched, status = match_epochs(reference, {"v2": product, "v3b": product})
    assert status["matched"] == 2 and status["unknown_reference"] == 1
    full = evaluate(matched["v2"], "v2", curve=True)
    assert full["accuracy"] == 0.5
    assert full["ece"] == pytest.approx((0.1 + 0.55) / 2)
    assert full["brier"] == pytest.approx((0.02 + 0.55**2 + 0.15**2 + 0.70**2) / 2)
    assert full["confusion"][2][1] == 1
    assert full["risk_coverage"][-1]["risk"] == 0.5
    selective = evaluate(matched["v2"], "v3")
    assert selective["coverage"] == 0.5 and selective["accuracy"] == 1
    assert selective["review_error_capture"] == 1


def test_equal_people_and_nights_not_equal_transition_counts():
    windows = []
    for participant, night, n, value, qa in (
        ("A", 1, 12, 4, "flagged"), ("A", 2, 1, 8, "clear"), ("B", 1, 1, 18, "clear"),
    ):
        for _ in range(n):
            windows.append({"participant": participant, "night": night, "k": 3, "direction": "N2→N3",
                            "channel": "Fpz-Cz", "relative_s": 0, "status": "usable", "qa": qa,
                            "delta_uv2": value, "relative_delta": value / 20})
    nights, people, cohort = aggregate(windows)
    by_method = {row["sensitivity"]: row for row in cohort}
    assert by_method["all"]["delta_uv2"] == 12  # mean of A=(4+8)/2 and B=18
    assert by_method["quality_clear"]["delta_uv2"] == 13  # mean of A=8 and B=18
    assert by_method["all"]["participants"] == 2
    assert len(nights) == 5 and len(people) == 4


def test_cohort_quality_overlap_gaps_and_missing_channel(tmp_path):
    registry = Registry(tmp_path / "studio")
    person = registry.register("FIXTURE")
    identifier = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    rec = registry.recordings()[0] | {"night": 1}
    labels = recording_annotations(registry, identifier)["epochs"]
    channel = rec["channels"][0]
    mask = QualityMask({"start": 0, "end": 360, "channels": [channel["index"]]},
                       [{"channel": 0, "start": 85, "end": 90}])
    values, transitions, coverage = analyze_transitions(
        open_edf(registry.raw_path(identifier)), rec | {"channels": [channel]}, labels, mask, half_window=20)
    assert {row["direction"] for row in transitions} == {"N2→N3", "N3→N2"}
    assert any(row["status"] == "missing_channel" for row in coverage)
    assert any(row["qa"] == "flagged" for row in values)
    assert mask.status(0, 90, 100) == "clear" and mask.status(1, 90, 100) == "unassessed"


def test_evidence_keeps_all_sources_and_human_review_and_exports_pdf(tmp_path):
    registry = Registry(tmp_path / "studio")
    person = registry.register("FIXTURE")
    identifier = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    recording = registry.recordings()[0]
    base = {"channel": 0, "value": 0.1, "threshold": {"limit": 0.4, "unit": "µV"}, "severity": "review"}
    first = registry.save_analysis(identifier, "quality", {"window": 5}, {"scan_start": 30, "scan_end": 35},
                                   [base | {"start": 30, "end": 35, "method": "flatline"}])
    second = registry.save_analysis(identifier, "deviations", {"threshold": 4.5}, {},
                                    [base | {"start": 33, "end": 38, "method": "deviation_rms"}])
    observation = ensure_observations(registry, recording)
    assert ensure_observations(registry, recording) == observation
    registry.review(registry.events(first)[0]["id"], "expert")
    data = findings(registry, recording)
    assert {row["analysis"] for row in data} == {first, second, observation}
    combined = [group for group in group_findings(data) if len(group["evidence"]) == 2]
    assert len(combined) == 1
    assert [row["start"] for row in combined[0]["evidence"]] == [30, 33]
    assert [g["id"] for g in group_findings(data)] == [g["id"] for g in group_findings(list(reversed(data)))]
    assert combined[0]["evidence"][0]["review_status"] == "expert"
    assert combined[0]["evidence"][0]["analysis_config"] == {"window": 5}
    assert combined[0]["evidence"][0]["reference"]["rule"] == "configured_threshold"
    assert "Measured" in explanation(combined[0]["evidence"][0], "en")
    assert "Измерена" in explanation(combined[0]["evidence"][0], "bg")

    report = build_report(registry, recording, recording_annotations(registry, identifier))
    assert report["coverage"]["analyzed_seconds"] == 5
    assert "ECG" in report["unavailable_channels"]
    assert report["stages"]["annotated"]["hypnogram"][0] == [0, 90, "N2"]
    assert len(report["selected_evidence"]) == 3 and all(row.get("trace") for row in report["selected_evidence"])
    for language, report_key in (("bg", "Интервали с доказателства"), ("en", "Evidence intervals")):
        html = html_report(report, language).decode("utf-8")
        assert report_key in html and "data:image/png;base64," in html
        assert pdf_report(report, language).startswith(b"%PDF-")
        assert json.loads(json_report(report, language))["findings"][0]["explanation"]
        assert findings_csv(report, language).startswith(b"\xef\xbb\xbf")
    assert all(row["category"] in CATEGORIES for row in data)


def test_cap_synthetic_schema_does_not_infer_expert_respiratory_labels():
    rows = [{"time": "23:59:50", "duration_s": 30, "event": "SLEEP-S2", "sleep_stage": "S2", "position": "left"},
            {"time": "00:00:20", "duration_s": 4, "event": "CAP-A2", "sleep_stage": "S2", "location": "C3-A2"},
            {"time": "00:00:30", "duration_s": 11, "event": "APNEA", "position": ""}]
    result = decode_annotations(rows, recording_clock="23:59:50", duration=90, source="remlogic_text")
    assert [r.kind for r in result] == ["stage", "cap_a", "unverified"]
    assert result[1].start == 30 and result[1].location == "C3-A2"
    assert result[2].start == 40 and result[2].position is None
    enough_sensors = [{"kind": "Airflow"}, {"kind": "Thoracic"}, {"kind": "SpO2"}]
    assert respiratory_endpoint_requirements(enough_sensors)["missing"] == ["aligned_expert_respiratory_events"]
    with pytest.raises(ValueError, match="cap_invalid_interval"):
        decode_annotations(rows, recording_clock="00:00:00", duration=90, source="wfdb_st")
