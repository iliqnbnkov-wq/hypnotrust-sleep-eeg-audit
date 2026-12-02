from dataclasses import asdict
import csv
from io import StringIO
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from hypnotrust.studio.i18n import translate
from hypnotrust.studio.n2n3_extension import (
    CHANNELS, DIRECTIONS, POST, PRE, contrasts, describe_people, participant_changes, participant_contrasts,
    recording_changes,
)
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.report import build_report, findings_csv, html_report, json_report
from hypnotrust.studio.report_figures import pdf_report
from hypnotrust.studio.review_budget import ReviewBudget, select_budget
from hypnotrust.studio.review_capabilities import assess_capabilities
from hypnotrust.studio.review_engine import GroupPolicy
from hypnotrust.studio.review_experiment import SEEDS, compare_epochs, epoch_orders, error_metrics, matching_candidates
from hypnotrust.studio.review_explanation import describe_evidence
from hypnotrust.studio.review_priority import PriorityPolicy
from hypnotrust.studio.review_signals import source_fingerprint, window_response
from hypnotrust.studio.review_store import (
    build_groups, evidence_detail, evidence_revisions, ranked_groups, save_group_review, saved_group_reviews,
)
from hypnotrust.studio.signal_io import synthetic_edf


@pytest.fixture
def recording(tmp_path):
    registry = Registry(tmp_path / "specialist")
    who = registry.register("SIM-REVIEW", "Synthetic")
    identifier = registry.import_recording(who, "synthetic.edf", synthetic_edf(), "synthetic")
    rec = registry.recordings()[0]
    ev = {"channel": 0, "method": "flatline", "value": 0, "threshold": {"limit": 0.4, "unit": "µV"},
          "severity": "review"}
    registry.save_analysis(identifier, "quality", {"channel_ids": [0]},
                           {"scan_start": 0, "scan_end": 90, "features": [{"large": "excluded"}]},
                           [ev | {"start": 0, "end": 5}, ev | {"start": 30, "end": 40}])
    return registry, rec


def test_analysis_capabilities_and_short_signal_contract(recording, monkeypatch):
    registry, rec = recording
    result = assess_capabilities(registry, rec)
    assert len(result["checks"]) == 11
    checks = result["checks"]
    assert checks["eeg_visualization"]["status"] == checks["spectral_analysis"]["status"] == "supported"
    assert checks["statistical_deviations"]["status"] == "partial"
    assert checks["respiratory_event_evaluation"]["status"] == "unavailable"
    assert "aligned_expert_respiratory_events" in checks["respiratory_event_evaluation"]["reasons"]
    assert all(v["reasons"] for v in checks.values())

    response = window_response(registry, rec, 7.25, 9.50, (0,), max_points=100)
    trace = response["channels"][0]
    assert response["time_base"] == "elapsed_seconds"
    assert trace["sample_count"] == 225 and len(trace["elapsed_s"]) <= 100
    assert trace["elapsed_s"][0] == pytest.approx(7.25) and trace["elapsed_s"][-1] < 9.5
    assert trace["spectrum"] and trace["unit"] == "µV"

    no_eeg = rec | {"channels": [ch for ch in rec["channels"] if ch["kind"] not in {"EEG", "SpO2"}]}
    decisions = assess_capabilities(registry, no_eeg)["checks"]
    assert decisions["spectral_analysis"]["status"] == decisions["oxygen_analysis"]["status"] == "unavailable"
    assert decisions["sleep_inference"]["status"] == "unavailable"

    before = source_fingerprint(registry, rec)
    registry.raw_path(rec["id"]).write_bytes(synthetic_edf(variant=1).getvalue())
    with pytest.raises(ValueError, match="review_source_unverified"):
        window_response(registry, rec, 0, 5, (0,), fingerprint=before)
    monkeypatch.setattr(registry, "raw_path", lambda _: pytest.fail("Protected path was requested"))
    scoped = assess_capabilities(registry, rec | {"participant": "SC409"})
    assert all(entry["reasons"] == ["protected_recording"] for entry in scoped["checks"].values())


def test_epoch_capture_comparisons_and_no_label_ranking():
    staged = [{"start": i*30, "stage": "N2", "confidence": confidence, "entropy": 1-confidence, "margin": confidence}
              for i, confidence in enumerate([0.6, 0.8, 0.5, 0.9])]
    reference = [{"start": i*30, "stage": label} for i,label in enumerate(["N2","N3","N3","Unknown"])]
    candidates = matching_candidates(reference, staged, {"participant":"p", "recording":"r", "night":1}, 120)
    assert len(candidates) == 3 and sum(row["error"] for row in candidates) == 2
    orders = epoch_orders(candidates)
    altered = epoch_orders([row | {"error": not row["error"]} for row in candidates])
    assert len(orders) == 3 + len(SEEDS)
    assert {key:[r["start"] for r in rows] for key,rows in orders.items()} == {
        key:[r["start"] for r in rows] for key,rows in altered.items()}
    budgets, people, curve = compare_epochs(candidates)
    chosen = next(row for row in budgets if row["approach"] == "confidence" and row["kind"] == "percent"
                  and row["amount"] == 20)
    assert chosen["reviewed_epochs"] == chosen["reviewed_errors"] == 1
    assert chosen["unique_seconds"] == 30 and chosen["error_capture"] == 0.5
    assert chosen["retained_accuracy"] == 0.5 and chosen["errors_remaining"] == 1
    assert people and curve
    assert error_metrics(10, 4, 3, 2)["retained_accuracy"] == 5 / 7
    assert error_metrics(10, 4, 10, 4)["retained_risk"] is None
    with pytest.raises(ValueError, match="invalid_stage_grid"):
        matching_candidates(reference, staged + [staged[0]], {"participant":"p","recording":"r"}, 120)


def _selection(groups, rec, revisions):
    selected, budget = select_budget(groups[:1], ReviewBudget("count", 1))
    return {"schema": "ht-review-selection/1", "recording": rec["id"], "revisions": revisions,
            "grouping": asdict(GroupPolicy()), "priority": asdict(PriorityPolicy()), "filters": {},
            "budget": budget, "selected_ids": [selected[0]["id"]]}


def test_bilingual_review_reports_share_scope_and_temporal_values(recording):
    registry, rec = recording
    revisions = evidence_revisions(registry, rec["id"])
    groups = ranked_groups(build_groups(registry, rec), {})
    assert "features" not in registry.latest(rec["id"], report_projection=True)["quality"]["result"]
    full = build_report(registry, rec)
    save_group_review(registry, groups[0], "interesting", "<script>notes</script>", "operator change")
    selected = build_report(registry, rec, review_selection=_selection(groups, rec, revisions))
    assert full["review"]["original_entries"] == selected["review"]["original_entries"] == 2
    assert full["review"]["unique_seconds"] == 15
    assert selected["review"]["unique_seconds"] == groups[0]["end"] - groups[0]["start"]
    assert len(selected["findings"]) == selected["review"]["selected_groups"] == 1
    assert selected["review"]["groups"][0]["human_review"]["correction"] == "operator change"
    for language in ("bg", "en"):
        export = json.loads(json_report(selected, language))
        table = list(csv.DictReader(StringIO(findings_csv(selected, language).decode("utf-8-sig"))))
        summary = table[0]
        html = html_report(selected, language).decode()
        assert len(table) == 2
        assert int(summary[translate(language, "review_original_total")]) == export["review"]["original_entries"]
        assert float(summary[translate(language, "review_unique_s")]) == export["review"]["unique_seconds"]
        assert translate(language, "review_scope_selected_note") in html
        assert "&lt;script&gt;notes&lt;/script&gt;" in html and "<script>" not in html
        assert pdf_report(selected, language).startswith(b"%PDF-")
        detailed = evidence_detail(registry, rec, groups[0])[0]
        text = describe_evidence(detailed | {"value": None, "unit": None}, groups[0], language)
        assert translate(language, "review_measurement") in text and "0.4" in text
    with pytest.raises(ValueError, match="review_selection_stale"):
        build_report(registry, rec, review_selection=_selection(groups, rec, {}))


def test_matched_n2n3_keeps_participants_independent_units():
    source = []
    for person, night, magnitude in (("A",1,2),("A",2,4),("B",1,10)):
        for direction in DIRECTIONS:
            for channel in CHANNELS:
                for t in sorted(PRE | POST):
                    value = 20 + (magnitude if t in POST else 0)
                    if direction == DIRECTIONS[1]:
                        value = 40 - (2*magnitude if t in POST else 0)
                    if channel == CHANNELS[1]:
                        value /= 2
                    source.append({"participant":person,"night":night,"k":3,"sensitivity":"all","direction":direction,
                                   "channel":channel, "relative_s":t,"delta_uv2":value,"relative_delta":value/50,
                                   "transitions":1})
    changes, missing = recording_changes(source, {("A",1),("A",2),("B",1)})
    assert len(changes) == 12 and missing > 0
    people = participant_changes(changes)
    summaries = describe_people(people, ("k","sensitivity","direction","channel"))
    key = next(x for x in summaries if x["direction"]==DIRECTIONS[0] and x["channel"]==CHANNELS[0])
    assert key["participants"] == 2 and key["delta_uv2_median"] == (3+10)/2
    pairs = participant_contrasts(contrasts(changes))
    night = [row for row in pairs if row["contrast"] == "night_2_1"]
    assert {row["participant"] for row in night} == {"A"}
    assert next(row for row in night if row["channel"] == CHANNELS[0] and row["direction"] == DIRECTIONS[0])["delta_uv2"] == 2
    with pytest.raises(ValueError, match="outside_development"):
        recording_changes(source + [source[0] | {"participant":"SC410"}], {("A",1),("A",2),("B",1)})


def test_specialist_workspace_persists_group_review_and_selects_report(recording, monkeypatch, caplog):
    registry, rec = recording
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(registry.root))
    app = AppTest.from_file(Path(__file__).resolve().parents[2] / "app" / "studio.py", default_timeout=60).run()
    app.sidebar.button(key="nav_findings").click().run()
    assert not app.exception
    assert len(app.get("plotly_chart")) >= 3
    decision = next(w for w in app.selectbox if w.label == "Group decision")
    decision.set_value("further")
    next(w for w in app.text_area if w.label == "Human correction").set_value("Check adjacent window")
    next(w for w in app.button if w.label == "Save group decision").click().run()
    assert not app.exception
    persisted = saved_group_reviews(registry, rec["id"])
    assert [row["status"] for row in persisted.values()] == ["further"]
    assert next(iter(persisted.values()))["correction"] == "Check adjacent window"
    next(w for w in app.button if w.label == "Save this selection for the report").click().run()
    next(w for w in app.button if w.label == "Open the saved selection in Report").click().run()
    assert app.sidebar.selectbox(key="active_recording").value == rec["id"]
    assert next(w for w in app.radio if w.label == "Report scope").value == "review_selected_only"
    assert not app.exception and len(app.get("download_button")) == 4
    app.sidebar.button(key="nav_findings").click().run()
    next(w for w in app.button if w.label == translate("en", "open_lab")).click().run()
    assert app.session_state["studio_page"] == "lab"
    assert app.number_input(key=f"lab_{rec['id']}_start").value == persisted[next(iter(persisted))]["snapshot"]["start"]
    assert not app.exception and not app.error
    assert "created with a default value" not in caplog.text
