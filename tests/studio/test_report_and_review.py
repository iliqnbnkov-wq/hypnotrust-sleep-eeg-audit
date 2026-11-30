import json

from hypnotrust.studio.i18n import translate
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.report import build_report, findings_csv, html_report, json_report
from hypnotrust.studio.signal_io import synthetic_edf


def test_persisted_review_and_bilingual_traceable_reports(tmp_path):
    registry = Registry(tmp_path / "store")
    person = registry.register("DEMO-1", "Synthetic")
    identifier = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    committed = registry.save_analysis(
        identifier, "quality", {"window": 5}, {"flag_count": 1, "scan_start": 0, "scan_end": 35},
        [{"channel": 0, "start": 30, "end": 35, "method": "flatline", "value": 0,
          "threshold": {"limit": 0.4, "unit": "µV"}, "severity": "review"}],
    )
    event = registry.events(committed)[0]
    assert event["review_status"] == "unreviewed"
    registry.review(event["id"], "reviewed", "Initial")
    registry.review(event["id"], "artifact", "=<script>alert(1)</script>")
    persistent = Registry(tmp_path / "store")
    assert [r["status"] for r in persistent.review_history(event["id"])] == ["artifact", "reviewed"]
    report = build_report(persistent, persistent.recordings()[0])
    row = report["findings"][0]
    assert row["recording"] == identifier and row["analysis"] == committed
    assert row["channel"] == "EEG Fpz-Cz" and row["start"] == 30 and row["end"] == 35
    assert row["review_status"] == "artifact"
    assert report["missing"] == ["spectral", "deviations", "sleep", "uncertainty"]
    for language in ("bg", "en"):
        document = html_report(report, language).decode()
        assert f'lang=\'{language}\'' in document
        assert translate(language, "scientific_limits") in document
        assert "<script>" not in document and "&lt;script&gt;" in document
        exported = json.loads(json_report(report, language))
        assert exported["findings"][0]["value"] == 0
        assert exported["language"] == language
        assert "'=<script>" in findings_csv(report, language).decode("utf-8-sig")
    assert translate("bg", "lab") == "ЕЕГ лаборатория"
    assert translate("en", "lab") == "EEG Signal Laboratory"
