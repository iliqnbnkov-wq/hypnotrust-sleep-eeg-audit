"""Verify the archive contract with local synthetic report data."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from hypnotrust.studio.registry import Registry
from hypnotrust.studio.report import findings_csv, html_report, json_report, render_report, with_report_provenance
from hypnotrust.studio.report_figures import pdf_report
from hypnotrust.studio.report_integrity import ReportIntegrityError, load_report_archive, verify_report_integrity
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.signal_io import synthetic_edf


FORMATS = {"json": json_report, "csv": findings_csv, "html": html_report, "pdf": pdf_report}


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    registry = Registry(tmp_path_factory.mktemp("archive-integrity"))
    participant = registry.register("SIM-ARCHIVE", "Synthetic")
    recording = registry.import_recording(participant, "synthetic-archive.edf", synthetic_edf(), "synthetic")
    registry.save_analysis(recording, "quality", {"channel_ids": [0]}, {"scan_start": 0, "scan_end": 360}, [{
        "channel": 0, "method": "flatline", "start": 10, "end": 15, "value": 0.1,
        "threshold": {"limit": 0.4, "unit": "µV"}, "severity": "review",
    }])
    backend = ReviewBackend(registry)
    context = backend.context(recording)
    selection = backend.queue(context, ReviewBudget("count", 1))["selection"]
    group, = selection["selected_ids"]
    prior = backend.decide(context, group, "further", expected_revision=None, notes="Original decision")
    snapshot = backend.capture_report(context, selection=selection)
    backend.decide(context, group, "interesting", expected_revision=prior, notes="Later decision")
    return {
        "immutable_snapshot": backend.prepare_report(context, snapshot=snapshot),
        "current_review": backend.prepare_report(context, selection=selection),
    }


@pytest.mark.parametrize("mode", ("immutable_snapshot", "current_review"))
def test_archived_documents_match_original_export_bytes(reports, mode):
    original = reports[mode]
    without_identifier = deepcopy(original)
    identifier = without_identifier["report_provenance"].pop("report_id")
    reference = json.dumps(without_identifier, ensure_ascii=False, allow_nan=False,
                           sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert sha256(reference).hexdigest() == identifier
    expected = {(format, language): render_report(original, format, language, reproducible_pdf=True)
                for format in FORMATS for language in ("bg", "en")}

    bg = load_report_archive(expected["json", "bg"], expected_report_id=identifier)
    en = load_report_archive(expected["json", "en"].decode("utf-8"), expected_report_id=identifier)
    assert bg == en == json.loads(json.dumps(original))
    for (format, language), content in expected.items():
        report = bg if language == "en" else en
        assert render_report(report, format, language, reproducible_pdf=True,
                             expected_report_id=identifier) == content


def _update_field(report, path, value):
    for key in path[:-1]:
        report = report[key]
    report[path[-1]] = value


@pytest.mark.parametrize(("path", "changed"), (
    (("recording", "duration"), 370.0),
    (("findings", 0, "value"), 3.2),
    (("findings", 0, "limitations"), "changed scientific limitation"),
    (("selected_evidence", 0, "trace", "values", 0), 222.0),
    (("review", "groups", 0, "human_review", "notes"), "Changed specialist decision"),
    (("report_provenance", "decision_revision_cutoff"), 4),
    (("report_provenance", "metric_definitions", "review_coverage"), "changed/2"),
    (("recording", "report_id"), "a field outside the excluded provenance identifier"),
))
def test_changed_canonical_fields_fail_loading_and_all_renderers(reports, path, changed):
    original = reports["immutable_snapshot"]
    damaged = deepcopy(original)
    _update_field(damaged, path, changed)
    export = json.loads(json_report(original, "en"))
    _update_field(export, path, changed)
    with pytest.raises(ReportIntegrityError, match="^report_integrity_mismatch$"):
        load_report_archive(json.dumps(export))
    for format, renderer in FORMATS.items():
        with pytest.raises(ReportIntegrityError, match="^report_integrity_mismatch$"):
            render_report(damaged, format, "bg", reproducible_pdf=True)
        with pytest.raises(ReportIntegrityError, match="^report_integrity_mismatch$"):
            renderer(damaged, "en")
    with pytest.raises(ReportIntegrityError, match="^report_integrity_mismatch$"):
        with_report_provenance(damaged, captured_at=original["report_provenance"]["captured_at"])
    assert damaged["report_provenance"]["report_id"] == original["report_provenance"]["report_id"]


@pytest.mark.parametrize(("change", "error"), (
    ("missing identifier", "report_archive_unverifiable"),
    ("legacy without provenance", "report_archive_unverifiable"),
    ("legacy schema", "report_archive_unverifiable"),
    ("altered identifier", "report_integrity_mismatch"),
    ("malformed identifier", "report_integrity_invalid_id"),
    ("null identifier", "report_integrity_invalid_id"),
))
def test_missing_or_changed_identifier_is_never_reissued(reports, change, error):
    report = deepcopy(reports["immutable_snapshot"])
    if change == "missing identifier":
        report["report_provenance"].pop("report_id")
    elif change == "legacy without provenance":
        report.pop("report_provenance")
    elif change == "legacy schema":
        report["schema"] = "hypnotrust-studio-report/1"
    else:
        report["report_provenance"]["report_id"] = {
            "altered identifier": "0" * 64,
            "malformed identifier": "not-a-hash",
            "null identifier": None,
        }[change]
    stored = json.dumps(report)
    with pytest.raises(ReportIntegrityError, match=f"^{error}$"):
        load_report_archive(stored)
    with pytest.raises(ReportIntegrityError, match=f"^{error}$"):
        render_report(report, "json", "en")
    with pytest.raises(ReportIntegrityError, match=f"^{error}$"):
        with_report_provenance(report, captured_at="2026-12-05T00:00:00+00:00")
    assert json.dumps(report) == stored


def test_trusted_identifier_binds_an_independently_valid_archive(reports):
    frozen, current = reports["immutable_snapshot"], reports["current_review"]
    trusted = frozen["report_provenance"]["report_id"]
    current_export = json_report(current, "en")
    assert verify_report_integrity(load_report_archive(current_export)) == current["report_provenance"]["report_id"]
    assert verify_report_integrity(frozen, expected_report_id=trusted.upper()) == trusted
    with pytest.raises(ReportIntegrityError, match="^report_integrity_expected_mismatch$"):
        load_report_archive(current_export, expected_report_id=trusted)
    for format in FORMATS:
        with pytest.raises(ReportIntegrityError, match="^report_integrity_expected_mismatch$"):
            render_report(current, format, "bg", expected_report_id=trusted)
    with pytest.raises(ReportIntegrityError, match="^report_integrity_invalid_expected_id$"):
        load_report_archive(current_export, expected_report_id="not a SHA-256")


def test_language_specific_fields_are_regenerated_and_scientific_fields_restored(reports):
    original = reports["immutable_snapshot"]
    export = json.loads(json_report(original, "en"))
    assert export["findings"][0]["limitations"] == original["findings"][0]["limitations"]
    export["language"] = "wrong"
    export["limitations"] = "Display-only text"
    export["review_actions"] = ["Display-only text"]
    export["findings"][0]["explanation"] = "Display-only text"
    restored = load_report_archive(json.dumps(export))
    assert restored["findings"][0]["limitations"] == original["findings"][0]["limitations"]
    assert json_report(restored, "bg") == json_report(original, "bg")


def test_export_with_duplicate_member_or_nonstandard_constant_fails_closed(reports):
    report = reports["immutable_snapshot"]
    identifier = report["report_provenance"]["report_id"]
    valid = json_report(report, "en").decode("utf-8")
    duplicate = valid.replace('"report_id":', f'"report_id": "{identifier}", "report_id":', 1)
    nonstandard = valid.replace('"language": "en"', '"language": NaN', 1)
    assert duplicate != valid and nonstandard != valid
    for data in (duplicate, nonstandard):
        with pytest.raises(ReportIntegrityError, match="^report_archive_invalid$"):
            load_report_archive(data)


@pytest.mark.parametrize("invalid", ('[1,2]', b"\xff", '{"findings":[null]}'))
def test_malformed_archive_fails_closed(invalid):
    with pytest.raises(ReportIntegrityError, match="^report_archive_invalid$"):
        load_report_archive(invalid)
