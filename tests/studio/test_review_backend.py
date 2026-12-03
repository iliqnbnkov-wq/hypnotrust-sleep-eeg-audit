"""Synthetic checks for the Workstation backend and the scientific data it exposes."""

from io import BytesIO
import json
import os
import re
import subprocess
import sys

import edfio
import numpy as np
import pytest

from hypnotrust.studio.registry import Registry
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.review_store import build_groups, group_history, save_group_review
from hypnotrust.studio.signal_io import synthetic_edf
from hypnotrust.studio.spectral import band_power


def _prediction(stage):
    return {"source": "predicted", "epochs": [
        {"start": i * 30, "stage": stage, "confidence": 0.8, "entropy": 0.2, "margin": 0.6, "review": False}
        for i in range(12)
    ], "provenance": {"model": "synthetic"}}


def _companion():
    target = BytesIO()
    edfio.Edf([], annotations=[edfio.EdfAnnotation(0, 360, "Sleep stage 3")]).write(target)
    target.seek(0)
    return target


@pytest.fixture
def trial(tmp_path):
    registry = Registry(tmp_path / "backend")
    p = registry.register("SIM-BACKEND", "Synthetic")
    first = registry.import_recording(p, "synthetic.edf", synthetic_edf(), "synthetic")
    second = registry.import_recording(p, "other.edf", synthetic_edf(variant=1), "synthetic")
    evidence = {"channel": 0, "method": "deviation_rms", "value": 6.0, "severity": "review",
                "threshold": {"limit": 4, "unit": "robust z", "measured": 12, "measured_unit": "µV"}}
    registry.save_analysis(first, "deviations", {}, {}, [evidence | {"start": 10.0, "end": 20.0},
                                                       evidence | {"start": 60.0, "end": 65.0}])
    registry.save_analysis(first, "staging", {}, _prediction("N2"))
    registry.save_analysis(first, "spectral", {"coverage": {"scan_start": 0, "scan_end": 360}},
                           {"bands": [{"channel": 0, "band": "delta", "metric": "band_power",
                                       "unit": "µV²", "windows": 12, "median": 12.5}]})
    return registry, ReviewBackend(registry), first, second


def test_context_pins_reference_and_model_separately(trial):
    registry, backend, first, second = trial
    annotation = registry.attach_annotations(first, "hypogr.edf", _companion(), confirmed=True)
    foreign = registry.attach_annotations(second, "hypogr.edf", _companion(), confirmed=True)
    context = backend.context(first)
    assert context["participant"] == "SIM-BACKEND" and context["annotation_revision"] == annotation
    view = backend.hypnograms(context, 59.5, 90.0)
    assert view["epoch_s"] == 30
    assert [row["start"] for row in view["reference"]["epochs"]] == [30, 60]
    assert {row["stage"] for row in view["reference"]["epochs"]} == {"N3"}
    assert {row["stage"] for row in view["prediction"]["epochs"]} == {"N2"}
    assert view["reference"]["source"] == "annotated"
    assert view["reference"]["provenance"]["origin"] == "annotations_companion"
    assert view["prediction"]["source"] == "predicted"
    assert view["prediction"]["provenance"]["revision"] == context["evidence_revisions"]["staging"]
    with pytest.raises(ValueError, match="review_invalid_revisions"):
        backend.hypnograms(context | {"annotation_revision": foreign}, 60, 90)
    registry.save_analysis(first, "staging", {}, _prediction("N1"))
    assert backend.hypnograms(context, 60, 90)["prediction"]["epochs"][0]["stage"] == "N2"
    assert backend.hypnograms(backend.context(first), 60, 90)["prediction"]["epochs"][0]["stage"] == "N1"
    with pytest.raises(ValueError, match="review_context_stale"):
        backend.report(context, "json", "en")


def test_foreign_failed_and_wrong_kind_revisions_are_rejected(trial, monkeypatch):
    registry, backend, first, second = trial
    context = backend.context(first)
    own = context["evidence_revisions"]
    other_quality = registry.save_analysis(second, "quality", {"channel_ids": [0]}, {"scan_start": 0, "scan_end": 90})
    failed = registry.save_analysis(first, "quality", {}, {}, status="failed")
    for invalid in (other_quality, failed, own["staging"]):
        with pytest.raises(ValueError, match="review_invalid_revisions"):
            build_groups(registry, registry.recording(first), revisions=own | {"quality": invalid})
    assert build_groups(registry, registry.recording(first), revisions=own)[0]["quality"] == "unassessed"
    spectrum = backend.spectral_summary(context)
    assert spectrum["source"] == "measured" and spectrum["result"]["bands"][0]["unit"] == "µV²"
    foreign = registry.save_analysis(second, "spectral", {}, {})
    with pytest.raises(ValueError, match="review_invalid_revisions"):
        backend.spectral_summary(context | {"analysis_revisions": {"spectral": foreign}})
    monkeypatch.setattr(registry, "raw_path", lambda _: pytest.fail("Unexpected raw file access"))
    with pytest.raises(ValueError, match="protected_recording"):
        backend.context("SC409")
    with pytest.raises(ValueError, match="review_invalid_context"):
        backend.signal({"recording": first, "recording_sha256": "0" * 64, "start": 0, "end": 1,
                        "channel_indices": (0,)})


def test_review_window_half_open_timestamps_and_no_sample_channel(trial):
    _, backend, first, _ = trial
    context = backend.context(first)
    window = backend.signal({"recording": first, "recording_sha256": context["recording_sha256"],
                              "start": 0.002, "end": 0.017, "channel_indices": (0, 5)})
    eeg, slow = window["channels"]
    assert eeg["elapsed_s"] == [0.01] and eeg["sample_count"] == 1
    assert slow["fs_hz"] == 1 and slow["sample_count"] == 0
    assert slow["elapsed_s"] == slow["values"] == [] and slow["valid_fraction"] is None


def test_native_voltage_and_spectral_power_survive_preview_decimation(tmp_path):
    registry = Registry(tmp_path / "units")
    who = registry.register("SIM-UNITS", "Synthetic")
    target = BytesIO()
    signal = 0.02 * np.sin(2 * np.pi * 2 * np.arange(800) / 100)
    channel = edfio.EdfSignal(signal, 100, label="EEG Fpz-Cz", physical_dimension="mV", physical_range=(-0.05, 0.05))
    edfio.Edf([channel], data_record_duration=1).write(target)
    target.seek(0)
    identifier = registry.import_recording(who, "voltage.edf", target, "synthetic")
    backend = ReviewBackend(registry)
    request = {"recording": identifier, "recording_sha256": backend.context(identifier)["recording_sha256"],
               "start": 0, "end": 8, "channel_indices": (0,), "max_points": 32}
    display = backend.signal(request)["channels"][0]
    native = backend.signal(request | {"sampling": "native"})["channels"][0]
    assert len(display["values"]) == 32 and len(native["values"]) == 800
    assert native["sample_count"] == display["sample_count"] == 800
    assert native["native_unit"] == "mV" and native["unit"] == "µV" and native["fs_hz"] == 100
    assert np.std(native["values"]) == pytest.approx(20 / np.sqrt(2), abs=0.002)
    assert native["spectrum"] == display["spectrum"]
    assert native["spectrum"]["density_unit"] == "µV²/Hz" and native["spectrum"]["delta_unit"] == "µV²"
    assert native["spectrum"]["delta_uv2"] == pytest.approx(200, abs=0.04)


def test_review_queue_detail_revision_conflict_and_scoped_report(trial):
    registry, backend, first, _ = trial
    context = backend.context(first)
    queued = backend.queue(context, ReviewBudget("minutes", 0.25), limit=1, lane="deviation")
    selection = queued["selection"]
    assert len(queued["groups"]) == 1 and selection["budget"]["selected_groups"] == 2
    assert selection["budget"]["unique_seconds"] == 15
    identifier = selection["selected_ids"][0]
    before = backend.group(context, identifier)["group"]
    assert "evidence" not in queued["groups"][0] and before["evidence"][0]["unit"] == "µV"
    with pytest.raises(ValueError, match="review_invalid_snapshot"):
        save_group_review(registry, before | {"start": before["start"] - 1}, "artifact")
    state = backend.decide(context, identifier, "further", expected_revision=None, notes="review note")
    with pytest.raises(ValueError, match="review_conflict"):
        backend.decide(context, identifier, "artifact", expected_revision=None)
    assert [item["id"] for item in group_history(registry, identifier)] == [state]
    newer = backend.decide(context, identifier, "interesting", expected_revision=state, correction="second revision")
    detail = backend.group(context, identifier)
    assert detail["group"]["human_review"]["revision"] == newer
    assert detail["group"]["evidence"] == before["evidence"]
    assert [item["id"] for item in detail["history"]] == [newer, state]
    export = json.loads(backend.report(context, "json", "en", selection=selection))
    assert export["review"]["unique_seconds"] == 15 and export["review"]["selected_groups"] == 2
    changed = selection | {"budget": selection["budget"] | {"budget": {"kind": "count", "amount": 1,
                                                                          "scope": "recording"}}}
    with pytest.raises(ValueError, match="review_selection_stale"):
        backend.report(context, "json", "en", selection=changed)


def test_frozen_report_keeps_groups_metrics_and_decisions_after_new_evidence(trial, monkeypatch):
    registry, backend, first, second = trial
    annotation = registry.attach_annotations(first, "companion.edf", _companion(), confirmed=True)
    context = backend.context(first)
    selection = backend.queue(context, ReviewBudget("count", 1))["selection"]
    group_id, = selection["selected_ids"]
    member = backend.group(context, group_id)["group"]["evidence"][0]["id"]
    before_first_review = backend.capture_report(context, selection=selection)
    assert before_first_review.prepare(context)["report_provenance"]["decision_revisions"] == {group_id: None}
    old_revision = backend.decide(context, group_id, "further", expected_revision=None, notes="Original review")
    registry.review(member, "reviewed", "Original evidence review")
    event_revision = registry.review_history(member)[0]["id"]
    snapshot = backend.capture_report(context, selection=selection)
    prepared = backend.prepare_report(context, snapshot=snapshot)
    manifest = prepared["report_provenance"]
    assert manifest["mode"] == "immutable_snapshot"
    assert manifest["captured_at"].endswith("+00:00")
    assert manifest["analysis_revisions"] == context["analysis_revisions"]
    assert manifest["evidence_revisions"] == context["evidence_revisions"]
    assert manifest["annotation_revision"] == annotation
    assert manifest["selected_group_ids"] == [group_id]
    assert manifest["decision_revisions"] == {group_id: old_revision}
    assert manifest["decision_revision_cutoff"] == old_revision
    assert manifest["event_decision_revisions"] == {member: event_revision}
    assert manifest["metric_definitions"]["review_coverage"] == "recording-interval-union-30s-epochs/1"
    assert prepared["selected_evidence"][0]["trace"]["unit"] == "µV"

    frozen_exports = {
        (format, language): backend.report(context, format, language, snapshot=snapshot, reproducible_pdf=True)
        for language in ("bg", "en") for format in ("json", "html", "csv", "pdf")
    }
    new_revision = backend.decide(context, group_id, "interesting", expected_revision=old_revision,
                                  notes="Subsequent review")
    registry.review(member, "artifact", "Subsequent evidence review")
    current = json.loads(backend.report(context, "json", "en", selection=selection))
    current_manifest = current["report_provenance"]
    assert current_manifest["mode"] == "current_review"
    assert current_manifest["report_id"] != manifest["report_id"]
    assert current_manifest["decision_revisions"] == {group_id: new_revision}
    assert current_manifest["decision_revision_cutoff"] == new_revision
    assert current_manifest["event_decision_revisions"] == {member: registry.review_history(member)[0]["id"]}
    assert current["review"]["groups"][0]["review_status"] == "interesting"
    assert current["findings"][0]["review_notes"] == "Subsequent evidence review"

    registry.save_analysis(first, "staging", {}, _prediction("N1"))
    assert backend.context(first) != context
    with pytest.raises(ValueError, match="report_snapshot_context_mismatch"):
        backend.report(backend.context(first), "json", "en", snapshot=snapshot)
    with pytest.raises(ValueError, match="report_snapshot_context_mismatch"):
        backend.report(backend.context(second), "json", "en", snapshot=snapshot)
    with pytest.raises(ValueError, match="report_snapshot_context_mismatch"):
        backend.report(context, "json", "en", snapshot=snapshot, selection=selection)

    # Mutating caller-owned values and later registry reads cannot change a frozen report.
    prepared["report_provenance"]["metric_definitions"].clear()
    snapshot.context["evidence_revisions"].clear()
    snapshot.selection["selected_ids"].clear()
    monkeypatch.setattr(registry, "connect", lambda: pytest.fail("Frozen rendering must be self-contained"))
    for (format, language), original in frozen_exports.items():
        assert backend.report(context, format, language, snapshot=snapshot, reproducible_pdf=True) == original
        if format != "pdf":
            assert current_manifest["report_id"].encode() not in original
    assert json.loads(frozen_exports["json", "bg"])["review"]["groups"][0]["review_status"] == "further"
    assert json.loads(frozen_exports["json", "en"])["findings"][0]["review_notes"] == "Original evidence review"


@pytest.mark.parametrize("language", ("bg", "en"))
def test_reproducible_pdf_matches_in_separate_processes(trial, language):
    _, backend, first, _ = trial
    context = backend.context(first)
    snapshot = backend.capture_report(context)
    payload = json.dumps(snapshot.prepare(context), ensure_ascii=False).encode("utf-8")
    code = (
        "import json, sys\n"
        "from hypnotrust.studio.report_figures import pdf_report\n"
        "report = json.load(sys.stdin.buffer)\n"
        "sys.stdout.buffer.write(pdf_report(report, sys.argv[1], reproducible=True))\n"
    )
    results = [
        subprocess.check_output(
            [sys.executable, "-B", "-c", code, language], input=payload,
            env=os.environ | {"PYTHONHASHSEED": str(seed), "SOURCE_DATE_EPOCH": str(epoch)},
            timeout=90,
        )
        for seed, epoch in ((5, 0), (17, 1700000000))
    ]
    assert results[0] == results[1]
    assert results[0].startswith(b"%PDF-") and results[0].rstrip().endswith(b"%%EOF")
    assert b"/CreationDate" not in results[0] and b"/ModDate" not in results[0]
    assert b"reproducible/1" in results[0]


def test_ordinary_pdf_uses_actual_generation_time(trial, monkeypatch):
    from datetime import datetime, timezone
    from hypnotrust.studio import report_figures

    _, backend, first, _ = trial
    context = backend.context(first)
    times = iter((datetime(2026, 1, 2, 10, 30, 0, tzinfo=timezone.utc),
                  datetime(2026, 1, 2, 10, 30, 5, tzinfo=timezone.utc)))

    class PdfClock:
        @staticmethod
        def now(tz):
            assert tz == timezone.utc
            return next(times)

    monkeypatch.setattr(report_figures, "datetime", PdfClock)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    prepared = backend.prepare_report(context)
    first_pdf = report_figures.pdf_report(prepared, "en")
    second_pdf = report_figures.pdf_report(prepared, "en")
    creation_date = rb"/CreationDate \(D:([0-9]{14})Z\)"
    assert re.search(creation_date, first_pdf)[1] == b"20260102103000"
    assert re.search(creation_date, second_pdf)[1] == b"20260102103005"
    assert re.sub(creation_date, b"", first_pdf) == re.sub(creation_date, b"", second_pdf)


@pytest.mark.parametrize("low,high", [(0.5, 4), (0.53, 3.93), (0.3, 5)])
def test_band_integral_for_aligned_and_fractional_limits(low, high):
    frequency = np.arange(21) / 4
    density = 2 * frequency + 1
    assert band_power(frequency, density, low, high) == pytest.approx(high**2 + high - low**2 - low)
