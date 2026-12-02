"""Synthetic checks for the Workstation backend and the scientific data it exposes."""

from io import BytesIO
import json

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
                           {"bands": [{"channel": 0, "band": "delta", "unit": "µV²", "median": 12.5}]})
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


@pytest.mark.parametrize("low,high", [(0.5, 4), (0.53, 3.93), (0.3, 5)])
def test_band_integral_for_aligned_and_fractional_limits(low, high):
    frequency = np.arange(21) / 4
    density = 2 * frequency + 1
    assert band_power(frequency, density, low, high) == pytest.approx(high**2 + high - low**2 - low)
