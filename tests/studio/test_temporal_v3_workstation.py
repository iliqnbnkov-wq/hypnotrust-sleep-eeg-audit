"""Frozen Temporal V3 (hgb+hmm) as a second, research-only staging model in the Workstation.

Synthetic data only. Nothing here fits, tunes or re-evaluates a model: the locked
test was scored once (LOCKED_TEST_EVALUATED.json) and its numbers are only read.
"""

from hashlib import sha256
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hypnotrust.studio import temporal_v3
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.signal_io import synthetic_edf
from hypnotrust.studio.sleep import model_status, stage_record
from hypnotrust.studio.temporal_v3 import (
    V3_FROZEN_MANIFEST, V3_LOCKED_REPORT, V3_LOCKED_TEST, V3_MODEL_PATH, V3_MODEL_SHA256, V3_RELEASE, V3_STAGES,
    is_v3_prediction, load_v3_bundle, predict_v3, v3_status, viterbi_decode,
)

REPO = Path(__file__).resolve().parents[2]
RUNTIME = pytest.mark.skipif(model_status() != "model_available" or v3_status() != "model_available",
                             reason="Frozen sklearn 1.8 runtime unavailable")


def _v3lib():
    sys.path.insert(0, str(REPO / "scripts" / "v3_expanded"))
    try:
        import v3lib
    finally:
        sys.path.pop(0)
    return v3lib


def _record(tmp_path):
    registry = Registry(tmp_path / "registry")
    person = registry.register("R1")
    identifier = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    return registry.raw_path(identifier), registry.recordings()[0]


def _synthetic_features(path, channels):
    import mne
    from core.feature_extraction import extract_temporal_features_from_raw
    from hypnotrust.studio.sleep import _required_labels

    with mne.io.read_raw_edf(path, include=_required_labels(channels), preload=False, verbose="ERROR") as raw:
        return extract_temporal_features_from_raw(raw=raw, annotations=None, subject=0, recording=1,
                                                  epoch_length_sec=30).temporal_df


def test_committed_artifact_is_the_frozen_model():
    frozen = json.loads(V3_FROZEN_MANIFEST.read_text(encoding="utf-8"))
    assert frozen["model"] == "hgb+hmm"
    assert frozen["model_sha256"] == V3_MODEL_SHA256
    assert sha256(V3_MODEL_PATH.read_bytes()).hexdigest() == V3_MODEL_SHA256


def test_displayed_metrics_are_the_one_shot_locked_test_result():
    assert (V3_LOCKED_REPORT.parent / "LOCKED_TEST_EVALUATED.json").is_file()
    report = json.loads(V3_LOCKED_REPORT.read_text(encoding="utf-8"))
    assert report["frozen_model"]["model_sha256"] == V3_MODEL_SHA256
    v3, v2 = report["sets"]["locked_test"]["temporal_v3"], report["sets"]["locked_test"]["temporal_v2_frozen"]
    shown = V3_LOCKED_TEST
    assert shown["accuracy"] == pytest.approx(v3["accuracy"], abs=5e-5)
    assert shown["accuracy_ci95"] == pytest.approx(tuple(v3["accuracy_ci95_participant_bootstrap"]), abs=5e-5)
    assert shown["kappa"] == pytest.approx(v3["kappa"], abs=5e-5)
    assert shown["kappa_ci95"] == pytest.approx(tuple(v3["kappa_ci95_participant_bootstrap"]), abs=5e-5)
    assert shown["macro_f1"] == pytest.approx(v3["macro_f1"], abs=5e-5)
    assert (shown["participants"], shown["epochs"]) == (v3["participants"], v3["epochs"])
    assert shown["v2_accuracy"] == pytest.approx(v2["accuracy"], abs=5e-5)
    assert shown["v2_kappa"] == pytest.approx(v2["kappa"], abs=5e-5)


def test_notice_states_research_status_and_locked_numbers_in_both_languages():
    from hypnotrust.studio.i18n import translate
    from hypnotrust.studio.ux.pages_analysis import v3_notice_text

    bg = v3_notice_text(SimpleNamespace(t=lambda key, **v: translate("bg", key, **v)))
    en = v3_notice_text(SimpleNamespace(t=lambda key, **v: translate("en", key, **v)))
    for text in (bg, en):
        assert "75.93%" in text and "71.5" in text and "80.1%" in text and "0.675" in text and "59.33%" in text
    assert "не клинична валидация" in bg
    assert "not clinical validation" in en


def test_viterbi_matches_the_experiment_code():
    v3lib = _v3lib()
    rng = np.random.default_rng(7)
    proba = rng.dirichlet(np.ones(5), size=200)
    prior = rng.dirichlet(np.ones(5))
    trans = rng.dirichlet(np.ones(5), size=5)
    assert np.array_equal(viterbi_decode(proba, prior, trans), v3lib.viterbi_decode(proba, prior, trans))
    assert np.allclose(temporal_v3.apply_temperature(proba, 1.26), v3lib.apply_temperature(proba, 1.26))


def test_changed_artifact_is_refused(tmp_path, monkeypatch):
    copy = tmp_path / V3_MODEL_PATH.name
    shutil.copyfile(V3_MODEL_PATH, copy)
    with copy.open("r+b") as stream:
        stream.seek(-1, 2)
        last = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([last[0] ^ 1]))
    monkeypatch.setattr(temporal_v3, "V3_MODEL_PATH", copy)
    load_v3_bundle.cache_clear()
    try:
        with pytest.raises(ValueError, match="SHA-256"):
            load_v3_bundle()
        with pytest.raises(ValueError, match="SHA-256"):
            temporal_v3.v3_artifact_hashes()
    finally:
        load_v3_bundle.cache_clear()


def test_v3_rejects_calibration_and_unknown_models(tmp_path):
    with pytest.raises(ValueError, match="calibration_not_for_v3"):
        stage_record(tmp_path / "x.edf", [], 0.2, calibration=True, model="t3")
    with pytest.raises(ValueError, match="unknown_staging_model"):
        stage_record(tmp_path / "x.edf", [], 0.2, model="v3")


@RUNTIME
def test_v3_inference_reproduces_the_frozen_experiment_path(tmp_path, monkeypatch):
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    path, rec = _record(tmp_path)
    features = _synthetic_features(path, rec["channels"])
    bundle = load_v3_bundle()
    v3lib = _v3lib()
    expected_proba = v3lib.apply_temperature(bundle["model"].predict_proba(features[bundle["columns"]]),
                                             bundle["temperature"])
    expected_path = v3lib.viterbi_decode(expected_proba, bundle["prior"], bundle["trans"])
    proba, stages = predict_v3(features, V3_STAGES)
    assert np.allclose(proba, expected_proba)
    assert stages == [V3_STAGES[i] for i in expected_path]
    reordered, _ = predict_v3(features, tuple(reversed(V3_STAGES)))
    assert np.allclose(reordered, expected_proba[:, ::-1])


@RUNTIME
def test_workstation_stages_with_v3_without_fitting(tmp_path, monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Model fitting is forbidden")

    for cls in (HistGradientBoostingClassifier, RandomForestClassifier):
        monkeypatch.setattr(cls, "fit", unexpected_fit)
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    path, rec = _record(tmp_path)
    v2 = stage_record(path, rec["channels"], 0.20)
    v3 = stage_record(path, rec["channels"], 0.20, model="t3")
    assert len(v3["epochs"]) == len(v2["epochs"]) == 12
    assert v3["model"] == V3_RELEASE and v2["model"] != V3_RELEASE
    assert v3["research_only"] is True and not v3["calibrated"]
    assert v3["model_artifacts"] == {V3_MODEL_PATH.name: V3_MODEL_SHA256}
    assert sum(epoch["review"] for epoch in v3["epochs"]) == 3
    assert {epoch["stage"] for epoch in v3["epochs"]} <= set(V3_STAGES)
    assert is_v3_prediction(v3) and not is_v3_prediction(v2)
    assert is_v3_prediction({"provenance": {"model": V3_RELEASE}})
    expected = predict_v3(_synthetic_features(path, rec["channels"]), V3_STAGES)[1]
    assert [epoch["stage"] for epoch in v3["epochs"]] == expected


def _experiment_window(labels, trim):
    """The cropping lines of scripts/v3_expanded/extract_features.py::extract_one, verbatim in logic."""
    labels = np.array([lab if lab is not None else "" for lab in labels], dtype=object)
    sleep_idx = np.flatnonzero(np.isin(labels, ["N1", "N2", "N3", "REM"]))
    return max(0, sleep_idx[0] - trim), min(len(labels), sleep_idx[-1] + trim + 1)


def test_crop_window_matches_the_experiment_rule():
    from hypnotrust.studio.temporal_v3 import WAKE_TRIM_EPOCHS, experiment_window

    assert WAKE_TRIM_EPOCHS == 60
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng.integers(5, 400))
        labels = list(rng.choice(["Wake", "N1", "N2", "N3", "REM", "", None], size=n,
                                 p=[0.6, 0.05, 0.15, 0.05, 0.05, 0.05, 0.05]))
        if not any(label in ("N1", "N2", "N3", "REM") for label in labels):
            assert experiment_window(labels) is None
            continue
        assert experiment_window(labels) == _experiment_window(labels, 60)


def test_unstaged_intervals_and_segment_text():
    from hypnotrust.studio.i18n import translate
    from hypnotrust.studio.ux.pages_analysis import unstaged_intervals, v3_segment_text

    epochs = [{"start": s} for s in (60, 90, 150)]
    assert unstaged_intervals(epochs, 240) == [(0.0, 60.0), (120.0, 150.0), (180.0, 240.0)]
    assert unstaged_intervals([{"start": 0}, {"start": 30}], 60) == []
    ui = SimpleNamespace(t=lambda key, **v: translate("bg", key, **v))
    crop = {"mode": "experiment_crop", "window_s": [28830, 54060], "staged_epochs": 841,
            "excluded_unscored_epochs": 2, "not_staged_epochs": 1811}
    text = v3_segment_text(ui, crop, 79500)
    assert "8:00–15:01" in text and "841" in text and "1809" in text and "2 неоценени" in text
    assert "целия запис" in v3_segment_text(ui, {"mode": "whole_record", "window_s": [0, 360], "staged_epochs": 12}, 360)
    assert v3_segment_text(ui, None, 360) == translate("bg", "v3_segment_unknown")


@RUNTIME
def test_cropped_v3_rebuilds_context_inside_the_window_and_drops_unscored(tmp_path, monkeypatch):
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS, METADATA_COLUMNS
    from hypnotrust.temporal import build_temporal_feature_dataframe

    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    monkeypatch.setattr(temporal_v3, "WAKE_TRIM_EPOCHS", 2)
    path, rec = _record(tmp_path)
    features = _synthetic_features(path, rec["channels"])
    labels = ["Wake"] * 5 + ["N2", "", "N3"] + ["Wake"] * 4
    out = temporal_v3.predict_v3_cropped(features, labels, V3_STAGES)
    assert out["window"] == (3, 10) and out["excluded_unscored"] == 1
    assert out["rows"].tolist() == [3, 4, 5, 7, 8, 9]
    # Experiment path: baseline -> crop -> temporal context -> drop unscored -> V3.
    baseline = features.loc[:, list(METADATA_COLUMNS)].copy()
    for name in BASELINE_FEATURE_COLUMNS:
        baseline[name] = features[f"t0__{name}"].to_numpy()
    window = build_temporal_feature_dataframe(baseline.iloc[3:10].reset_index(drop=True))
    window = window[[label != "" for label in labels[3:10]]].reset_index(drop=True)
    proba, stages = predict_v3(window, V3_STAGES)
    assert np.allclose(out["probabilities"], proba) and out["stages"] == stages
    # Edge context differs from the whole-record table, as it did in the experiment.
    assert not np.allclose(window["t-2__" + BASELINE_FEATURE_COLUMNS[0]].iloc[0],
                           features["t-2__" + BASELINE_FEATURE_COLUMNS[0]].iloc[3])


@RUNTIME
def test_workstation_v3_uses_the_crop_with_a_hypnogram_and_leaves_v2_unchanged(tmp_path, monkeypatch):
    from hypnotrust.studio.review_backend import ReviewBackend
    from hypnotrust.studio.sleep import uncertainty_events

    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    monkeypatch.setattr(temporal_v3, "WAKE_TRIM_EPOCHS", 2)
    registry = Registry(tmp_path / "registry")
    person = registry.register("R1")
    rid = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    rec, path = registry.recording(rid), registry.raw_path(rid)
    stages = ["Wake"] * 5 + ["N2", "Unknown", "N3"] + ["Wake"] * 4
    reference = [{"start": 30 * i, "stage": s} for i, s in enumerate(stages)]
    v2_plain = stage_record(path, rec["channels"], 0.2)
    v2_with_reference = stage_record(path, rec["channels"], 0.2, reference=reference)
    # A reference never changes V2 (two V2 runs can differ in the last float bit, so compare with tolerance).
    assert "v3_input" not in v2_plain and "v3_input" not in v2_with_reference
    assert set(v2_with_reference) == set(v2_plain)
    assert [(e["start"], e["stage"], e["review"]) for e in v2_with_reference["epochs"]] == \
        [(e["start"], e["stage"], e["review"]) for e in v2_plain["epochs"]]
    assert [e["confidence"] for e in v2_with_reference["epochs"]] == \
        pytest.approx([e["confidence"] for e in v2_plain["epochs"]], abs=1e-12)
    v3 = stage_record(path, rec["channels"], 0.2, model="t3", reference=reference)
    assert [e["start"] for e in v3["epochs"]] == [90, 120, 150, 210, 240, 270]
    assert {k: v for k, v in v3["v3_input"].items() if k != "rule"} == {
        "mode": "experiment_crop", "wake_trim_epochs": 2, "window_s": [90, 300],
        "staged_epochs": 6, "excluded_unscored_epochs": 1, "not_staged_epochs": 6}
    whole = stage_record(path, rec["channels"], 0.2, model="t3")
    assert whole["v3_input"]["mode"] == "whole_record" and len(whole["epochs"]) == 12
    no_sleep = stage_record(path, rec["channels"], 0.2, model="t3", reference=[{"start": 0, "stage": "Wake"}])
    assert no_sleep["v3_input"]["mode"] == "whole_record"
    registry.save_analysis(rid, "staging", {"model": "t3", "recording_sha256": rec["digest"], "start": 0.0,
                                            "end": rec["duration"], "epoch_length_s": 30}, v3, uncertainty_events(v3))
    backend = ReviewBackend(registry)
    prediction = backend.hypnograms(backend.context(rid))["prediction"]
    assert prediction["provenance"]["v3_input"]["window_s"] == [90, 300]
    assert [e["start"] for e in prediction["epochs"]] == [90, 120, 150, 210, 240, 270]
