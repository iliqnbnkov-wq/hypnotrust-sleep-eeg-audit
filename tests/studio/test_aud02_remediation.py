"""Synthetic regression checks for HT-P3-AUD-02."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.metrics import (
    compute_brier_score_multiclass,
    compute_expected_calibration_error,
    compute_metrics_if_available,
)
from core.prediction import predict_probabilities
from core.types import PipelineConfig
from hypnotrust.calibration import apply_calibrator, compute_calibration_comparison
from hypnotrust.constants import STAGE_ORDER
from hypnotrust.studio import reliability
from hypnotrust.uncertainty import (
    ECE_APPLICATION_V1,
    ECE_DECIMAL_V2,
    ECE_RESEARCH_V1,
    ECE_STUDIO_V1,
    calibration_table,
    expected_calibration_error,
)


PROBABILITIES = np.array([
    [.80, .05, .05, .05, .05], [.10, .55, .20, .10, .05], [.10, .60, .20, .05, .05],
    [.05, .05, .10, .75, .05], [.10, .10, .10, .10, .60], [.15, .10, .45, .20, .10],
    [.20, .20, .20, .20, .20],
])
TRUE = [0, 1, 2, 3, 4, 0, 4]
PREDICTED = [0, 1, 1, 3, 4, 2, 0]
PERMUTED = [4, 2, 0, 3, 1]


def test_log_loss_uses_declared_columns_even_with_absent_classes():
    actual = [STAGE_ORDER[i] for i in TRUE]
    predicted = [STAGE_ORDER[i] for i in PREDICTED]
    permuted_classes = [STAGE_ORDER[i] for i in PERMUTED]
    for probabilities, classes in ((PROBABILITIES, STAGE_ORDER), (PROBABILITIES[:, PERMUTED], permuted_classes)):
        scores = compute_metrics_if_available(actual, predicted, probabilities, classes)
        assert scores["log_loss"] == pytest.approx(0.9622120082916691)
        assert scores["metric_definitions"]["classes"] == list(classes)
    perfect = compute_metrics_if_available(STAGE_ORDER, STAGE_ORDER, np.eye(5)[:, PERMUTED], permuted_classes)
    assert perfect["log_loss"] == 0
    absent = compute_metrics_if_available(["N1", "Wake"], ["Wake", "N1"], np.eye(5)[[0, 1]], STAGE_ORDER)
    assert absent["log_loss"] == pytest.approx(-math.log(1e-15))
    with pytest.raises(ValueError, match="columns"):
        compute_metrics_if_available(actual, predicted, PROBABILITIES[:, :-1], STAGE_ORDER)


def test_macro_f1_compares_the_same_classes_when_membership_changes():
    scores = compute_calibration_comparison([0, 0], np.repeat(PROBABILITIES[:1], 2, axis=0),
                                            PROBABILITIES[:2], STAGE_ORDER)
    assert scores["uncalibrated"]["macro_f1"] == pytest.approx(.2)
    assert scores["calibrated"]["macro_f1"] == pytest.approx(2 / 15)
    assert scores["metric_definitions"]["classes"] == list(STAGE_ORDER)


@pytest.mark.parametrize("bad", [
    [1, 0, 0, 0, 0],
    [[.5, .5], [1]],
    [[1, 0, 0, 0]],
    [[1, 0, 0, 0, 0, 0]],
    [[1, 0, 0, 0, 0]] * 2,
    [[float("nan"), 1, 0, 0, 0]],
    [[float("inf"), 1, 0, 0, 0]],
    [[1.2, -.2, 0, 0, 0]],
    [[1, -1e-12, 0, 0, 0]],
    [[.8, .1, 0, 0, 0]],
    [["1", "0", "0", "0", "0"]],
])
def test_prediction_calibrator_and_metrics_reject_malformed_matrices(bad, tmp_path):
    features = pd.DataFrame({"synthetic": [0.0]})
    config = PipelineConfig(tmp_path / "unused", ("synthetic",), STAGE_ORDER)
    model = SimpleNamespace(classes_=STAGE_ORDER, predict_proba=lambda _: bad)
    calibrator = SimpleNamespace(classes_=np.arange(5), predict_proba=lambda _: bad)
    operations = (
        lambda: predict_probabilities(model, features, config),
        lambda: apply_calibrator(calibrator, PROBABILITIES[:1]),
        lambda: compute_expected_calibration_error(["Wake"], ["Wake"], bad, STAGE_ORDER),
        lambda: compute_brier_score_multiclass(["Wake"], ["Wake"], bad, STAGE_ORDER),
    )
    for operation in operations:
        with pytest.raises(ValueError):
            operation()


@pytest.mark.parametrize("bad_bins", [0, -1, True, np.bool_(False), 1.5, "10"])
def test_ece_rejects_invalid_bins_in_application_and_research(bad_bins):
    with pytest.raises(ValueError, match="positive integer"):
        compute_expected_calibration_error(["Wake"], ["Wake"], PROBABILITIES[:1], STAGE_ORDER, bad_bins)
    with pytest.raises(ValueError, match="positive integer"):
        calibration_table([0], [0], [.8], number_of_bins=bad_bins)


def test_ece_decimal_boundaries_and_historical_versions():
    confidence = PROBABILITIES.max(axis=1)
    corrected = calibration_table(TRUE, PREDICTED, confidence)
    legacy = calibration_table(TRUE, PREDICTED, confidence, definition=ECE_RESEARCH_V1)
    assert corrected.Count.tolist() == [0, 0, 1, 0, 1, 1, 2, 1, 1, 0]
    assert legacy.Count.tolist() == [0, 0, 1, 0, 1, 3, 0, 1, 1, 0]
    assert corrected.attrs["ece_definition"] == ECE_DECIMAL_V2
    assert expected_calibration_error(TRUE, PREDICTED, confidence) == pytest.approx(.25)
    assert expected_calibration_error(TRUE, PREDICTED, confidence, definition=ECE_RESEARCH_V1) == pytest.approx(
        .1928571428571428
    )
    rows = [{"true": y, "predicted": pred, "p": p, "review": False}
            for y, pred, p in zip(TRUE, PREDICTED, PROBABILITIES)]
    assert reliability.evaluate(rows, "v2")["ece"] == pytest.approx(.25)
    assert reliability.evaluate(rows, "v2", ece_definition=ECE_STUDIO_V1)["ece"] == pytest.approx(.25)

    confidence = [0, np.nextafter(.6, 0), .6, 1]
    assert calibration_table([0] * 4, [0] * 4, confidence).Count.tolist() == [1, 0, 0, 0, 0, 1, 1, 0, 0, 1]
    right = compute_expected_calibration_error(["Wake", "N1"], ["Wake", "Wake"],
                                              [[.4, .15, .15, .15, .15], [.41, .15, .15, .15, .14]],
                                              STAGE_ORDER, definition=ECE_APPLICATION_V1)
    assert right == pytest.approx((.6 + .41) / 2)


def test_saved_probability_arrays_checked_before_alignment_and_indexing():
    product = {"stage_order": [STAGE_ORDER[i] for i in PERMUTED],
               "probabilities": PROBABILITIES[[0, -1]][:, PERMUTED].tolist(),
               "epochs": [{"start": 0, "stage": "Wake", "review": False},
                          {"start": 30, "stage": "Wake", "review": True}]}
    reference = [{"start": 0, "stage": "Wake"}, {"start": 30, "stage": "N2"}]
    matched, _ = reliability.match_epochs(reference, {"v2": product, "v3b": product})
    assert matched["v2"][1]["p"] == [.2] * 5 and matched["v2"][1]["predicted"] == 0
    for probability in ([p[:-1] for p in product["probabilities"]],
                        [p + [0] for p in product["probabilities"]], [product["probabilities"][0]],
                        [product["probabilities"][0], [None] * 5]):
        with pytest.raises(ValueError, match="invalid_stage_probabilities"):
            reliability.match_epochs(reference, {"v2": product, "v3b": product | {"probabilities": probability}})
    for epoch in ({"stage": "REM"}, {"review": "false"}):
        edited = product | {"epochs": [product["epochs"][0], product["epochs"][1] | epoch]}
        with pytest.raises(ValueError, match="invalid_stage_probabilities"):
            reliability.match_epochs(reference[:1], {"v2": product, "v3b": edited})
    for start in (0, -1, math.inf, "30"):
        edited = product | {"epochs": [product["epochs"][0], product["epochs"][1] | {"start": start}]}
        with pytest.raises(ValueError, match="invalid_stage_grid"):
            reliability.match_epochs(reference, {"v2": product, "v3b": edited})


def test_versioned_reliability_keeps_a_previous_report(tmp_path, monkeypatch):
    old = tmp_path / "reliability"
    old.mkdir()
    historical = json.dumps({"schema": "studio-development-reliability/1", "fixture": "historical"})
    (old / "reliability.json").write_text(historical, encoding="utf-8")
    assert reliability.saved_reliability_directory(tmp_path) == old
    monkeypatch.setattr(reliability, "DEVELOPMENT_NIGHTS", ())
    monkeypatch.setattr(reliability, "NightJobs", lambda _: SimpleNamespace(status=lambda: []))
    registry = SimpleNamespace(recordings=lambda: [])
    with pytest.raises(ValueError, match="reliability_output_conflict"):
        reliability.run(registry, old)
    current = tmp_path / reliability.RELIABILITY_DIRECTORY
    report = reliability.run(registry, current)
    assert report["ece_definition"] == ECE_DECIMAL_V2
    assert reliability.saved_reliability_directory(tmp_path) == current
    assert (old / "reliability.json").read_text(encoding="utf-8") == historical


def test_reliability_excludes_malformed_saved_predictions_and_completes(tmp_path, monkeypatch):
    night = SimpleNamespace(key="synthetic", participant="SIM-AUD02", night=1)
    record = {"source_key": night.key, "id": "generated"}
    good = {"stage_order": list(STAGE_ORDER), "probabilities": PROBABILITIES[:1].tolist(),
            "epochs": [{"start": 0, "stage": "Wake", "review": False}]}
    bad = good | {"probabilities": [PROBABILITIES[0][:-1].tolist()]}
    analysis = {"result": {"variants": {"v2": good, "v3b": bad}}}
    status = [{"recording": record["id"], "state": "complete", "summary": {"analyses": {"staging": "synthetic"}}}]
    registry = SimpleNamespace(recordings=lambda: [record], analysis=lambda _: analysis)

    monkeypatch.setattr(reliability, "DEVELOPMENT_NIGHTS", (night,))
    monkeypatch.setattr(reliability, "approved_night", lambda _: True)
    monkeypatch.setattr(reliability, "approved_path", lambda *_: None)
    monkeypatch.setattr(reliability, "verified_annotations", lambda *_: {"epochs": [{"start": 0, "stage": "Wake"}]})
    monkeypatch.setattr(reliability, "NightJobs", lambda _: SimpleNamespace(status=lambda: status))

    output = tmp_path / "run"
    result = reliability.run(registry, output)
    assert result["matched_epochs"] == 0 and result["excluded_recordings"] == 1
    provenance = json.loads((output / "reliability_provenance.json").read_text(encoding="utf-8"))
    assert provenance["excluded"] == [{"participant": night.participant, "night": 1,
                                       "reason": "invalid_stage_probabilities"}]
