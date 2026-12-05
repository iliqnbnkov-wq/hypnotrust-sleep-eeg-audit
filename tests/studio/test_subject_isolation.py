"""Use generated epoch metadata and observe fit boundaries without training."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from core.prediction import predict_stages_from_probabilities
from hypnotrust import calibration
from hypnotrust.constants import DEVELOPMENT_SUBJECTS, EXCLUDED_TEST_SUBJECTS, STAGE_ORDER
from hypnotrust.validation import validate_development_subjects


MODEL_CONFIG = {"n_estimators": 1, "max_depth": 1, "min_samples_leaf": 1, "class_weight": None, "random_state": 11}
CV_CONFIG = {"n_splits": 3, "shuffle": False, "random_state": None}
PROTECTED = EXCLUDED_TEST_SUBJECTS[0]


def must_not_run(*args, **kwargs):
    pytest.fail("The rejected input reached a downstream operation.")


class SubjectOnlyFrame(pd.DataFrame):
    def __getitem__(self, column):
        if column != "Subject":
            must_not_run()
        return super().__getitem__(column)


def generate(frame, group="Subject", config=CV_CONFIG):
    return calibration.generate_oof_probabilities(frame, ["sample"], "Stage", group, MODEL_CONFIG, config)


def fit(frame):
    return calibration.fit_calibrator(frame, list(calibration.OOF_PROB_COLUMNS), "Stage")


@pytest.mark.parametrize("identifier", [
    PROTECTED, np.int64(PROTECTED), float(PROTECTED), np.float32(PROTECTED),
    str(PROTECTED), f"  00{PROTECTED}  ", f"{PROTECTED}.0", f"{PROTECTED}e0",
    f"Subject {PROTECTED}", f"SC{400 + PROTECTED}", "SC410", "９",
    10, -1, 1.5, "1.5", "1e0", "+1", "", True, False, np.bool_(False),
    None, pd.NA, np.nan, np.inf, np.timedelta64(1, "D"), [1],
])
def test_invalid_subjects_stop_both_paths_before_nonidentity_reads(monkeypatch, identifier):
    for symbol in ("StratifiedGroupKFold", "RandomForestClassifier", "LogisticRegression"):
        monkeypatch.setattr(calibration, symbol, must_not_run)
    frame = SubjectOnlyFrame({"Subject": pd.Series([0, identifier], dtype=object)})
    for operation in (generate, fit):
        with pytest.raises(ValueError, match="Subject|protected"):
            operation(frame)


@pytest.mark.parametrize("frame", [
    pd.DataFrame({"Recording": [1]}),
    pd.DataFrame([[0, 0]], columns=["Subject", "Subject"]),
    pd.DataFrame({"Subject": []}),
])
def test_missing_duplicate_or_empty_subject_column_stops_both_paths(monkeypatch, frame):
    for symbol in ("StratifiedGroupKFold", "RandomForestClassifier", "LogisticRegression"):
        monkeypatch.setattr(calibration, symbol, must_not_run)
    for operation in (generate, fit):
        with pytest.raises(ValueError, match="Subject column|development epoch"):
            operation(frame)


def cohort(subjects=DEVELOPMENT_SUBJECTS[:6]):
    rows = []
    for subject in subjects:
        for recording in (1, 2):
            for epoch, stage in enumerate(STAGE_ORDER):
                rows.append(dict(Subject=subject, Recording=recording, Epoch=epoch, Stage=stage,
                                 sample=len(rows), session=f"sim-{subject}-{recording}"))
    return pd.DataFrame(rows)


def observe_classifier(monkeypatch):
    plans = []

    class Probe:
        classes_ = STAGE_ORDER[::-1]

        def __init__(self, **options):
            assert options["random_state"] == MODEL_CONFIG["random_state"]

        def fit(self, X, y):
            self.training = X[:, 0].tolist()

        def predict_proba(self, X):
            plans.append((self.training, X[:, 0].tolist()))
            return np.tile([.1, .1, .1, .1, .6], (len(X), 1))

    monkeypatch.setattr(calibration, "RandomForestClassifier", Probe)
    return plans


@pytest.mark.parametrize("shuffle", [False, True])
def test_six_participants_two_recordings_three_folds(monkeypatch, shuffle):
    frame = cohort()
    config = CV_CONFIG | {"shuffle": shuffle, "random_state": 42 if shuffle else None}
    expected = [(a.tolist(), b.tolist()) for a, b in StratifiedGroupKFold(**config).split(
        frame[["sample"]], frame["Stage"], frame["Subject"],
    )]
    plans = observe_classifier(monkeypatch)
    result = generate(frame, config=config)
    assert plans == expected
    subjects = frame["Subject"].to_numpy()
    overlaps = [len(set(subjects[training]) & set(subjects[validation])) for training, validation in plans]
    assert overlaps == [0, 0, 0]
    assert Counter(row for _, validation in plans for row in validation) == Counter(range(60))
    assert result["Subject"].tolist() == frame["Subject"].tolist()
    assert result["True_Stage"].tolist() == frame["Stage"].tolist()
    assert result["Predicted_Stage_Uncalibrated"].tolist() == ["Wake"] * 60
    np.testing.assert_array_equal(result[list(calibration.OOF_PROB_COLUMNS)], np.tile([.6, .1, .1, .1, .1], (60, 1)))

    plans.clear()
    aliased = frame.assign(Subject=pd.Series([
        f"  00{value} " if recording == 1 else float(value)
        for value, recording in zip(frame["Subject"], frame["Recording"])
    ], dtype=object))
    pd.testing.assert_frame_equal(generate(aliased, config=config), result)
    assert plans == expected


def test_recording_group_is_rejected_before_split_and_fit(monkeypatch):
    for symbol in ("StratifiedGroupKFold", "RandomForestClassifier"):
        monkeypatch.setattr(calibration, symbol, must_not_run)
    with pytest.raises(ValueError, match="splits a participant"):
        generate(cohort(), group="session")


def test_original_five_fold_subject_plan_is_preserved(monkeypatch):
    frame = cohort(DEVELOPMENT_SUBJECTS)
    config = {"n_splits": 5, "shuffle": True, "random_state": 42}
    expected = [(a.tolist(), b.tolist()) for a, b in StratifiedGroupKFold(**config).split(
        frame[["sample"]], frame["Stage"], frame["Subject"],
    )]
    plans = observe_classifier(monkeypatch)
    assert len(generate(frame, config=config)) == 90
    assert plans == expected


def test_coarser_groups_keep_whole_participants(monkeypatch):
    frame = cohort()
    frame["group"] = (frame["Subject"] // 2).map(str)
    plans = observe_classifier(monkeypatch)
    assert len(generate(frame, group="group")) == 60
    assert len(plans) == 3
    for training, validation in plans:
        assert not set(frame.loc[training, "Subject"]) & set(frame.loc[validation, "Subject"])
        assert not set(frame.loc[training, "group"]) & set(frame.loc[validation, "group"])


@pytest.mark.parametrize("problem,reason", [
    ("participant overlap", "share a participant"),
    ("repeat across folds", "exactly once"),
    ("unassigned epoch", "exactly once"),
    ("duplicate within fold", "indices must be unique"),
    ("invalid index", "in range"),
])
def test_invalid_final_fold_prevents_any_fit(monkeypatch, problem, reason):
    frame = cohort()
    folds = list(StratifiedGroupKFold(**CV_CONFIG).split(frame[["sample"]], frame["Stage"], frame["Subject"]))
    training, validation = folds[-1]
    if problem == "participant overlap":
        folds[-1] = (np.r_[training, validation[-1]], validation[:-1])
    elif problem == "repeat across folds":
        folds[-1] = folds[0]
    elif problem == "unassigned epoch":
        folds[-1] = (training, validation[:-1])
    elif problem == "duplicate within fold":
        folds[-1] = (training, np.r_[validation, validation[-1]])
    else:
        folds[-1] = (training, np.r_[validation, len(frame)])

    class InvalidSplitter:
        def __init__(self, **options):
            pass

        def split(self, X, y, groups):
            return iter(folds)

    monkeypatch.setattr(calibration, "StratifiedGroupKFold", InvalidSplitter)
    monkeypatch.setattr(calibration, "RandomForestClassifier", must_not_run)
    with pytest.raises(ValueError, match=reason):
        generate(frame)


def test_classifier_cannot_broadcast_one_prediction_to_a_fold(monkeypatch):
    class ShortProbe:
        classes_ = STAGE_ORDER

        def __init__(self, **options):
            pass

        def fit(self, X, y):
            pass

        def predict_proba(self, X):
            return [[.6, .1, .1, .1, .1]]

    monkeypatch.setattr(calibration, "RandomForestClassifier", ShortProbe)
    with pytest.raises(ValueError, match="must have 20 rows"):
        generate(cohort())


def test_calibrator_accepts_unambiguous_development_aliases(monkeypatch):
    frame = pd.DataFrame({"Subject": pd.Series([0, " 01 ", 2.0, np.int32(3), "004"], dtype=object),
                          "Stage": STAGE_ORDER})
    for column in calibration.OOF_PROB_COLUMNS:
        frame[column] = .2
    calls = []

    class Probe:
        classes_ = np.arange(len(STAGE_ORDER))

        def __init__(self, **options):
            pass

        def fit(self, X, y):
            calls.append((X.tolist(), y.tolist()))

    monkeypatch.setattr(calibration, "LogisticRegression", Probe)
    assert validate_development_subjects(frame, context="synthetic validation").tolist() == list(range(5))
    assert isinstance(fit(frame), Probe)
    assert len(calls) == 1 and calls[0][1] == list(range(5))
    np.testing.assert_allclose(calls[0][0], np.full((5, 5), np.log(.2)))


@pytest.mark.parametrize("order,rows", [
    (("Wake", "Wake", "N2", "N3", "REM"), [[.05, .8, .05, .05, .05]]),
    ("Wake", [[.1, .2, .3, .4]]),
    ({"Wake", "N1"}, [[.8, .2]]),
    ({"Wake": 0, "N1": 1}, [[.8, .2]]),
    (np.array([["Wake", "N1"]]), [[.8, .2]]),
    (np.array("Wake"), [[.8, .2]]),
    (("Wake", " "), [[.8, .2]]),
    (("Wake", 4), [[.8, .2]]),
    (("Wake",), [[1.]]),
    (("Wake", "N1"), [.8, .2]),
    (STAGE_ORDER, [[.8, .2]]),
])
def test_direct_decoder_rejects_malformed_order_or_dimensions(order, rows):
    with pytest.raises(ValueError):
        predict_stages_from_probabilities(rows, order)


def test_direct_decoder_preserves_supplied_order_for_ties():
    classes = np.array(["REM", "Wake", "N2"])
    assert predict_stages_from_probabilities([[.45, .45, .1], [0, .6, .4]], classes) == ["REM", "Wake"]
