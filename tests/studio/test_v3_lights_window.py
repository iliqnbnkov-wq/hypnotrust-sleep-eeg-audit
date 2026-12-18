"""Label-free V3 night window (lights-off to lights-on): research mode, not the tested input."""

import datetime
import json
from pathlib import Path

import numpy as np
import pytest

from hypnotrust.studio import temporal_v3
from hypnotrust.studio.i18n import MESSAGES
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.signal_io import synthetic_edf
from hypnotrust.studio.sleep import model_status, stage_record
from hypnotrust.studio.temporal_v3 import (
    V3_STAGES, edf_start_clock, lights_offsets, lights_window, predict_v3_cropped, predict_v3_lights, v3_status,
)
from test_temporal_v3_workstation import _synthetic_features

RUNTIME = pytest.mark.skipif(model_status() != "model_available" or v3_status() != "model_available",
                             reason="Frozen sklearn 1.8 runtime unavailable")
ROOT = Path(__file__).resolve().parents[2]


def test_lights_window_keeps_only_whole_epochs_inside_the_lights():
    assert lights_window(60, 300, 12) == (2, 10)
    assert lights_window(61, 299, 12) == (3, 9)
    assert lights_window(0, 10_000, 12) == (0, 12)
    for off, on in ((300, 60), (-1, 60), (60, 60), (60, 100)):
        with pytest.raises(ValueError, match="v3_lights_invalid"):
            lights_window(off, on, 12)


def test_lights_offsets_follow_the_clock_across_midnight():
    start = datetime.time(16, 13)
    assert lights_offsets(start, datetime.time(23, 13), datetime.time(7, 13)) == (7 * 3600, 15 * 3600)
    assert lights_offsets(start, datetime.time(0, 38), datetime.time(8, 0)) == (
        (8 * 60 + 25) * 60, (15 * 60 + 47) * 60)


def test_recording_start_is_read_from_the_edf_header(tmp_path):
    path = tmp_path / "x.edf"
    path.write_bytes(synthetic_edf().getvalue())
    header = path.read_bytes()[176:184].decode("ascii")
    assert edf_start_clock(path) == datetime.time(*(int(x) for x in header.split(".")))
    assert edf_start_clock(tmp_path / "missing.edf") is None


def _record(tmp_path):
    registry = Registry(tmp_path / "registry")
    person = registry.register("R1")
    rid = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    return registry.recording(rid), registry.raw_path(rid)


@RUNTIME
def test_lights_window_uses_the_same_context_rebuild_as_the_experiment_crop(tmp_path, monkeypatch):
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    monkeypatch.setattr(temporal_v3, "WAKE_TRIM_EPOCHS", 2)
    rec, path = _record(tmp_path)
    features = _synthetic_features(path, rec["channels"])
    labels = ["Wake"] * 5 + ["N2", "N2", "N3"] + ["Wake"] * 4
    crop = predict_v3_cropped(features, labels, V3_STAGES)
    lit = predict_v3_lights(features, 90, 300, V3_STAGES)
    assert crop["window"] == lit["window"] == (3, 10)
    assert lit["rows"].tolist() == crop["rows"].tolist()
    assert np.allclose(lit["probabilities"], crop["probabilities"]) and lit["stages"] == crop["stages"]


@RUNTIME
def test_workstation_records_the_lights_window_and_keeps_it_v3_only(tmp_path, monkeypatch):
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    rec, path = _record(tmp_path)
    reference = [{"start": 30 * i, "stage": "N2"} for i in range(12)]
    out = stage_record(path, rec["channels"], 0.2, model="t3", reference=reference, lights=(60.0, 300.0))
    assert [e["start"] for e in out["epochs"]] == list(range(60, 300, 30))
    assert {k: v for k, v in out["v3_input"].items() if k != "rule"} == {
        "mode": "lights_window", "lights_s": [60.0, 300.0], "window_s": [60, 300], "staged_epochs": 8,
        "excluded_unscored_epochs": 0, "not_staged_epochs": 4, "validated": False}
    assert "not the input V3 was tested with" in out["v3_input"]["rule"]
    with pytest.raises(ValueError, match="lights_only_for_v3"):
        stage_record(path, rec["channels"], 0.2, lights=(60.0, 300.0))


def test_lights_texts_are_translated_and_say_not_validated():
    for key in ("v3_window_choice", "v3_window_hypnogram", "v3_window_lights", "v3_lights_notice",
                "v3_recording_start", "v3_lights_off", "v3_lights_on", "v3_lights_invalid",
                "lights_only_for_v3", "v3_segment_lights"):
        assert all(MESSAGES[key]), key
    assert "NOT the input V3 was tested with" in MESSAGES["v3_lights_notice"][0]
    assert "НЕ е входът" in MESSAGES["v3_lights_notice"][1]


def test_lights_off_table_matches_the_published_subject_list():
    import csv

    rows = list(csv.DictReader((ROOT / "experiments/v3_expanded_sleep_edf/SC_LIGHTS_OFF.csv").open(encoding="utf-8")))
    assert len(rows) == 153 and set(rows[0]) == {"subject", "night", "LightsOff"}
    assert all(datetime.time.fromisoformat(r["LightsOff"]) for r in rows)
    summary = json.loads((ROOT / "experiments/v3_expanded_sleep_edf/LIGHTS_WINDOW_DEVELOPMENT.json")
                         .read_text(encoding="utf-8"))["summary"]
    assert summary["participants"] == 56 and summary["lights_on_available"] is False


def test_lights_notice_numbers_equal_the_amendment_2_cv_result():
    windows = json.loads((ROOT / "experiments/v3_expanded_sleep_edf/CV_LIGHTS_9H.json").read_text(encoding="utf-8"))["windows"]
    lights, crop = windows["lights"], windows["experiment"]
    assert lights["participants"] == crop["participants"] == 56
    en, bg = MESSAGES["v3_lights_notice"]
    assert f"accuracy {100 * lights['accuracy']:.1f}%" in en and f"kappa {lights['kappa']:.2f}" in en
    assert f"versus {100 * crop['accuracy']:.1f}%" in en
    assert f"точност {100 * lights['accuracy']:.1f}%".replace(".", ",") in bg
