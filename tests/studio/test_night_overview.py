"""Night at a glance: metrics, hypnodensity, spectrogram and kept probabilities (synthetic data only)."""

import time

import numpy as np
import pytest

from hypnotrust.studio.i18n import MESSAGES
from hypnotrust.studio.night_overview import (UI_STAGES, aasm_stage, decimate_columns, hypnodensity, night_metrics,
                                              night_spectrogram)

# 40 epochs (20 min). Sleep onset at epoch 4, one brief awakening (7), persistent sleep from 8,
# REM 32-34, final awakening 35, one movement-time epoch (36).
HYPNOGRAM = (["W"] * 4 + ["S1", "S2", "S2", "W"] + ["S2"] * 20 + ["S3", "S3", "S4", "S4"] + ["R"] * 3
             + ["W", "MT", "W", "W", "W"])


def _epochs(labels=HYPNOGRAM):
    return [{"start": 30 * i, "stage": label} for i, label in enumerate(labels)]


def test_rk_labels_map_to_aasm():
    assert [aasm_stage(x) for x in ("S3", "S4", "SLEEP-S4", "R", "W", "S1")] == ["N3", "N3", "N3", "REM", "Wake", "N1"]
    assert {aasm_stage(x) for x in ("MT", "?", None, "Movement time")} == {"Unknown"}


def test_label_metrics_on_a_known_hypnogram():
    result = night_metrics(_epochs())
    m = result["labels"]
    assert result["period"] == "recording" and result["period_s"] == [0.0, 1200.0]
    assert m["tib_min"] == 20 and m["tst_min"] == 15 and m["se_pct"] == pytest.approx(75)
    assert m["sol_min"] == 2.0 and m["persistent_sol_min"] == 4.0
    assert m["waso_min"] == 0.5 and m["awakenings"] == 1 and m["rem_latency_min"] == 14.0
    assert (m["n1_min"], m["n2_min"], m["n3_min"], m["rem_min"]) == (0.5, 11.0, 2.0, 1.5)
    assert m["n2_pct_tst"] == pytest.approx(100 * 11 / 15)
    assert m["unknown_epochs"] == 1 and m["unknown_min"] == 0.5
    assert m["stage_shifts"] == 7
    assert "S3 and S4 merged into N3" in result["rules"]["rk_mapping"]


def test_lights_period_and_not_staged_epochs_count_as_unknown():
    epochs = [e for e in _epochs() if e["start"] != 300]  # epoch 10 not staged
    m = night_metrics(epochs, lights=(60.0, 1260.0))
    assert m["period"] == "lights" and m["labels"]["tib_min"] == 20
    assert m["labels"]["sol_min"] == 1.0 and m["labels"]["unknown_epochs"] == 4  # epoch 10, MT, two slots after the record end
    assert m["labels"]["tst_min"] == 14.5


def _one_hot(epochs):
    rows, kept = [], []
    for epoch in epochs:
        stage = aasm_stage(epoch["stage"])
        if stage == "Unknown":
            continue
        rows.append([1.0 if name == stage else 0.0 for name in ("Wake", "N1", "N2", "N3", "REM")])
        kept.append(epoch)
    return kept, rows


def test_common_period_compares_the_same_epochs():
    from hypnotrust.studio.night_overview import common_period

    crop = [e for e in _epochs() if 60 <= e["start"] < 1080]
    assert common_period([_epochs(), crop]) == (60.0, 1080.0)
    result = night_metrics(_epochs(), lights=(60.0, 1080.0), period_label="common")
    assert result["period"] == "common" and result["labels"]["tib_min"] == 17
    assert common_period([[], []]) is None


def test_one_hot_probabilities_give_the_label_metrics():
    kept, rows = _one_hot(_epochs())
    density = hypnodensity(kept, rows, ["Wake", "N1", "N2", "N3", "REM"], source="v2")
    result = night_metrics(_epochs(), density)
    labels, probs = result["labels"], result["probabilities"]
    for key in ("tst_min", "se_pct", "sol_min", "waso_min", "n1_min", "n2_min", "n3_min", "rem_min", "n2_pct_tst"):
        assert probs[key] == pytest.approx(labels[key]), key


def test_uniform_probabilities_spread_evenly():
    epochs = _epochs()
    density = hypnodensity(epochs, [[0.2] * 5] * len(epochs), ["W", "N1", "N2", "N3", "R"])
    probs = night_metrics(epochs, density)["probabilities"]
    for stage in ("n1", "n2", "n3", "rem"):
        assert probs[f"{stage}_min"] == pytest.approx(20 / 5)
    assert probs["tst_min"] == pytest.approx(16) and probs["sol_min"] == 0


def test_hypnodensity_validates_and_keeps_gaps():
    epochs = [{"start": 0, "stage": "Wake"}, {"start": 30, "stage": "N1"}, {"start": 120, "stage": "N2"}]
    rows = [[0.7, 0.1, 0.1, 0.05, 0.05], [0.1, 0.6, 0.2, 0.05, 0.05], [0, 0.1, 0.8, 0.1, 0]]
    density = hypnodensity(epochs, rows, ["Wake", "N1", "N2", "N3", "REM"])
    assert density["stage_order"] == list(UI_STAGES) == ["Wake", "REM", "N1", "N2", "N3"]
    assert density["start"] == [0, 30, 60, 90, 120]
    assert density["p"]["Wake"] == [0.7, 0.1, None, None, 0.0]
    assert density["stage"][2] is None
    for bad in (rows[:2], [rows[0], rows[1], [0.5, 0.1, 0.1, 0.1, 0.1]],
                [rows[0], rows[1], [np.nan, 0.1, 0.8, 0.1, 0]]):
        with pytest.raises(ValueError, match="hypnodensity_invalid"):
            hypnodensity(epochs, bad, ["Wake", "N1", "N2", "N3", "REM"])


def test_spectrogram_peaks_at_the_sine_with_one_column_per_epoch():
    fs = 100.0
    t = np.arange(int(4 * 30 * fs)) / fs
    starts, freqs, db = night_spectrogram(20 * np.sin(2 * np.pi * 10 * t), fs)
    assert list(starts) == [0, 30, 60, 90] and db.shape == (len(freqs), 4)
    assert freqs[1] == pytest.approx(1 / 30) and freqs[-1] <= 25
    assert all(abs(freqs[np.argmax(db[:, c])] - 10) <= 0.2 for c in range(4))
    shown_starts, shown = decimate_columns(db, starts, limit=2)
    assert shown.shape[1] == 2 and list(shown_starts) == [0, 60]


def test_spectrogram_of_a_22_hour_night_is_fast():
    fs = 100.0
    values = np.random.default_rng(0).normal(size=int(22 * 3600 * fs))
    began = time.perf_counter()
    starts, _, db = night_spectrogram(values, fs)
    assert time.perf_counter() - began < 5 and len(starts) == db.shape[1] == 2640


def test_every_nag_key_has_both_languages():
    keys = [key for key in MESSAGES if key.startswith("nag_")]
    assert len(keys) >= 12
    assert all(len(MESSAGES[key]) == 2 and all(text.strip() for text in MESSAGES[key]) for key in keys)


def test_page_is_routed_and_metrics_table_has_deltas():
    from types import SimpleNamespace

    from hypnotrust.studio.i18n import translate
    from hypnotrust.studio.night_overview import saved_probabilities
    from hypnotrust.studio.ux.app import main  # noqa: F401 - import checks the route wiring
    from hypnotrust.studio.ux.page_night_overview import metrics_table
    from hypnotrust.studio.ux.shell import NAVIGATION, RECORDING_PAGES

    assert "night_overview" in NAVIGATION["signal"] and "night_overview" in RECORDING_PAGES
    ui = SimpleNamespace(t=lambda key, **values: translate("bg", key, **values))
    kept, rows = _one_hot(_epochs())
    model = night_metrics(_epochs(), hypnodensity(kept, rows, ["Wake", "N1", "N2", "N3", "REM"]))
    table = metrics_table(ui, {"Експерт": night_metrics(_epochs()), "Temporal V3": model})
    assert table[1]["Temporal V3"] == "15.0 [15.0]" and table[1]["Δ спрямо експерта · Temporal V3"] == "+0.0"
    history = [{"kind": "staging", "status": "complete", "settings": {"model": "t3"}, "result": {"probabilities": []}},
               {"kind": "staging", "status": "complete", "settings": {"model": "v2"}, "result": {"epochs": []}},
               {"kind": "staging", "status": "complete", "settings": {"model": "t3"}, "result": {"probabilities": [1]}}]
    assert list(saved_probabilities(history)) == ["t3"] and saved_probabilities(history)["t3"] is history[0]


def test_report_carries_the_night_section_with_label_and_provenance(tmp_path):
    import json

    from hypnotrust.studio.registry import Registry
    from hypnotrust.studio.report_integrity import load_report_archive
    from hypnotrust.studio.review_backend import ReviewBackend
    from hypnotrust.studio.signal_io import synthetic_edf
    from hypnotrust.studio.sleep import uncertainty_events

    registry = Registry(tmp_path / "night")
    rid = registry.import_recording(registry.register("SIM-NIGHT", "Synthetic"), "synthetic.edf", synthetic_edf(),
                                    "synthetic")
    stages = ["Wake", "N1", "N2", "N2", "N3", "N3", "REM", "N2", "Wake", "N2", "N2", "Wake"]
    order = ["Wake", "N1", "N2", "N3", "REM"]
    prediction = {"source": "predicted", "model": "synthetic model", "model_artifacts": {"m.joblib": "ab" * 32},
                  "review_cutoff": 0.5, "policy": "synthetic", "review_fraction": 0.2, "stage_order": order,
                  "epochs": [{"start": 30 * i, "stage": s, "confidence": 0.8, "entropy": 0.3, "margin": 0.6,
                              "review": False} for i, s in enumerate(stages)],
                  "probabilities": [[0.8 if name == s else 0.05 for name in order] for s in stages]}
    registry.save_analysis(rid, "staging", {"model": "v2", "calibration": False}, prediction,
                           uncertainty_events(prediction))
    backend = ReviewBackend(registry)
    context = backend.context(rid)
    night = backend.prepare_report(context)["night_overview"]
    # The synthetic EDF carries expert stages, so both are compared over the stretch both staged.
    assert night["period"] == "common" and list(night["metrics"]) == ["expert", "v2"]
    assert night["period_s"] == [0.0, 360.0]
    assert night["metrics"]["v2"]["labels"]["tst_min"] == 4.5
    assert night["metrics"]["v2"]["probabilities"]["tst_min"] == pytest.approx(12 * 0.5 * (1 - 0.8 * 3 / 12 - 0.05 * 9 / 12))
    assert night["provenance"]["v2"]["model_artifacts"] == {"m.joblib": "ab" * 32}
    assert night["spectrogram"]["nw"] == 3 and night["research_label"].startswith("Research result")
    exported = load_report_archive(backend.report(context, "json", "en"))
    assert exported["night_overview"]["metrics"] == json.loads(json.dumps(night["metrics"]))
    html = backend.report(context, "html", "bg").decode("utf-8")
    assert "Нощта на един поглед" in html and "Изследователски резултат. Не е клинично валидиран" in html
    assert "Общо време на сън (TST), мин" in html and "SHA" not in "" and "ab" * 32 in html


def test_stage_record_keeps_probabilities_without_changing_stages(tmp_path, monkeypatch):
    from hypnotrust.studio.registry import Registry
    from hypnotrust.studio.signal_io import synthetic_edf
    from hypnotrust.studio.sleep import model_status, stage_record
    from hypnotrust.studio.temporal_v3 import v3_status

    if model_status() != "model_available" or v3_status() != "model_available":
        pytest.skip("Frozen sklearn 1.8 runtime unavailable")
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    registry = Registry(tmp_path / "registry")
    identifier = registry.import_recording(registry.register("R1"), "synthetic.edf", synthetic_edf(), "synthetic")
    path, rec = registry.raw_path(identifier), registry.recordings()[0]
    for model in ("v2", "t3"):
        plain = stage_record(path, rec["channels"], 0.2, model=model)
        kept = stage_record(path, rec["channels"], 0.2, model=model, keep_probabilities=True)
        assert "probabilities" not in plain and "stage_order" not in plain
        assert len(kept["probabilities"]) == len(kept["epochs"]) and kept["stage_order"]
        noisy = ("probabilities", "stage_order", "epochs", "review_cutoff")
        assert {k: v for k, v in kept.items() if k not in noisy} == {k: v for k, v in plain.items() if k not in noisy}
        assert kept["review_cutoff"] == pytest.approx(plain["review_cutoff"], abs=1e-12)
        # Stages and review flags are identical; the frozen forest's parallel sums differ by ~1e-16 between
        # any two calls (also without this flag), so confidences are compared to 1e-12.
        assert [(e["start"], e["stage"], e["review"]) for e in kept["epochs"]] == \
            [(e["start"], e["stage"], e["review"]) for e in plain["epochs"]]
        assert [e["confidence"] for e in kept["epochs"]] == pytest.approx([e["confidence"] for e in plain["epochs"]],
                                                                         abs=1e-12)
        hypnodensity(kept["epochs"], kept["probabilities"], kept["stage_order"], source=model)
