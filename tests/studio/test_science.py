from types import SimpleNamespace

import numpy as np
import pytest

from hypnotrust.studio.quality import DEFAULT_QUALITY, deviations, measure_window, scan
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.research import cognitive_features, coherence, oxygen_summary, participant_summary, participant_trajectory
from hypnotrust.studio.signal_io import open_edf, synthetic_edf
from hypnotrust.studio.sleep import boundaries, delta_trajectories, inputs_supported, model_status, stage_record, stage_summary
from hypnotrust.studio.spectral import band_power, describe, display_indices, fft, process, spectrogram


def test_fft_psd_and_band_integral_for_known_tone():
    fs = 100
    y = 12 * np.sin(2 * np.pi * 10 * np.arange(1200) / fs)
    f, a = fft(y, fs)
    assert f[np.argmax(a)] == pytest.approx(10)
    assert a.max() == pytest.approx(12)
    stats, frequencies, density = describe(y, fs)
    assert stats["dominant_hz"] == pytest.approx(10)
    assert stats["rms"] == pytest.approx(12 / np.sqrt(2))
    assert stats["band_power"]["alpha"] == pytest.approx(72, rel=0.002)
    assert stats["relative_power"]["alpha"] == pytest.approx(1, rel=0.002)
    assert band_power(frequencies, density, 30, 55) is None
    f, t, z = spectrogram(y, fs)
    assert z.shape == (len(f), len(t))
    assert f[np.argmax(z[:, 0])] == pytest.approx(10)
    assert display_indices(10000).size == 4500
    assert len(y) == 1200


def test_filtering_units_short_invalid_nyquist_and_zero_power():
    fs = 200
    t = np.arange(4000) / fs
    x = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t)
    original = x.copy()
    filtered = process(x, fs, notch=50)
    f, a = fft(filtered, fs)
    assert a[np.argmin(abs(f - 50))] < 0.02
    assert a[np.argmin(abs(f - 10))] > 0.99
    assert np.array_equal(x, original)
    with pytest.raises(ValueError, match="filter_nyquist"):
        process(x, fs, (0.5, 100))
    with pytest.raises(ValueError, match="filter_too_short"):
        process(x[:9], fs, (0.5, 30))
    with pytest.raises(ValueError, match="invalid_sampling"):
        fft(x, 0)
    with pytest.raises(ValueError, match="short_window"):
        describe(x[:7], fs)
    with pytest.raises(ValueError, match="invalid_signal"):
        describe(np.r_[x, np.nan], fs)
    stats, _, _ = describe(np.zeros(100), 40)
    assert stats["band_power"]["gamma"] is None
    assert stats["spectral_entropy"] is None
    assert stats["dominant_hz"] is None


def _record(tmp_path):
    registry = Registry(tmp_path / "registry")
    person = registry.register("R1")
    identifier = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    rec = registry.recordings()[0]
    return registry, registry.raw_path(identifier), rec


def test_quality_flags_and_annotation_transitions(tmp_path):
    registry, path, rec = _record(tmp_path)
    edf = open_edf(path)
    result, flags = scan(edf, rec["channels"][:2], 0, edf.duration, DEFAULT_QUALITY)
    assert result["window_count"] == 2 * 72
    assert any(e["method"] == "flatline" and e["start"] == 30 for e in flags)
    assert any(e["method"] == "clipping" and e["start"] == 260 for e in flags)
    assert any(e["method"] == "amplitude" and e["start"] == 260 for e in flags)
    invalid = measure_window([0.0, np.nan, 2.0], 100, (-10, 10), 50)
    assert invalid["invalid_fraction"] == pytest.approx(1 / 3)
    assert invalid["jump"] is None
    from hypnotrust.studio.signal_io import annotated_epochs
    epochs = annotated_epochs(edf)
    transitions = boundaries(epochs, 3)
    assert transitions == [{"start": 90, "direction": "N2→N3"}, {"start": 210, "direction": "N3→N2"}]
    rows = delta_trajectories(edf, rec["channels"][0], epochs, 3, 30)
    assert len(rows) == 22
    assert {row["start"] for row in rows} == {90, 210}
    assert sorted({row["relative_s"] for row in rows}) == list(range(-25, 30, 5))
    assert all(r["power"] >= 0 and r["unit"] == "µV" for r in rows)
    del edf


def test_robust_baseline_handles_insufficient_zero_and_quality_windows():
    metric = lambda i, v: {
        "channel": 1, "start": i * 5, "end": i * 5 + 5, "unit": "µV",
        "invalid_fraction": 0, "rms": v, "variance": v, "relative_delta": None, "band_entropy": None,
    }
    empty, no_flags = deviations([metric(i, 1) for i in range(10)], 3.5)
    assert not no_flags
    assert "zero_mad" in {r["status"] for r in empty["baselines"]}
    assert "insufficient" in {r["status"] for r in empty["baselines"]}
    rows = [metric(i, 5 + (i % 5)) for i in range(20)] + [metric(20, 125), metric(21, 100)]
    _, flags = deviations(rows, 3.5, artifact_windows={(1, 105, 110)})
    assert {flag["start"] for flag in flags} == {100}
    assert flags[0]["threshold"]["measured"] == 125
    stages = [{"stage": "N2", "start": i, "confidence": 0.2} for i in range(0, 120, 30)]
    summary, flags = deviations(rows, 3.5, stages, 0.6)
    assert not flags and summary["excluded_windows"] == len(rows)


def test_analysis_summaries_do_not_bridge_unknown_or_epochs_gaps():
    data = [{"start": 0, "stage": "N2"}, {"start": 30, "stage": "Unknown"},
            {"start": 60, "stage": "N3"}, {"start": 120, "stage": "N2"}]
    durations, matrix = stage_summary(data)
    assert sum(r["percent"] or 0 for r in durations) == pytest.approx(100)
    assert sum(m["count"] for m in matrix) == 0
    assert boundaries(data, 1) == []


def test_participant_weighting_respiratory_and_cognitive_features():
    results = [{"participant": "A", "recording": "1", "delta": 1},
               {"participant": "A", "recording": "2", "delta": 3},
               {"participant": "B", "recording": "3", "delta": 8}]
    rows, summary = participant_summary(results, ("delta",))
    assert rows[0]["delta"] == 2
    assert summary[0]["mean"] == 5
    rows = [dict(participant="A", direction="N2→N3", relative_s=0, recording=r, power=v)
            for r, v in [("1", 1), ("1", 3), ("2", 8)]]
    assert participant_trajectory(rows)[0]["power"] == 5
    assert oxygen_summary([95, 88, 104, np.nan], "%")["fraction_below_90"] == 0.5
    assert oxygen_summary([0.96, 0.97], "a.u.") is None
    t = np.arange(1200) / 100
    values = np.sin(2 * np.pi * 10 * t) + 0.1 * np.sin(2 * np.pi * 2 * t)
    assert cognitive_features(values, 100)["alpha_peak_hz"] == 10
    f, c = coherence(values, values * 2, 100)
    assert c[np.argmax(f == 10)] > 0.99


def test_missing_model_and_supported_channel_contract(tmp_path):
    absent = SimpleNamespace(model_path=tmp_path / "missing.joblib", features_path=tmp_path / "features.json")
    assert model_status(absent) == "model_missing"
    assert not inputs_supported([{"label": "EEG Fpz-Cz", "fs": 100, "unit": "uV"}])


@pytest.mark.skipif(model_status() != "model_available", reason="Frozen 1.8 model runtime unavailable")
def test_read_only_model_and_existing_calibrator_on_synthetic_recording(tmp_path, monkeypatch):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Model fitting is forbidden")

    monkeypatch.setattr(RandomForestClassifier, "fit", unexpected_fit)
    monkeypatch.setattr(LogisticRegression, "fit", unexpected_fit)
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    _, path, rec = _record(tmp_path)
    assert inputs_supported(rec["channels"])
    uncalibrated = stage_record(path, rec["channels"], 0.20)
    calibrated = stage_record(path, rec["channels"], 0.20, calibration=True)
    assert len(uncalibrated["epochs"]) == len(calibrated["epochs"]) == 12
    assert sum(r["review"] for r in calibrated["epochs"]) == 3
    assert calibrated["calibrated"] and not uncalibrated["calibrated"]
    assert calibrated["epochs"] != uncalibrated["epochs"]
    assert len(calibrated["model_artifacts"]) == 3
