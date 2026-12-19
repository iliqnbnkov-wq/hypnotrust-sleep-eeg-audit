"""Signal Map: electrode parsing from EDF labels, channel cards, epoch quality and band powers (synthetic data)."""

import re
from pathlib import Path

import numpy as np
import pytest

from hypnotrust.studio.i18n import MESSAGES
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.signal_io import open_edf, synthetic_edf
from hypnotrust.studio.signal_map import (
    BANDS, POSITIONS, describe_channel, electrodes, epoch_snapshot, quality_flag, relative_band_powers,
)
from hypnotrust.studio.quality import DEFAULT_QUALITY, measure_window


@pytest.mark.parametrize("label,kind,expected", [
    ("EEG Fpz-Cz", "EEG", ("Fpz", "Cz")),
    ("EEG Pz-Oz", "EEG", ("Pz", "Oz")),
    ("C4-M1", "EEG", ("C4", "M1")),
    ("EEG C3-A2", "EEG", ("C3", "M2")),
    ("F4-M1", "EEG", ("F4", "M1")),
    ("O2-M1", "EEG", ("O2", "M1")),
    ("EEG T7-P7", "EEG", ("T3", "T5")),
    ("Cz", "EEG", ("Cz",)),
    ("E1-M2", "EOG", ("E1", "M2")),
    ("EOG horizontal", "EOG", ("E1", "E2")),
    ("EMG submental", "EMG", ("Chin",)),
    ("Resp oro-nasal", "Airflow", ()),
    ("EEG Fpz-Xx", "EEG", ()),
])
def test_electrodes_come_from_the_edf_label(label, kind, expected):
    assert electrodes(label, kind) == expected
    assert all(name in POSITIONS for name in expected)


def test_channel_cards_use_the_header_rate_and_mark_low_rate_channels():
    fpz = describe_channel({"label": "EEG Fpz-Cz", "kind": "EEG", "fs": 100.0, "unit": "uV"})
    assert fpz["bipolar"] and fpz["electrodes"] == ["Fpz", "Cz"] and fpz["band_powers"]
    assert {"sm_feature_slow_waves", "sm_feature_k_complexes"} <= set(fpz["features"])
    assert describe_channel({"label": "EEG Pz-Oz", "kind": "EEG", "fs": 100.0})["features"] == [
        "sm_feature_alpha", "sm_feature_spindles"]
    emg = describe_channel({"label": "EMG submental", "kind": "EMG", "fs": 1.0, "unit": "uV"})
    assert emg["measures"] == "sm_measures_emg_envelope" and not emg["band_powers"]
    assert emg["band_note"] == "sm_band_low_rate" and emg["fs"] == 1.0
    assert not describe_channel({"label": "EEG C4-M1", "kind": "EEG", "fs": 50.0})["band_powers"]
    assert describe_channel({"label": "EEG C4-M1", "kind": "EEG", "fs": 256.0})["features"] == [
        "sm_feature_spindles", "sm_feature_k_complexes"]


def test_band_powers_match_the_staging_feature_definition():
    from core.feature_extraction import _relative_bandpowers

    rng = np.random.default_rng(5)
    fs = 100.0
    t = np.arange(3000) / fs
    epoch = 40 * np.sin(2 * np.pi * 1.5 * t) + 10 * np.sin(2 * np.pi * 10 * t) + rng.normal(0, 3, t.size)
    ours = relative_band_powers(epoch, fs)
    core = _relative_bandpowers(epoch[None, :], fs)
    assert list(ours) == list(BANDS)
    for band in BANDS:
        assert ours[band] == pytest.approx(core[band.capitalize()][0], rel=1e-12)
    assert ours["delta"] > ours["alpha"] > ours["beta"]
    assert relative_band_powers(epoch[:30], 1.0) is None


def test_quality_flags():
    fs, limits = 100.0, (-500.0, 500.0)
    t = np.arange(3000) / fs

    def flag(values, kind="EEG"):
        return quality_flag(measure_window(values, fs, limits, 50.0), kind, fs)

    assert flag(20 * np.sin(2 * np.pi * 2 * t)) == "good"
    assert flag(np.full(t.size, 3.0)) == "flat"
    clipped = np.clip(800 * np.sin(2 * np.pi * 1 * t), *limits)
    assert flag(clipped) == "clipped"
    spiky = 20 * np.sin(2 * np.pi * 2 * t)
    spiky[1500] = 400
    assert flag(spiky) == "noisy"
    assert flag(20 * np.sin(2 * np.pi * 2 * t), "Other") == "not_assessed"
    assert DEFAULT_QUALITY["flat_uv"] < 1


def test_epoch_snapshot_on_a_synthetic_recording(tmp_path):
    registry = Registry(tmp_path / "registry")
    person = registry.register("R1")
    rid = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    rec = registry.recording(rid)
    edf = open_edf(registry.raw_path(rid))
    rows = epoch_snapshot(edf, rec["channels"], 60.0)
    assert [row["label"] for row in rows] == [ch["label"] for ch in rec["channels"]]
    eeg = [row for row in rows if row["kind"] == "EEG"]
    assert eeg and all(row["bands"] and sum(row["bands"].values()) <= 1.0 + 1e-9 for row in eeg)
    assert all(row["quality"] in {"good", "noisy", "clipped", "flat", "unavailable", "not_assessed"} for row in rows)
    with pytest.raises(ValueError):
        epoch_snapshot(edf, rec["channels"], edf.duration)


def test_page_is_routed_and_every_text_key_is_translated():
    from hypnotrust.studio.ux.app import main  # noqa: F401 - import checks the route wiring
    from hypnotrust.studio.ux.shell import NAVIGATION, RECORDING_PAGES

    assert "signal_map" in NAVIGATION["signal"] and "signal_map" in RECORDING_PAGES
    root = Path(__file__).resolve().parents[2] / "src" / "hypnotrust" / "studio"
    source = (root / "signal_map.py").read_text(encoding="utf-8") + (root / "ux" / "page_signal_map.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'"(sm_[a-z_]+)"', source)) - {"sm_head", "sm_bands", "sm_epoch_"}
    keys |= {f"sm_q_{q}" for q in ("good", "noisy", "clipped", "flat", "unavailable", "not_assessed")}
    keys |= {"sm_pair", "sm_single", "signal_map"}
    missing = sorted(key for key in keys if key not in MESSAGES or not all(MESSAGES[key]))
    assert not missing
