from datetime import time
from io import BytesIO

import edfio
import numpy as np
import pytest

from hypnotrust.studio.datasets import channel_kind
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.signal_io import annotated_epochs, inspect_edf, open_edf, read_window, synthetic_edf
from hypnotrust.studio.sleep import recording_annotations


def test_native_rates_voltage_units_and_synthetic_annotations(tmp_path):
    fs = 125
    signal = edfio.EdfSignal(np.ones(fs * 2) * 0.035, fs, label="EEG C3-A2",
                             physical_dimension="mV", physical_range=(-0.1, 0.1))
    oxygen = edfio.EdfSignal(np.array([96.0, 94.0]), 1, label="SpO2",
                             physical_dimension="%", physical_range=(0, 100))
    path = tmp_path / "signals.edf"
    edfio.Edf([signal, oxygen], data_record_duration=1).write(path)
    duration, metadata = inspect_edf(path, {})
    assert duration == 2
    assert [c["fs"] for c in metadata] == [125, 1]
    edf = open_edf(path)
    wave = read_window(edf, metadata[0], 0.5, 1)
    assert wave.unit == "µV"
    assert wave.time[0] == pytest.approx(round(0.5 * fs) / fs)
    assert len(wave.values) == 126  # round-to-nearest sample endpoints, ties-to-even
    assert wave.values == pytest.approx(35, abs=0.01)
    saturation = read_window(edf, metadata[1], 0, 2)
    assert saturation.unit == "%"
    assert saturation.values == pytest.approx([96, 94], abs=0.002)
    with pytest.raises(ValueError, match="invalid_window"):
        read_window(edf, metadata[0], 2, 1)
    del edf

    fixture = tmp_path / "demo.edf"
    fixture.write_bytes(synthetic_edf().getvalue())
    stages = annotated_epochs(open_edf(fixture))
    assert len(stages) == 12
    assert stages[3] == {"start": 90, "stage": "N3"}


def test_persistent_participants_recordings_and_removal(tmp_path):
    registry = Registry(tmp_path / "data")
    code = registry.register("sub-a", "Study A", "notes")
    first = registry.import_recording(code, "research.edf", synthetic_edf(), "synthetic")
    second = registry.import_recording(code, "another.edf", synthetic_edf(1), "synthetic")
    assert first != second
    repeated = Registry(tmp_path / "data")
    assert [p["id"] for p in repeated.participants()] == ["SUB-A"]
    rows = repeated.recordings()
    assert len(rows) == 2
    assert set(row["participant"] for row in rows) == {"SUB-A"}
    assert all(row["dataset"] == "synthetic" and len(row["digest"]) == 64 for row in rows)
    path = repeated.raw_path(first)
    assert "research.edf" not in path.name
    with pytest.raises(ValueError, match="duplicate_recording"):
        registry.import_recording(code, "same.edf", synthetic_edf(), "synthetic")
    assert len(list(registry.raw.glob("*.edf"))) == 2
    with pytest.raises(ValueError, match="confirm_remove"):
        repeated.remove_recording(first)
    assert path.is_file()
    repeated.remove_recording(first, confirmed=True)
    assert not path.exists()
    assert len(registry.recordings()) == 1


def test_attach_annotation_only_edf_preserves_source_and_validates_alignment(tmp_path):
    registry = Registry(tmp_path / "store")
    person = registry.register("R1")
    rec = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")

    def hypnogram(start_time=time(), onset=90, length=120):
        target = BytesIO()
        edfio.Edf([], starttime=start_time, annotations=[
            edfio.EdfAnnotation(0, 60, "Sleep stage 2"),
            edfio.EdfAnnotation(onset, length, "Sleep stage 3"),
            edfio.EdfAnnotation(360, 60, "Sleep stage ?"),
        ]).write(target)
        target.seek(0)
        return target

    assert recording_annotations(registry, rec)["provenance"]["origin"] == "annotations_embedded"
    with pytest.raises(ValueError, match="confirm_annotation"):
        registry.attach_annotations(rec, "hyp.edf", hypnogram())
    for bad in (hypnogram(time(0, 0, 1)), hypnogram(onset=91), hypnogram(length=300)):
        with pytest.raises(ValueError, match="annotation_alignment"):
            registry.attach_annotations(rec, "hyp.edf", bad, confirmed=True)
    with pytest.raises(ValueError, match="invalid_hypnogram"):
        registry.attach_annotations(rec, "hyp.edf", synthetic_edf(), confirmed=True)
    revision = registry.attach_annotations(rec, "hyp.edf", hypnogram(), confirmed=True)
    manual = recording_annotations(Registry(tmp_path / "store"), rec)
    assert manual["provenance"]["origin"] == "annotations_companion"
    assert manual["provenance"]["revision"] == revision
    assert len(manual["provenance"]["sha256"]) == 64
    assert [row["stage"] for row in manual["epochs"][:4]] == ["N2", "N2", "Unknown", "N3"]
    with pytest.raises(ValueError, match="duplicate_annotations"):
        registry.attach_annotations(rec, "hyp.edf", hypnogram(), confirmed=True)
    assert list(registry.raw.iterdir()) == [registry.raw_path(rec)]
    registry.remove_recording(rec, confirmed=True)
    assert registry.latest_annotations(rec) is None


def test_protected_filenames_are_rejected_before_stream_access(tmp_path):
    class MustNotRead:
        def read(self, size):
            pytest.fail("Protected recording contents were accessed")

    registry = Registry(tmp_path / "store")
    person = registry.register("R1")
    for filename in ["SC4091E0-PSG.edf", "sc4102E0-PSG.edf", "SC4591-PSG.edf", "Subject_09.edf"]:
        with pytest.raises(ValueError, match="protected_recording"):
            registry.import_recording(person, filename, MustNotRead(), "local")
    with pytest.raises(ValueError, match="protected_recording"):
        registry.register("SC409")
    assert not list(registry.raw.iterdir())
    rec = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    with pytest.raises(ValueError, match="protected_recording"):
        registry.attach_annotations(rec, "SC4091-Hypnogram.edf", MustNotRead(), confirmed=True)


def test_bad_imports_cleanup_and_dataset_mapping(tmp_path):
    registry = Registry(tmp_path / "store")
    person = registry.register("R1")
    for payload in [b"broken", b"0".ljust(192) + b"EDF+D".ljust(64)]:
        with pytest.raises(ValueError):
            registry.import_recording(person, "broken.edf", BytesIO(payload), "local")
    assert not registry.recordings()
    assert not list(registry.raw.iterdir())
    registry.set_setting("mapping:local", {"EEG Fpz-Cz": "Other"})
    identifier = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "local")
    assert registry.recordings()[0]["channels"][0]["kind"] == "Other"
    registry.raw_path(identifier).unlink()
    with pytest.raises(ValueError, match="recording_missing"):
        registry.raw_path(identifier)
    with pytest.raises(ValueError, match="invalid_mapping"):
        registry.set_setting("mapping:local", {"EEG": "something"})
    with pytest.raises(ValueError, match="development_only"):
        registry.import_recording(person, "unknown.edf", BytesIO(), "sleep_edf")
    with pytest.raises(ValueError, match="dataset_unavailable"):
        registry.import_recording(person, "unknown.edf", BytesIO(), "shhs")
    for name, kind in [("ECG lead", "ECG"), ("Chin EMG", "EMG"), ("Abd effort", "Abdominal"),
                       ("Resp belt", "Respiratory"), ("Unknown", "Other")]:
        assert channel_kind(name) == kind


def test_storage_cannot_be_inside_a_git_tree(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="registry_inside_git"):
        Registry(tmp_path / "store")
