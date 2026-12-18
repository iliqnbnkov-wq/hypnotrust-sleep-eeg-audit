"""The explicit SC410-SC419 exception (Temporal V3 secondary set) and everything that stays protected."""

import io
import json
from pathlib import Path

import pytest

from hypnotrust.studio.datasets import V3_SECONDARY_PARTICIPANTS, check_identifier, check_scope, check_upload
from hypnotrust.studio.registry import Registry

REPO = Path(__file__).resolve().parents[2]
SPLIT = json.loads((REPO / "experiments" / "v3_expanded_sleep_edf" / "LOCKED_SPLIT.json").read_text(encoding="utf-8"))
LOCKED = SPLIT["roles"]["locked_test"]


def test_allowlist_is_exactly_the_locked_split_secondary_role():
    assert V3_SECONDARY_PARTICIPANTS == frozenset(SPLIT["roles"]["secondary_external"])
    assert len(V3_SECONDARY_PARTICIPANTS) == 10
    assert not V3_SECONDARY_PARTICIPANTS & set(LOCKED)
    assert not V3_SECONDARY_PARTICIPANTS & set(SPLIT["roles"]["development"])
    assert not V3_SECONDARY_PARTICIPANTS & {f"SC40{i}" for i in range(10)}  # V2 training SC400-408, holdout SC409


@pytest.mark.parametrize("participant", sorted(V3_SECONDARY_PARTICIPANTS))
def test_secondary_participants_and_their_files_are_accepted_only_as_the_labelled_set(participant):
    assert check_identifier(participant, secondary=True) == participant
    with pytest.raises(ValueError, match="protected_recording"):
        check_identifier(participant)
    for suffix, annotations in (("E0-PSG.edf", False), ("EC-Hypnogram.edf", True)):
        name = f"{participant}1{suffix}"
        check_upload(name, "sleep_edf_v3_secondary", participant, annotations=annotations)
        for dataset in ("local", "sleep_edf", "clinical"):
            with pytest.raises(ValueError, match="protected_recording"):
                check_upload(name, dataset, participant, annotations=annotations)
    with pytest.raises(ValueError, match="v3_secondary_only"):
        check_upload(f"{participant}1E0-PSG.edf", "sleep_edf_v3_secondary", "SC400")


@pytest.mark.parametrize("participant", LOCKED + ["SC409", "SC420", "SC499"])
def test_locked_test_sc409_and_all_other_participants_stay_protected(participant):
    for value in (participant, f"{participant}1E0-PSG.edf", participant.lower(), f"notes {participant} x"):
        with pytest.raises(ValueError, match="protected_recording"):
            check_scope(value)
    with pytest.raises(ValueError, match="protected_recording"):
        check_upload(f"{participant}1E0-PSG.edf", "sleep_edf_v3_secondary", participant)


@pytest.mark.parametrize("value", ["SC410 SC422", "sc4sc41022", "SC4191 subject 9", "SC4101E0 participant09"])
def test_an_allowed_code_cannot_hide_a_protected_one(value):
    with pytest.raises(ValueError, match="protected_recording"):
        check_scope(value, secondary=True)
    check_scope("SC4101E0-PSG.edf", "SC410", secondary=True)
    with pytest.raises(ValueError, match="protected_recording"):
        check_scope("SC4101E0-PSG.edf")


def test_registry_rejects_a_locked_file_before_reading_it(tmp_path):
    registry = Registry(tmp_path / "registry")
    registry.register("SC410", "external")

    class Untouched(io.BytesIO):
        def read(self, *args):
            pytest.fail("Protected recording contents were accessed")

    with pytest.raises(ValueError, match="protected_recording"):
        registry.import_recording("SC410", "SC4221E0-PSG.edf", Untouched(), "sleep_edf_v3_secondary")
    with pytest.raises(ValueError, match="protected_recording"):
        registry.register("SC422", "external")
    with pytest.raises(ValueError, match="protected_recording"):
        registry.register("SC411", "development")  # only the external cohort may hold SC410-SC419
    person = registry.register("R1")
    with pytest.raises(ValueError, match="protected_recording"):
        registry.import_recording(person, "SC4111E0-PSG.edf", Untouched(), "local")


def test_secondary_night_imports_stages_and_takes_a_review_decision(tmp_path, monkeypatch):
    from hypnotrust.studio.quality import DEFAULT_QUALITY, scan
    from hypnotrust.studio.review_backend import ReviewBackend
    from hypnotrust.studio.signal_io import open_edf, synthetic_edf

    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    registry = Registry(tmp_path / "registry")
    assert registry.register("SC410", "external", "V3 secondary set") == "SC410"
    rid = registry.import_recording("SC410", "SC4101E0-PSG.edf", synthetic_edf(), "sleep_edf_v3_secondary")
    record = registry.recording(rid)
    assert record["dataset"] == "sleep_edf_v3_secondary"
    eeg = [ch for ch in record["channels"] if ch["kind"] == "EEG"]
    result, flags = scan(open_edf(registry.raw_path(rid)), eeg, 0.0, record["duration"], DEFAULT_QUALITY)
    registry.save_analysis(rid, "quality", DEFAULT_QUALITY | {"channel_ids": [c["index"] for c in eeg],
                           "recording_sha256": record["digest"], "start": 0.0, "end": record["duration"]}, result, flags)
    backend = ReviewBackend(registry)
    context = backend.context(rid)
    queue = backend.queue(context)
    assert queue["groups"]
    group = queue["groups"][0]
    detail = backend.group(context, group["id"])
    revision = detail["history"][0]["id"] if detail["history"] else None
    backend.decide(context, group["id"], "expected_variation", expected_revision=revision, notes="test")
    registry.register("R2", "development")
    with pytest.raises(ValueError, match="v3_secondary_only"):
        registry.import_recording("R2", "SC4121E0-PSG.edf", synthetic_edf(), "sleep_edf_v3_secondary")
