"""Checkpoints, fixed interval grids and scope enforcement on synthetic EDF only."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from hypnotrust.studio import full_night
from hypnotrust.studio.full_night import NightJobs
from hypnotrust.studio.quality import DEFAULT_QUALITY, deviations, measure_block, quality_flags, window_count
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.signal_io import open_edf, synthetic_edf
from hypnotrust.studio.sleep_edf import COHORT, DEVELOPMENT_NIGHTS, NIGHTS_BY_KEY
from hypnotrust.studio.spectral import DEFAULT_BANDS


@pytest.fixture
def permitted_fixture(tmp_path, monkeypatch):
    registry = Registry(tmp_path / "studio")
    canonical = DEVELOPMENT_NIGHTS[0]
    edf = synthetic_edf()
    night = replace(canonical, psg=replace(canonical.psg, digest=sha256(edf.getvalue()).hexdigest()))
    monkeypatch.setitem(NIGHTS_BY_KEY, night.key, night)
    registry.register(night.participant, COHORT)
    identifier = registry.import_recording(night.participant, night.psg.name, edf, "sleep_edf", night=night)

    def fake_predictions(registry, recording, start, end, review_fraction):
        epochs = [{"start": tick, "stage": "N2", "confidence": 0.8, "entropy": 0.2, "margin": 0.7,
                   "review": tick == 30} for tick in range(0, 360, 30) if start <= tick and tick + 30 <= end]
        return {"v2": {"source": "predicted", "epochs": epochs, "review_cutoff": 0.8, "policy": "v3",
                       "review_fraction": review_fraction}}

    monkeypatch.setattr(full_night, "cached_stage_versions", fake_predictions)
    return registry, registry.recordings()[0], NightJobs(registry)


def test_native_block_equivalence_and_fractional_boundaries(permitted_fixture):
    registry, record, _ = permitted_fixture
    edf = open_edf(registry.raw_path(record["id"]))
    # The second EEG channel and low-rate SpO2 exercise independent grids.
    channels = [ch for ch in record["channels"] if ch["index"] in (0, 1, 5)]
    start, stop, span = 1.035, 35.245, 1.01
    count = window_count(start, stop, span)
    assert count == 33
    complete = measure_block(edf, channels, start, span, 0, count, 50.0, DEFAULT_BANDS)
    chunks = [row for first in range(0, count, 7) for row in
              measure_block(edf, channels, start, span, first, min(7, count - first), 50.0, DEFAULT_BANDS)]
    arrange = lambda row: (row["channel"], row["start"])
    assert sorted(chunks, key=arrange) == sorted(complete, key=arrange)
    for channel in channels:
        rows = [r for r in complete if r["channel"] == channel["index"]]
        assert rows[0]["start"] == start and rows[-1]["end"] == 34.365
        assert all(a["end"] == b["start"] for a, b in zip(rows, rows[1:]))
    assert sorted(quality_flags(chunks, DEFAULT_QUALITY), key=arrange) == sorted(
        quality_flags(complete, DEFAULT_QUALITY), key=arrange)


def test_interruption_resume_and_reuse_without_duplicate_events(permitted_fixture, monkeypatch):
    registry, recording, jobs = permitted_fixture
    identifier = jobs.enqueue(recording, chunk_windows=11)
    measure = full_night.measure_block

    def interrupt(edf, channels, start, span, first, count, line, bands):
        if first:
            raise KeyboardInterrupt
        return measure(edf, channels, start, span, first, count, line, bands)

    monkeypatch.setattr(full_night, "measure_block", interrupt)
    with pytest.raises(KeyboardInterrupt):
        jobs.work()
    assert jobs.status(identifier)[0]["analyzed_seconds"] == 55
    assert jobs.status(identifier)[0]["state"] == "interrupted"
    # Also exercise a worker that disappears without a state update.
    with registry.connect() as db:
        db.execute("UPDATE night_jobs SET state='running' WHERE id=?", (identifier,))
    visited = []

    def observe(edf, channels, start, span, first, count, line, bands):
        visited.append(first)
        return measure(edf, channels, start, span, first, count, line, bands)

    monkeypatch.setattr(full_night, "measure_block", observe)
    NightJobs(Registry(registry.root)).work()
    assert visited[0] == 11 and 0 not in visited
    complete = jobs.status(identifier)[0]
    assert complete["state"] == "complete" and complete["coverage"] == 1
    assert complete["summary"]["staged_seconds"] == 360
    progress = registry.progress()[recording["id"]]
    assert progress["kinds"]["quality"] == progress["kinds"]["staging"] == "complete"
    # HT-SCI-002 F002 also reports measured spectral support from the same night job.
    assert progress["coverage"] == pytest.approx({"quality": 1.0, "staging": 1.0, "spectral": 1.0})
    analyses = complete["summary"]["analyses"]
    most = registry.analysis(analyses["quality"])
    assert most["result"]["window_count"] == 72 * 2
    assert most["result"]["baseline_scope"] == "recording"
    assert [entry["windows"] for entry in most["result"]["mains_coverage"]] == [72, 72]
    assert most["result"]["features"][0]["sample_support"]["sample_start_index"] == 0
    candidates = registry.events(analyses["quality"])
    assert len({(e["start"], e["end"], e["channel"], e["method"]) for e in candidates}) == len(candidates)
    assert jobs.enqueue(recording, chunk_windows=11) == identifier
    jobs.work()
    assert jobs.status(identifier)[0] == complete


def test_cancellation_and_partial_actual_coverage(permitted_fixture, monkeypatch):
    registry, recording, jobs = permitted_fixture
    identifier = jobs.enqueue(recording, start=2, end=98, chunk_windows=3)
    measure = full_night.measure_block

    def cancel(edf, channels, start, span, first, count, line, bands):
        if first == 3:
            jobs.cancel(identifier)
        return measure(edf, channels, start, span, first, count, line, bands)

    monkeypatch.setattr(full_night, "measure_block", cancel)
    jobs.work()
    assert jobs.status(identifier)[0]["state"] == "canceled"
    assert jobs.status(identifier)[0]["analyzed_seconds"] == 15
    monkeypatch.setattr(full_night, "measure_block", measure)
    jobs.resume(identifier)
    jobs.work()
    outcome = jobs.status(identifier)[0]
    assert outcome["state"] == "partial"
    assert outcome["analyzed_seconds"] == 95
    assert outcome["summary"]["requested_end"] == 98
    assert outcome["summary"]["unmeasured_tail_seconds"] == 1
    assert outcome["summary"]["staged_seconds"] == 60
    assert outcome["summary"]["baseline_scope"] == "interval"
    progress = registry.progress()[recording["id"]]
    assert progress["kinds"]["quality"] == progress["kinds"]["staging"] == "partial"
    # HT-SCI-002 F002 derives coverage from merged measured intervals, so compare within float tolerance.
    assert progress["coverage"] == pytest.approx({"quality": 95 / 360, "staging": 60 / 360, "spectral": 95 / 360})


def test_rejects_protected_changed_corrupt_and_missing_channels(permitted_fixture, monkeypatch):
    registry, recording, jobs = permitted_fixture
    for participant in ("SC409", "SC410", "SC419"):
        with pytest.raises(ValueError, match="outside_development"):
            jobs.enqueue(recording | {"participant": participant})
    with pytest.raises(ValueError, match="no_common_bandwidth"):
        jobs.enqueue(recording | {"channels": []})
    identifier = jobs.enqueue(recording)
    raw = registry.raw_path(recording["id"])
    exact = raw.read_bytes()
    raw.write_bytes(b"bad")
    jobs.work()
    assert jobs.status(identifier)[0]["error"] == "checksum_mismatch"
    assert jobs.status(identifier)[0]["analyzed_seconds"] == 0
    monkeypatch.setattr(full_night, "approved_path", lambda *_: raw)
    jobs.resume(identifier)
    jobs.work()
    assert jobs.status(identifier)[0]["error"] == "corrupt_edf"
    raw.write_bytes(exact)


def test_zero_variance_and_mad_are_explicit():
    rows = [{"channel": 0, "start": i * 5, "end": (i + 1) * 5, "unit": "µV",
             "invalid_fraction": 0, "range": 0.0, "clipped_fraction": 0.0, "peak": 0.0, "jump": 0.0,
             "variance": 0.0, "rms": 0.0, "hf_fraction": None, "line_fraction": None,
             "relative_delta": None, "band_entropy": None} for i in range(12)]
    assert {event["method"] for event in quality_flags(rows, DEFAULT_QUALITY)} == {"flatline"}
    summary, events = deviations(rows, 4)
    assert not events
    baselines = {r["metric"]: r["status"] for r in summary["baselines"]}
    assert baselines["variance"] == baselines["rms"] == "zero_mad"
    assert baselines["relative_delta"] == "insufficient"


def test_studio_reads_saved_full_night_deviations(permitted_fixture, monkeypatch):
    registry, recording, jobs = permitted_fixture
    jobs.enqueue(recording)
    jobs.work()
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(registry.root))
    app = AppTest.from_file(Path(__file__).resolve().parents[2] / "app" / "studio.py").run()
    app.sidebar.button(key="nav_deviations").click().run()
    assert not app.exception and not app.error
    assert app.get("plotly_chart")
