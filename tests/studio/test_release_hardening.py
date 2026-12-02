"""Release regressions with generated input and isolated local stores."""

import csv
from io import BytesIO, StringIO
import json

from matplotlib.figure import Figure
import pytest

from hypnotrust.studio.i18n import translate
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.signal_io import synthetic_edf


@pytest.fixture
def release_recording(tmp_path):
    registry = Registry(tmp_path / "source")
    participant = registry.register("SIM-VERIFICATION", "synthetic")
    recording = registry.import_recording(participant, "synthetic.edf", synthetic_edf(), "synthetic")
    events = [{"channel": 0, "start": start, "end": start + 5, "method": "flatline", "value": 0.1,
               "threshold": {"limit": 0.4, "unit": "µV"}, "severity": "review"} for start in (30, 95)]
    quality = registry.save_analysis(recording, "quality", {"channel_ids": [0]},
                                     {"scan_start": 30, "scan_end": 110}, events)
    return registry, participant, recording, quality


def test_registry_state_isolated_and_scope_checked_before_stream_access(tmp_path, release_recording):
    class Unreadable:
        def read(self, size):
            pytest.fail("Protected name reached the input stream")

    registry, person, recording, quality = release_recording
    separate = Registry(tmp_path / "separate")
    assert separate.register(person, "synthetic") == person
    copy = separate.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    separate.notes(copy, "Local to the copy")
    assert copy != recording
    assert separate.recording(copy)["digest"] == registry.recording(recording)["digest"]
    assert separate.latest(copy) == {}
    assert registry.recording(recording)["notes"] == ""
    assert registry.latest(recording)["quality"]["id"] == quality
    with pytest.raises(ValueError, match="unknown_recording"):
        separate.recording(recording)

    for label in ("Subject 9", "SC4091E0-PSG", "SC4102E0-PSG", "SC4192E0-PSG", "SC4751E0-PSG"):
        with pytest.raises(ValueError, match="protected_recording"):
            separate.import_recording(person, label + ".edf", Unreadable(), "local")
        with pytest.raises(ValueError, match="protected_recording"):
            separate.attach_annotations(copy, label + ".edf", Unreadable(), confirmed=True)
    assert len(list(separate.raw.iterdir())) == 1


@pytest.mark.parametrize("corrupted", [False, True])
def test_existing_report_keeps_saved_coverage_when_raw_is_unusable(release_recording, corrupted):
    registry, _, recording, quality = release_recording
    failed = registry.save_analysis(recording, "quality", {}, {}, status="failed")
    backend = ReviewBackend(registry)
    context = backend.context(recording)
    raw = registry.raw_path(recording)
    if corrupted:
        raw.write_bytes(b"corrupted EDF")
    else:
        raw.unlink()
    reason = "review_source_unverified" if corrupted else "recording_missing"
    with pytest.raises(ValueError, match=reason):
        backend.signal({"recording": recording, "recording_sha256": context["recording_sha256"],
                        "start": 30.0, "end": 35.0, "channel_indices": (0,), "sampling": "native"})
    report = json.loads(backend.report(context, "json", "en"))
    assert report["coverage"]["analyzed_seconds"] == 80
    assert report["coverage"]["coverage_percent"] == pytest.approx(100 * 80 / 360)
    assert report["stages"] == {}
    assert report["analyses"]["quality"]["id"] == quality != failed
    assert len(report["findings"]) == 2
    assert reason in report["missing"] and "uncertainty" in report["missing"]
    assert all("trace" not in row for row in report["selected_evidence"])
    assert report["capabilities"]["checks"]["eeg_visualization"]["status"] == "unavailable"


@pytest.mark.parametrize("duration_field", [b"0       ", b"nan     ", b"broken  "])
def test_invalid_edf_duration_cleans_partial_import(release_recording, duration_field):
    registry, person, recording, _ = release_recording
    payload = bytearray(synthetic_edf(variant=1).getvalue())
    payload[244:252] = duration_field
    with pytest.raises(ValueError, match="corrupt_edf|invalid_sampling"):
        registry.import_recording(person, "bad-metadata.edf", BytesIO(payload), "local")
    assert [row["id"] for row in registry.recordings()] == [recording]
    assert list(registry.raw.iterdir()) == [registry.raw_path(recording)]


@pytest.mark.parametrize("duration,channels", [(-5, "[]"), (360, "{}"), (360, '[{"index":0,"fs":0}]')])
def test_invalid_registry_metadata_is_rejected_without_opening_edf(release_recording, duration, channels, monkeypatch):
    registry, _, recording, _ = release_recording
    with registry.connect() as db:
        db.execute("UPDATE recordings SET duration=?, channels=? WHERE id=?", (duration, channels, recording))
    monkeypatch.setattr(registry, "raw_path", lambda _: pytest.fail("Invalid metadata reached raw access"))
    with pytest.raises(ValueError, match="invalid_recording_metadata"):
        ReviewBackend(registry).context(recording)
    with pytest.raises(ValueError, match="invalid_recording_metadata"):
        registry.recordings()


@pytest.mark.parametrize("language", ["en", "bg"])
def test_scoped_exports_preserve_units_review_scope_and_both_stage_sources(release_recording, language, monkeypatch):
    registry, _, recording, quality = release_recording
    staging = registry.save_analysis(recording, "staging", {}, {
        "source": "predicted", "provenance": {"model": "Synthetic release fixture"},
        "epochs": [{"start": 0, "stage": "N1", "confidence": 0.8, "entropy": 0.2, "review": False}],
    })
    backend = ReviewBackend(registry)
    context = backend.context(recording)
    selection = backend.queue(context, ReviewBudget("count", 1))["selection"]
    group = selection["selected_ids"][0]
    backend.decide(context, group, "artifact", expected_revision=None, notes="Synthetic scope test")

    def export(kind, *, scope=selection):
        return backend.report(context, kind, language, selection=scope)

    selected = json.loads(export("json"))
    full = json.loads(export("json", scope=None))
    assert selected["recording"]["digest"] == context["recording_sha256"]
    assert selected["review"]["scope"] == "review_selected_only" and selected["review"]["unique_seconds"] == 5
    assert full["review"]["scope"] == "review_full_evidence" and full["review"]["unique_seconds"] == 10
    evidence, = selected["findings"]
    assert evidence["unit"] == "µV" and evidence["value"] == 0.1 and evidence["analysis"] == quality
    assert selected["review"]["groups"][0]["human_review"]["notes"] == "Synthetic scope test"
    source = {role: value["provenance"] for role, value in selected["stages"].items()}
    assert source["annotated"]["sha256"] == context["recording_sha256"]
    assert source["predicted"]["revision"] == staging
    omitted, = {row["id"] for row in full["findings"]} - {evidence["id"]}

    def t(key):
        return translate(language, key)

    summary, row = csv.DictReader(StringIO(export("csv").decode("utf-8-sig")))
    assert json.loads(summary[t("report_stage_provenance")]) == source
    assert summary[t("digest")] == context["recording_sha256"]
    assert summary[t("review_report_scope")] == t("review_selected_only")
    assert summary[t("review_unique_s")] == "5.0"
    assert row[t("id")] == evidence["id"] and row[t("unit")] == "µV"

    html = export("html").decode()
    seen = []
    original = Figure.text

    def record_text(figure, x, y, value, *args, **kwargs):
        seen.append(value)
        return original(figure, x, y, value, *args, **kwargs)

    monkeypatch.setattr(Figure, "text", record_text)
    pdf = export("pdf")
    assert pdf.startswith(b"%PDF-")
    for page_text in (html, "\n".join(seen)):
        assert t("review_selected_only") in page_text
        assert t("annotations_embedded") in page_text and t("saved_staging") in page_text
        assert "Synthetic release fixture" in page_text and staging in page_text
        assert context["recording_sha256"] in page_text and "µV" in page_text
        assert "Synthetic scope test" in page_text
        assert omitted not in page_text
