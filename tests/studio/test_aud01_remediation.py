"""Synthetic regression checks for HT-P3-AUD-01."""

from io import BytesIO

import edfio
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from hypnotrust.studio.i18n import translate
from hypnotrust.studio.quality import DEFAULT_QUALITY, SAMPLE_ROUNDING, measure_window, scan
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.signal_io import open_edf


def register_qc_fixture(registry, frequency=50):
    channels = []
    for label, fs in (("EEG narrow grid", 100), ("EEG wide grid", 160)):
        t = np.arange(8 * fs) / fs
        x = 10 * np.cos(2 * np.pi * 10 * t) + 20 * np.cos(2 * np.pi * frequency * t) * (t < 4)
        x[1] += .5
        x[401] += .75
        channels.append(edfio.EdfSignal(x, fs, label=label, physical_dimension="uV", physical_range=(-100, 100)))
    stream = BytesIO()
    edfio.Edf(channels, data_record_duration=1).write(stream)
    stream.seek(0)
    participant = registry.register("AUD01-REGRESSION", "synthetic")
    return registry.import_recording(participant, "synthetic-qc.edf", stream, "synthetic")


@pytest.mark.parametrize("frequency", [50, 60])
def test_mains_coverage_separates_unavailable_below_and_above_threshold(tmp_path, frequency):
    registry = Registry(tmp_path / "qc")
    recording = register_qc_fixture(registry, frequency)
    channel_rows = registry.recording(recording)["channels"]
    result, flags = scan(open_edf(registry.raw_path(recording)), channel_rows, 0, 8,
                         DEFAULT_QUALITY | {"line_hz": frequency, "window": 4.0})
    narrow, wide = result["mains_coverage"]
    assert narrow["channel"] == 0 and wide["channel"] == 1
    assert narrow["frequency_hz"] == wide["frequency_hz"] == frequency
    assert narrow["assessed_windows"] == 0 and narrow["unavailable_windows"] == 2
    assert narrow["unavailable_reasons"] == {"mains_band_unavailable": 2}
    assert wide["assessed_windows"] == 2 and wide["unavailable_windows"] == 0
    assert wide["at_or_below_threshold_windows"] == wide["above_threshold_windows"] == 1
    assert [(event["channel"], event["start"]) for event in flags if event["method"] == "mains"] == [(1, 0)]

    def row(samples):
        return measure_window(samples, 160, (-100, 100), frequency)

    assert row(np.ones(640))["mains_unavailable_reason"] == "mains_no_reference_power"
    assert row([0] * 7)["mains_unavailable_reason"] == "mains_short_window"
    assert row([np.nan] + [0] * 99)["mains_unavailable_reason"] == "mains_invalid_samples"


@pytest.mark.parametrize("language", ["en", "bg"])
@pytest.mark.parametrize("workstation", [False, True])
def test_qc_page_reports_channel_coverage_and_persists_it(tmp_path, language, workstation):
    registry = Registry(tmp_path / "qc")
    recording = register_qc_fixture(registry)
    app = AppTest.from_string(f"""
from pathlib import Path
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.ui_common import UI
from hypnotrust.studio.ui_analysis import quality_page as legacy_quality
from hypnotrust.studio.ux.pages_analysis import quality_page
from hypnotrust.studio.ux.shell import UXContext, UXUI
from hypnotrust.studio.ux.tokens import get_tokens
registry = Registry(Path({str(registry.root)!r}))
record = registry.recording({recording!r})
if {workstation!r}:
    ui = UXUI(registry, {language!r}, [record], record)
    quality_page(UXContext(ui, get_tokens("light"), "quality", {{}}, None, False))
else:
    legacy_quality(UI(registry, {language!r}, [record], record))
""").run()
    key = ("ux_qc_" if workstation else "qc_") + recording
    app.number_input(key=key + "window").set_value(4.0)
    next(widget for widget in app.button if widget.label == translate(language, "run_quality")).click().run()
    assert not app.exception and not app.error
    captions = [item.value for item in app.caption]
    assert any("EEG narrow grid" in line and "50 Hz" in line and "0/2" in line
               and translate(language, "mains_band_unavailable") in line for line in captions)
    assert any("EEG wide grid" in line and "50 Hz" in line and "2/2" in line for line in captions)
    recent = Registry(registry.root).latest(recording)["quality"]["result"]
    assert [(row["assessed_windows"], row["unavailable_windows"]) for row in recent["mains_coverage"]] == [(0, 2), (2, 0)]
    assert recent["features"][0]["sample_support"]["rounding"] == SAMPLE_ROUNDING


def test_fractional_qc_preserves_nominal_grid_and_actual_sample_indices(tmp_path):
    registry = Registry(tmp_path / "qc")
    recording = register_qc_fixture(registry)
    rec = registry.recording(recording)
    edf = open_edf(registry.raw_path(recording))
    result, flags = scan(edf, rec["channels"][:1], .011, 4.811,
                         DEFAULT_QUALITY | {"window": 4.0, "amplitude_uv": 1.0})
    feature, = result["features"]
    support = feature["sample_support"]
    assert [feature["start"], feature["end"]] == [.011, 4.011]
    assert [result["requested_start"], result["requested_end"], result["scan_end"]] == [.011, 4.811, 4.011]
    assert support == {
        "requested_start_s": .011, "requested_end_s": 4.011,
        "sample_start_s": .01, "sample_end_s": 4.01, "sample_start_index": 1,
        "sample_end_index_exclusive": 401, "sampling_frequency_hz": 100.0,
        "rounding": SAMPLE_ROUNDING,
    }
    native = edf.signals[0].data
    assert feature["rms"] == pytest.approx(np.sqrt(np.mean(native[1:401] ** 2)))
    assert abs(feature["rms"] - np.sqrt(np.mean(native[2:402] ** 2))) > 1e-5
    del edf
    revision = registry.save_analysis(recording, "quality", {"channel_ids": [0]}, result, flags)
    amplitude = next(e for e in registry.events(revision) if e["method"] == "amplitude")
    assert amplitude["threshold"]["sample_support"] == support
    assert [amplitude["start"], amplitude["end"]] == [.011, 4.011]
    backend = ReviewBackend(registry)
    window = {"recording": recording, "recording_sha256": rec["digest"], "channel_indices": (0,),
              "sampling": "native", "start": support["sample_start_s"], "end": support["sample_end_s"]}
    trace, = backend.signal(window)["channels"]
    assert trace["sample_count"] == 400
    assert trace["elapsed_s"][0] == .01 and trace["elapsed_s"][-1] == 4.0
    assert trace["values"] == pytest.approx(native[1:401].tolist())
