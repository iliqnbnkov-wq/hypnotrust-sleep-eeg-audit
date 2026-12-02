from io import BytesIO

import edfio
import numpy as np
import pytest

from hypnotrust.studio.registry import Registry
from hypnotrust.studio.ux.integration import WorkstationReview
from hypnotrust.studio.ux.measurement import measure_interval
from hypnotrust.studio.ux.timeline import TimeWindow, bounded_window


def test_known_sinusoid():
    times = np.arange(8) / 40 + 10
    signal = 12 * np.cos(2 * np.pi * 10 * (times - 10))
    result = measure_interval(times, signal, 0, 7)
    assert result["Δt (s)"] == pytest.approx(0.175)
    assert result["ΔV"] == pytest.approx(-12)
    assert result["|peak|"] == pytest.approx(12)
    assert result["peak-to-peak"] == pytest.approx(24)
    assert result["RMS"] == pytest.approx(12 / np.sqrt(2))


def test_single_sample_and_unavailable():
    assert measure_interval([0], [-4], 0, 0)["RMS"] == 4
    with pytest.raises(ValueError):
        measure_interval([0], [np.nan], 0, 0)

def test_reversed_cursors_and_precision_late_in_recording():
    times = 100_000 + np.arange(3) / 512
    values = np.array([3.0, -4.0, 0.0])
    first = measure_interval(times, values, 0, 2, fs=512)
    reversed_pair = measure_interval(times, values, 2, 0, fs=512)
    assert reversed_pair["Δt (s)"] == -2 / 512
    assert reversed_pair["ΔV"] == 3
    assert reversed_pair["RMS"] == first["RMS"] == pytest.approx(5 / np.sqrt(3))
    assert reversed_pair["peak-to-peak"] == first["peak-to-peak"] == 7


def test_window_bounds_and_short_recording():
    short = bounded_window(0.125, 70, 30)
    assert (short.start, short.end) == (0.0, 0.125)
    final = bounded_window(100.125, 100.125, 10.0)
    assert (final.start, final.end) == (90.125, 100.125)
    assert bounded_window(900, -20, 800).span == 300

def test_original_samples_are_clipped_to_half_open_display_window(tmp_path):
    target = BytesIO()
    raw = edfio.EdfSignal(np.arange(8), 4, label="EEG", physical_dimension="uV", physical_range=(-8, 8))
    edfio.Edf([raw], data_record_duration=1).write(target)
    target.seek(0)
    db = Registry(tmp_path / "measurements")
    person = db.register("SIM-MEASURE", "Synthetic")
    record = db.import_recording(person, "analytic.edf", target, "synthetic")
    review = WorkstationReview.capture(db, record)
    window = review.native_trace(TimeWindow(0.26, 0.52), 0)
    np.testing.assert_array_equal(window.time, [0.5, 0.75])
    np.testing.assert_allclose(window.values, [2, 3], atol=0.001)
    final = review.native_trace(TimeWindow(1.49, 0.51), 0)
    np.testing.assert_array_equal(final.time, [1.5, 1.75])
    np.testing.assert_allclose(final.values, [6, 7], atol=0.001)
    with pytest.raises(ValueError, match="no_measurable"):
        review.native_trace(TimeWindow(1.9, 0.1), 0)
