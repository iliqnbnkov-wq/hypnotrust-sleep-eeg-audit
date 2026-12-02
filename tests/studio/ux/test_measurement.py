import numpy as np
import pytest

from hypnotrust.studio.ux.measurement import measure_interval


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
