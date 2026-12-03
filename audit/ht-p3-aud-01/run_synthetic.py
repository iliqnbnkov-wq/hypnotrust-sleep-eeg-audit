"""Run only HT-P3-AUD-01 against pinned production entry points and synthetic input."""
from __future__ import annotations

import argparse
from base64 import b64decode
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import edfio
import numpy as np
import scipy
import streamlit
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hypnotrust.studio import quality, registry, signal_io, spectral
from hypnotrust.studio.ux.integration import WorkstationReview
from hypnotrust.studio.ux.measurement import measure_interval


RTOL, ATOL = 1e-10, 1e-10
RESULTS = []

def record(name, expected, actual, *, atol=ATOL, rtol=RTOL, defect=None):
    if isinstance(expected, (int, float, np.ndarray)) and not isinstance(expected, bool):
        exp, got = np.asarray(expected), np.asarray(actual)
        same_shape = exp.shape == got.shape
        passed = same_shape and np.allclose(exp, got, atol=atol, rtol=rtol)
        if exp.ndim:
            difference = float(np.max(np.abs(exp - got))) if same_shape and exp.size else None
            peak = np.unravel_index(np.argmax(np.abs(exp)), exp.shape)
            expected = {"shape": list(exp.shape), "first": exp.flat[0].item(), "last": exp.flat[-1].item(),
                        "peak_index": [int(i) for i in peak], "at_peak": exp[peak].item()}
            actual = {"shape": list(got.shape), "first": got.flat[0].item(), "last": got.flat[-1].item(),
                      "max_abs_error": difference, "at_expected_peak": got[peak].item() if same_shape else None}
        else:
            expected, actual = exp.item(), got.item()
        tolerance = {"atol": atol, "rtol": rtol}
    else:
        passed = expected == actual
        tolerance = "exact"
    status = "PASS" if passed else ("DEFECT" if defect else "UNEXPECTED")
    RESULTS.append(dict(check=name, status=status, expected=expected, actual=actual,
                        tolerance=tolerance, finding=defect if not passed else None))

def rejection(name, expected, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError as exc:
        record(name, expected, str(exc))
    else:
        record(name, expected, "accepted")

def dft(x):
    """Direct Fourier sum, independent of the product FFT and SciPy."""
    n = len(x)
    bins = np.arange(n // 2 + 1)
    return np.exp(-2j * np.pi * bins[:, None] * np.arange(n) / n) @ x

def hann(n):
    return (1 - np.cos(2 * np.pi * np.arange(n) / n)) / 2

def onesided(n):
    weights = np.full(n // 2 + 1, 2.0)
    weights[0] = 1
    if n % 2 == 0:
        weights[-1] = 1
    return weights

def welch_reference(x, fs):
    n = min(len(x), max(8, round(4 * fs)))
    w = hann(n)
    w2 = w @ w
    densities, powers = [], []
    for start in range(0, len(x) - n + 1, n - n // 2):
        segment = x[start:start + n]
        tapered = (segment - np.mean(segment)) * w
        densities.append(onesided(n) * np.abs(dft(tapered)) ** 2 / (fs * w2))
        powers.append((tapered @ tapered) / w2)
    return np.arange(n // 2 + 1) * fs / n, np.mean(densities, axis=0), np.mean(powers)

def area(f, y, low, high):
    """Integrate each clipped linear cell using its analytic antiderivative."""
    total = 0.0
    for a, b, u, v in zip(f[:-1], f[1:], y[:-1], y[1:]):
        left, right = max(low, a), min(high, b)
        if left < right:
            total += u * (right - left) + (v-u)/(b-a) * ((right-a)**2 - (left-a)**2)/2
    return float(total)

def tone(fs, hz, n, amplitude=1):
    return amplitude * np.cos(2 * np.pi * hz * np.arange(n) / fs)

def spectral_checks():
    for n in (100, 101):
        fs = n
        i = np.arange(n)
        x = 9 + tone(fs, 13, n, 3) + tone(fs, n // 2, n, 2) + 0.025 * i
        f, a = spectral.fft(x, fs)
        w = hann(n)
        z = (x - x.mean()) * w
        weights = onesided(n)
        record(f"FFT {n}: Hz grid", np.arange(n // 2 + 1, dtype=float), f)
        record(f"FFT {n}: all amplitudes", weights * np.abs(dft(z)) / w.sum(), a)
        record(f"FFT {n}: DC after detrend and Hann", abs(z.sum()) / w.sum(), a[0])
        record(f"FFT {n}: final-bin scaling", abs(dft(z)[-1]) * weights[-1] / w.sum(), a[-1])
        record(f"FFT {n}: Parseval windowed mean square", np.mean(z**2),
               float(np.sum((a * w.sum())**2 / weights) / n**2))

    for fs, n in ((100, 1053), (64, 101)):
        i = np.arange(n)
        x = 7 + (1 + i/n) * tone(fs, 10.37, n, 2) + 0.013 * i + (i % 2) * 0.2
        f0, p0, power = welch_reference(x, fs)
        f, p = spectral.welch(x, fs)
        record(f"Welch {fs}/{n}: Hz grid", f0, f)
        record(f"Welch {fs}/{n}: all densities", p0, p)
        record(f"Welch {fs}/{n}: Parseval vs weighted segment powers", power, p.sum() * (f[1] - f[0]))
        record(f"Welch {fs}/{n}: weighted power differs from global variance", True,
               bool(abs(power - np.var(x)) > 0.05))
        record(f"Welch {fs}/{n}: global variance", np.mean((x - np.mean(x))**2), np.var(x))
        _, matrix = spectral.welch_rows(np.stack([x, 2*x]), fs)
        record(f"Welch {fs}/{n}: batched independent channels", np.stack([p0, 4*p0]), matrix)
        record(f"Welch {fs}/{n}: trapezoid endpoint convention",
               power - (p0[0]+p0[-1]) * (f0[1]-f0[0])/2,
               spectral.band_power(f, p, f[0], f[-1]))

    x = 8 + tone(200, 3, 1600, 2) + tone(200, 10, 1600, 4)
    stats, f, p = spectral.describe(x, 200)
    f0, p0, _ = welch_reference(x, 200)
    record("centered bin tones: PSD integral equals population variance", 10.0, p.sum() * (f[1]-f[0]))
    record("centered bin tones: native variance", 10.0, stats["std"] ** 2)
    record("centered bin tones: RMS includes mean", np.sqrt(74.0), stats["rms"])
    custom_area = area(f0, p0, 2.93, 10.11)
    record("fractional frequency limits: linear interpolant area", custom_area,
           spectral.band_power(f, p, 2.93, 10.11))
    for label, (lo, hi) in spectral.DEFAULT_BANDS.items():
        expected = area(f0, p0, lo, hi)
        record(f"band {label}: absolute", expected, stats["band_power"][label])
        record(f"band {label}: relative", expected / area(f0, p0, 0.5, 45),
               stats["relative_power"][label])
    record("contiguous bands: relative shares", 1.0, sum(stats["relative_power"].values()))
    stats_v, _, p_v = spectral.describe(x / 1e6, 200)
    record("V versus µV: PSD factor 1e12", p_v * 1e12, p)
    record("V versus µV: band factor 1e12", 8.0, stats_v["band_power"]["alpha"] * 1e12)
    record("V versus µV: relative invariant", 0.8, stats_v["relative_power"]["alpha"])
    record("V versus µV: FFT factor 1e6", spectral.fft(x/1e6, 200)[1]*1e6, spectral.fft(x, 200)[1])

    for v in (0, 7):
        x = np.full(100, v)
        stats, f, p = spectral.describe(x, 100)
        record(f"constant {v}: no AC power", 0.0, float(p.max()))
        record(f"constant {v}: absolute alpha, relative alpha, peak, entropy",
               [0.0, None, None, None],
               [stats["band_power"]["alpha"], stats["relative_power"]["alpha"],
                stats["dominant_hz"], stats["spectral_entropy"]])
    for function in (spectral.fft, spectral.welch, spectral.describe):
        for size in (0, 7):
            rejection(f"{function.__name__}: {size} samples", "short_window", function, np.zeros(size), 100)
        for label, invalid in (("nan", np.nan), ("inf", np.inf)):
            rejection(f"{function.__name__}: {label}", "invalid_signal", function,
                      np.r_[np.zeros(7), invalid], 100)
        rejection(f"{function.__name__}: invalid fs", "invalid_sampling", function, np.zeros(8), np.nan)
    record("8 samples: first accepted length", 8, spectral.describe(np.arange(8), 100)[0]["samples"])
    for vals, invalid in (([], 1.0), ([0]*7, 0.0), ([np.nan, np.inf]+[0]*8, 0.2)):
        row = quality.measure_window(vals, 100, (-10, 10), 50)
        record(f"QC edge {len(vals)}: invalid fraction", invalid, row["invalid_fraction"])
        record(f"QC edge {len(vals)}: no spectral metrics", [None]*3,
               [row["relative_delta"], row["band_entropy"], row["line_fraction"]])

    x = (-1.0) ** np.arange(400)
    for label, factor in (("cos", 1), ("cos shifted π/3", .5), ("quadrature", 0)):
        f, amp = spectral.fft(factor*x, 100)
        fw, p = spectral.welch(factor*x, 100)
        record(f"50/100 {label}: Nyquist frequency", 50.0, f[-1])
        record(f"50/100 {label}: undoubled FFT amplitude", factor, amp[-1])
        record(f"50/100 {label}: discrete PSD power", factor**2, p.sum() * (fw[1]-fw[0]))
        record(f"50/100 {label}: line fraction unavailable", None,
               quality.measure_window(factor*x, 100, (-10, 10), 50)["line_fraction"])
    f, p = spectral.welch(x, 100)
    record("Nyquist Welch: trapezoid integral loses half of Nyquist bin", 2/3,
           spectral.band_power(f, p, 0, 50))
    record("band upper endpoint above Nyquist", None, spectral.band_power(f, p, 49, 50.01))
    record("odd transform: band up to theoretical Nyquist unavailable", None,
           spectral.band_power(*spectral.welch(x[:-1], 100), 49, 50))
    record("band partly above Nyquist unavailable", None,
           spectral.describe(tone(80, 10, 400), 80)[0]["band_power"]["gamma"])
    for hz in (50, 60):
        rejection(f"notch at Nyquist {hz}", "filter_nyquist", spectral.process,
                  np.arange(256), 2*hz, notch=hz)
    rejection("bandpass at Nyquist", "filter_nyquist", spectral.process,
              np.arange(256), 100, bandpass=(1, 50))
    for fs, hz in ((102, 50), (128, 50), (160, 60)):
        t = tone(fs, 10, fs*4, 3) + tone(fs, hz, fs*4, 4)
        f, p, _ = welch_reference(t, fs)
        expected = area(f, p, hz-1, hz+1) / area(f, p, .5, min(hz+5, f[-1]))
        record(f"QC {hz}/{fs}: line/total power", expected,
               quality.measure_window(t, fs, (-100, 100), hz)["line_fraction"])
    for fs, hz in ((100, 60), (120, 60), (101, 50)):
        record(f"QC {hz}/{fs}: full ±1-Hz band unavailable", None,
               quality.measure_window(tone(fs, 10, fs*4), fs, (-100, 100), hz)["line_fraction"])

def fixture(fs, hz, duration, *, unit_pair=False, nyquist=False):
    n = fs * duration
    base = tone(fs, 10, n, 10)
    line = 20 * (-1.0)**np.arange(n) if nyquist else tone(fs, hz, n, 20)
    # Identical intended integer EDF codes for the V and uV channels.
    x = np.round((base + line) * 100) / 100
    if nyquist:
        # Distinguish adjacent fractional-window boundaries in the QC/Lab comparison.
        x[1] += 0.5
        x[401] += 0.75
    signals = [edfio.EdfSignal(x, fs, label="EEG Synthetic A", physical_dimension="uV",
                               physical_range=(-300, 300), digital_range=(-30000, 30000))]
    if unit_pair:
        signals.append(edfio.EdfSignal(x / 1e6, fs, label="EEG Synthetic B", physical_dimension="V",
                                       physical_range=(-.0003, .0003), digital_range=(-30000, 30000)))
    stream = BytesIO()
    edfio.Edf(signals, starttime=datetime(2026, 12, 3, 0, 0).time()).write(stream)
    stream.seek(0)
    return stream, x

def app(reg, rec, page, *, start=0.0, span=30.0, language="en"):
    return AppTest.from_string(f"""
from pathlib import Path
import streamlit as st
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.ux.page_lab import lab_page
from hypnotrust.studio.ux.pages_analysis import quality_page
from hypnotrust.studio.ux.shell import UXContext, UXUI
from hypnotrust.studio.ux.tokens import get_tokens
reg = Registry(Path({str(reg.root)!r}))
rec = reg.recording({rec["id"]!r})
key = "lab_" + rec["id"]
st.session_state.setdefault(key + "_start", {start!r})
st.session_state.setdefault(key + "_span", {span!r})
st.session_state.setdefault(key + "_source_saved", "stages_off")
ui = UXUI(reg, {language!r}, [rec], rec)
ctx = UXContext(ui, get_tokens("light"), {page!r}, {{}}, None, False)
{{"lab": lab_page, "quality": quality_page}}[{page!r}](ctx)
""", default_timeout=40).run()

def app_ok(at):
    if at.exception:
        raise RuntimeError([exception.message for exception in at.exception])

def plot_array(field):
    if isinstance(field, dict):
        return np.frombuffer(b64decode(field["bdata"]), dtype=field["dtype"])
    return np.asarray(field)

def integration_checks():
    with TemporaryDirectory(prefix="ht-p3-aud-01-") as temp, patch.object(
        registry, "default_root", side_effect=AssertionError("default registry forbidden")
    ):
        reg = registry.Registry(Path(temp))
        participant = reg.register("AUD01SYNTH", "synthetic")
        stream, x = fixture(200, 60, 32, unit_pair=True)
        rec = reg.recording(reg.import_recording(participant, "synthetic-native.edf", stream, "synthetic"))
        source = WorkstationReview(reg, rec)
        start, end = 0.011, 25.998
        fs = 200
        times = np.arange(len(x)) / fs
        inside = (times >= start) & (times < end)
        traces = source.signals(start, end, (0, 1))
        a, b = traces[0], traces[1]
        record("Workstation native rate", 200, a.fs)
        record("Workstation fractional [start,end): sample time grid", times[inside], a.time)
        record("Workstation fractional [start,end): samples", x[inside], a.values)
        record("EDF native/display unit labels", ["uV", "V", "µV", "µV"],
               [a.native_unit, b.native_unit, a.unit, b.unit])
        record("EDF V and µV: calibrated samples", a.values, b.values)
        record("Workstation: sub-sample interval with no native samples", 0,
               len(source.signals(.011, .014, (0,))[0].values))
        edge = np.nextafter(.015, np.inf)
        record("Workstation: one ULP beyond an exact time", .02,
               source.signals(edge, .025, (0,))[0].time[0])
        metrics = measure_interval(a.time, a.values, 5, 1, fs=fs)
        record("cursor reversed: signed Δt", -4/fs, metrics["Δt (s)"])
        record("cursor reversed: signed ΔV", x[4]-x[8], metrics["ΔV"])
        record("cursor reversed: inclusive RMS", np.sqrt(np.mean(x[4:9]**2)), metrics["RMS"])
        record("equal cursors: sample RMS", abs(x[3]), measure_interval(a.time, a.values, 0, 0)["RMS"])
        rejection("cursor: nonfinite interior sample", "Missing signal samples", measure_interval,
                  [0, .005, .01], [1, np.nan, 2], 0, 2, fs=fs)
        rejection("cursor: index beyond window", "Invalid sample interval", measure_interval,
                  [0, .005], [1, 2], 0, 2, fs=fs)

        at = app(reg, rec, "lab", start=start, span=end-start)
        app_ok(at)
        key = "lab_" + rec["id"]
        c_a = at.number_input(key=f"{key}_a_0_3_5199")
        c_b = at.number_input(key=f"{key}_b_0_3_5199")
        record("Lab cursor widget: absolute sample range / step", [3, 5199, 1],
               [int(c_a.min), int(c_a.max), int(c_a.step)])
        c_a.set_value(8)
        c_b.set_value(4)
        at.button(key="ux_save_spectral").click().run()
        app_ok(at)
        cursor_rows = at.table[0].value
        measure_rows = at.table[1].value
        record("Lab displayed cursor A/B", ["A · 8", "B · 4"], cursor_rows.iloc[:, 0].tolist())
        record("Lab displayed cursor A/B times", np.array([.04, .02]), cursor_rows.iloc[:, 1].astype(float).to_numpy())
        record("Lab displayed signed Δt", -.02, float(measure_rows.iloc[0, 1]))
        record("Lab displayed inclusive RMS", np.sqrt(np.mean(x[4:9]**2)), float(measure_rows.iloc[4, 1]))
        saved = reg.latest(rec["id"])["spectral"]["result"]["channels"]
        f0, p0, _ = welch_reference(x[inside], fs)
        plots = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]
        by_unit = {plot["layout"].get("yaxis", {}).get("title", {}).get("text"): plot for plot in plots}
        for unit in ("µV² / Hz", "µV", "µV²"):
            record(f"Lab chart label {unit}", True, unit in by_unit)
        for i, trace in enumerate(by_unit["µV² / Hz"]["data"]):
            record(f"Lab PSD chart {i}: native Hz coordinates", f0, plot_array(trace["x"]))
            record(f"Lab PSD chart {i}: native density", p0, plot_array(trace["y"]))
        fft_trace = by_unit["µV"]["data"][0]
        xf = x[inside]
        fft_freq = plot_array(fft_trace["x"])
        fft_mag = plot_array(fft_trace["y"])
        record("Lab FFT chart: native frequency resolution", fs / len(xf), fft_freq[1] - fft_freq[0])
        for hz in (10, 60):
            k = int(round(hz*len(xf)/fs))
            w = hann(len(xf))
            coefficient = np.exp(-2j*np.pi*k*np.arange(len(xf))/len(xf)) @ ((xf-xf.mean())*w)
            record(f"Lab FFT chart: native {hz}-Hz amplitude", 2*abs(coefficient)/w.sum(), fft_mag[k])
        expected_alpha = area(f0, p0, 8, 13)
        for i, channel in enumerate(saved):
            record(f"Lab save {i}: native vs plot-thinned sample count", int(inside.sum()), channel["measurements"]["samples"])
            record(f"Lab save {i}: calibrated alpha power", expected_alpha, channel["measurements"]["band_power"]["alpha"])
            record(f"Lab save {i}: calibrated alpha relative", expected_alpha / area(f0, p0, .5, 45),
                   channel["measurements"]["relative_power"]["alpha"])
            record(f"Lab save {i}: native fs and unit", [200, "µV"], [channel["fs"], channel["unit"]])
            record(f"Lab save {i}: effective bounds", np.array([.015, 26.0]),
                   np.array([channel["start"], channel["end"]]))

        for rate, hz in ((128, 50), (160, 60), (100, 50)):
            stream, signal = fixture(rate, hz, 8, nyquist=(rate == 100))
            row = reg.recording(reg.import_recording(participant, f"synthetic-{rate}.edf", stream, "synthetic"))
            edf = signal_io.open_edf(reg.raw_path(row["id"]))
            config = quality.DEFAULT_QUALITY | {"line_hz": hz, "window": 4.0}
            data, flags = quality.scan(edf, row["channels"], 0, 8, config)
            features = data["features"]
            if rate == 100:
                record("QC 50/100: no mains flags, by design", [], [e["method"] for e in flags])
                record("QC 50/100: both line fractions absent", [None, None],
                       [r["line_fraction"] for r in features])
                # Round-to-nearest QC versus the Lab half-open convention.
                data2, _ = quality.scan(edf, row["channels"], .011, 4.011, config)
                actual_rms = data2["features"][0]["rms"]
                record("QC fractional request: rounded sample selection RMS",
                       np.sqrt(np.mean(signal[1:401]**2)), actual_rms)
                record("QC fractional request: RMS differs from Lab sample selection", True,
                       bool(abs(actual_rms-np.sqrt(np.mean(signal[2:402]**2))) > 1e-5))
                record("QC fractional request: reported start/end versus rounded support",
                       [.01, 4.01], [data2["features"][0]["start"], data2["features"][0]["end"]],
                       defect="F02")
                record("Lab versus QC: fractional selection uses different native indices",
                       2, int(round(100*WorkstationReview(reg, row).signals(.011, 4.011, (0,))[0].time[0])))
                del edf
                for language in ("bg", "en"):
                    at = app(reg, row, "quality", language=language)
                    app_ok(at)
                    qkey = "ux_qc_" + row["id"]
                    at.number_input(key=qkey + "window").set_value(4.0)
                    at.button(key=qkey + "_run").click().run()
                    app_ok(at)
                    recent = reg.latest(row["id"])["quality"]
                    record(f"QC page {language}: persisted feature/flag counts", [2, 0],
                           [recent["result"]["window_count"], recent["result"]["flag_count"]])
                    visible = [e.value for kind in ("caption", "info", "warning", "error") for e in getattr(at, kind)]
                    record(f"QC page {language}: explicit 50-Hz coverage status", True,
                           any(("50" in v and ("недостъп" in v.lower() or "nyquist" in v.lower()
                                                or "найкуист" in v.lower() or "unavailable" in v.lower()))
                               for v in visible), defect="F01")
                    record(f"QC page {language}: empty-events message visible", True,
                           bool(at.info))
                    RESULTS[-1]["visible"] = visible
            else:
                f0, p0, _ = welch_reference(signal[:rate*4], rate)
                expected = area(f0, p0, hz-1, hz+1) / area(f0, p0, .5, hz+5)
                for i, feature in enumerate(features):
                    record(f"QC scan {hz}/{rate} window {i}: native line fraction", expected,
                           feature["line_fraction"])
                record(f"QC scan {hz}/{rate}: flags", ["mains","mains"], [e["method"] for e in flags])
                del edf

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("spectral", "integration", "all"), default="all")
    args = parser.parse_args()
    for name, run in (("spectral", spectral_checks), ("integration", integration_checks)):
        if args.stage in (name, "all"):
            try:
                run()
            except Exception:
                import traceback
                RESULTS.append({"check": name, "status": "UNEXPECTED", "error": traceback.format_exc()})
    counts = {s: sum(r["status"] == s for r in RESULTS) for s in ("PASS", "DEFECT", "UNEXPECTED")}
    print(json.dumps({"base": "7c7bfbb7a8b8a276c70e724e31e5191cc0596af4", "stage": args.stage,
                      "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                      "scipy": scipy.__version__, "streamlit": streamlit.__version__,
                                      "edfio": edfio.__version__},
                      "count": counts, "checks": RESULTS}, ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if counts["UNEXPECTED"] else int(counts["DEFECT"] > 0)

if __name__ == "__main__":
    raise SystemExit(main())
