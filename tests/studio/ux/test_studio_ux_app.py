"""End-to-end Streamlit AppTest verification for app/studio_ux.py."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from hypnotrust.studio.registry import Registry

APP_UX = Path(__file__).resolve().parents[3] / "app" / "studio_ux.py"


def test_studio_ux_empty_and_full_navigation(tmp_path, monkeypatch):
    data = tmp_path / "studio_ux"
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(data))
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))

    app = AppTest.from_file(APP_UX, default_timeout=90).run()

    def clean():
        assert not app.exception, f"Exception: {app.exception}"
        assert not app.error, f"Error: {[error.value for error in app.error]}"

    def go(page: str):
        app.sidebar.button(key=f"nav_{page}").click().run()
        clean()

    def plot(key):
        chart = next(c for c in app.get("plotly_chart") if c.proto.id.endswith(f"-{key}"))
        return json.loads(chart.proto.spec)

    clean()
    # Empty registry state renders cleanly and offers synthetic demo CTA
    assert app.session_state["studio_page"] == "overview"
    go("participants")
    assert any("No entries" in i.value for i in app.info)
    go("findings")
    assert any("Import recordings" in i.value for i in app.info)

    # Load synthetic demo data from Recording Library
    go("registry")
    next(b for b in app.button if b.key == "ux_load_demo_btn").click().run()
    clean()
    records = Registry(data).recordings()
    assert len(records) == 2
    active = app.sidebar.selectbox(key="active_recording").value
    assert active in {r["id"] for r in records}

    # EEG Laboratory: waveform + navigator + window presets + trace modes + spectral tabs
    go("lab")
    charts = [json.loads(c.proto.spec) for c in app.get("plotly_chart")]
    assert len(charts) >= 6  # navigator + waveform + psd + fft + spectrogram + bands
    app.segmented_control(key=f"lab_{active}_span_preset").set_value(10.0).run()
    clean()
    assert app.session_state[f"lab_{active}_span"] == 10.0
    app.button(key=f"lab_{active}_nav_next_epoch").click().run()
    clean()
    assert app.session_state[f"lab_{active}_start"] == 30.0

    scope = f"lab_{active}"
    signal = plot("ux_lab_waveform")
    assert signal["layout"]["xaxis"]["range"] == [30, 40]
    assert signal["layout"]["xaxis"]["fixedrange"]
    original_cursor = next(w for w in app.number_input if w.key.startswith(scope + "_b_"))
    original_cursor.set_value(original_cursor.value - 1).run()
    clean()
    signal = plot("ux_lab_waveform")
    cursor_b = next(s for s in signal["layout"]["shapes"] if s["type"] == "line" and s["line"]["dash"] == "dash")
    assert 30 < cursor_b["x0"] < 40
    table = app.table[-1].value
    assert {"RMS (µV)", "Peak-to-peak (µV)"} <= set(table["Measurement"])
    app.segmented_control(key=scope + "_trace_mode").set_value("overlay").run()
    clean()
    assert app.table[-1].value.equals(table)

    # Two distinct physical limits follow their channels across reruns and modes.
    first, second = app.multiselect(key=scope + "_channels").value[:2]
    app.number_input(key=f"_{scope}_scale_{first}").set_value(20.0).run()
    clean()
    app.number_input(key=f"_{scope}_scale_{second}").set_value(50.0).run()
    clean()
    assert [
        axis["range"] for axis in plot("ux_lab_waveform")["layout"].values()
        if isinstance(axis, dict) and axis.get("range") in ([-20, 20], [-50, 50])
    ] == [[-20, 20], [-50, 50]]

    app.segmented_control(key="ux_mode_control").set_value("report").run()
    clean()
    assert app.session_state["studio_page"] == "report"
    app.segmented_control(key="ux_mode_control").set_value("signal").run()
    clean()
    assert app.session_state["studio_page"] == "lab"
    assert app.number_input(key=f"_{scope}_scale_{first}").value == 20.0
    app.button(key="ux_focus_toggle").click().run()
    clean()
    assert app.session_state["ux_focus"]
    app.button(key="ux_focus_toggle").click().run()
    clean()
    assert not app.session_state["ux_focus"]

    rec = next(rec for rec in records if rec["id"] == active)
    app.number_input(key=scope + "_jump_ts").set_value(rec["duration"]).run()
    clean()
    app.button(key=scope + "_jump_btn").click().run()
    clean()
    assert app.button(key=scope + "_nav_next_window").disabled
    assert plot("ux_lab_waveform")["layout"]["xaxis"]["range"] == [rec["duration"] - 10, rec["duration"]]
    app.number_input(key=scope + "_jump_ts").set_value(30).run()
    app.button(key=scope + "_jump_btn").click().run()
    clean()

    # Signal Quality scan -> event selection -> jump to EEG Lab
    go("quality")
    app.button(key=f"ux_qc_{active}_run").click().run()
    clean()
    analyses = Registry(data).latest(active)
    assert analyses["quality"]["result"]["flag_count"] > 0
    assert app.session_state["ux_selected_evidence"] is not None

    go("lab")
    review_events = Registry(data).events(analyses["quality"]["id"])
    assert review_events
    app.selectbox(key=scope + "_event").set_value(review_events[0]["id"]).run()
    clean()
    app.button(key=scope + "_find_go").click().run()
    clean()
    assert app.session_state["ux_selected_evidence"]["id"] == review_events[0]["id"]
    event_start = review_events[0]["start"]
    assert app.session_state[scope + "_start"] <= event_start
    assert event_start <= sum(app.session_state[scope + "_" + key] for key in ("start", "span"))

    # Sleep Architecture -> annotated & dual compare -> jump epoch
    go("sleep")
    clean()
    expected = [app.session_state[scope + "_start"], app.session_state[scope + "_start"] + app.session_state[scope + "_span"]]
    assert any([shape["x0"], shape["x1"]] == expected for shape in plot("ux_hypnogram")["layout"]["shapes"])
    app.button(key="ux_sleep_open_lab").click().run()
    clean()
    assert app.session_state["studio_page"] == "lab"

    # Findings workspace -> live + synthetic fixture + budget + prev/next
    go("findings")
    clean()
    app.segmented_control(key="ux_findings_source_mode").set_value("synthetic_fixture").run()
    clean()
    assert app.session_state["ux_findings_source_mode"] == "synthetic_fixture"
    app.button(key="ux_find_next_btn").click().run()
    clean()

    # Deviations, Reliability, Analytics, Transitions
    go("deviations")
    app.button(key="ux_dev_run").click().run()
    clean()
    go("reliability")
    go("analytics")
    app.button(key="ux_analytics_compare").click().run()
    clean()
    go("transitions")
    app.button(key="ux_trans_run").click().run()
    clean()

    # Respiratory Research: live (missing Abdominal) & synthetic fixture
    go("breathing")
    start = app.session_state[scope + "_start"]
    span = app.session_state[scope + "_span"]
    assert plot("ux_resp_live_wave")["layout"]["xaxis"]["range"] == [start, start + span]
    app.button(key="ux_resp_open_signal").click().run()
    clean()
    assert plot("ux_lab_waveform")["layout"]["xaxis"]["range"] == [start, start + span]
    go("breathing")
    app.segmented_control(key="ux_resp_mode_sel").set_value("synthetic_fixture").run()
    clean()

    # EEG Biomarkers, Reports, Datasets, Settings, Docs
    go("biomarkers")
    go("report")
    assert len(app.get("download_button")) == 4
    go("datasets")
    go("settings")
    go("docs")

    # Theme switching (Dark -> Light) & Language switching (EN -> BG)
    app.segmented_control(key="ux_top_theme").set_value("dark").run()
    clean()
    assert app.session_state["ux_theme_mode"] == "dark"
    app.segmented_control(key="ux_top_language").set_value("bg").run()
    clean()
    assert Registry(data).setting("language") == "bg"
    go("overview")
    assert "Общ преглед" in app.markdown[1].value or any("Общ преглед" in m.value for m in app.markdown)
