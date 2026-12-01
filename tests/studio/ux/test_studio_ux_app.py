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
        assert not app.error, f"Error: {app.error}"

    def go(page: str):
        app.sidebar.button(key=f"nav_{page}").click().run()
        clean()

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

    # Signal Quality scan -> event selection -> jump to EEG Lab
    go("quality")
    app.button(key=f"ux_qc_{active}_run").click().run()
    clean()
    analyses = Registry(data).latest(active)
    assert analyses["quality"]["result"]["flag_count"] > 0
    assert app.session_state["ux_selected_evidence"] is not None

    # Sleep Architecture -> annotated & dual compare -> jump epoch
    go("sleep")
    clean()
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
