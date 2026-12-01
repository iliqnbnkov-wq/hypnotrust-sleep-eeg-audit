import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from hypnotrust.studio.registry import Registry
from hypnotrust.studio.report import build_report
from hypnotrust.studio.signal_io import synthetic_edf

APP = Path(__file__).resolve().parents[2] / "app" / "studio.py"


def test_research_studio_end_to_end_and_locale(tmp_path, monkeypatch):
    data = tmp_path / "studio"
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(data))
    monkeypatch.setenv("_MNE_FAKE_HOME_DIR", str(tmp_path))
    app = AppTest.from_file(APP, default_timeout=75).run()

    def clean():
        assert not app.exception
        assert not app.error

    def go(page):
        app.sidebar.button(key="nav_" + page).click().run()
        clean()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        clean()

    def charts(at_least):
        rendered = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        assert len(rendered) >= at_least
        assert all(any(trace.get("x") is not None or trace.get("z") is not None
                       for trace in spec["data"]) for spec in rendered)

    clean()
    assert app.metric[0].value == "0"
    go("registry")
    click("Load two synthetic participants")
    records = Registry(data).recordings()
    assert len(records) == 2 and all(r["dataset"] == "synthetic" for r in records)
    active = app.sidebar.selectbox(key="active_recording").value

    go("lab")
    charts(5)
    waveform = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert waveform["data"][0]["name"] == "Hypnogram"
    assert waveform["layout"]["xaxis"]["matches"] == "x3"
    click("Save measurements to recording")
    go("sleep")
    charts(2)
    stage_button = next(b for b in app.button if b.label == "Run automatic staging")
    if not stage_button.disabled:
        click("Run automatic staging")
        charts(3)

    go("quality")
    click("Scan selected channels")
    charts(1)
    registry = Registry(data)
    analyses = registry.latest(active)
    assert analyses["quality"]["result"]["flag_count"] > 0
    flags = registry.events(analyses["quality"]["id"])
    found = next(row for row in flags if row["method"] == "flatline" and row["channel"] == 0)
    key = "timeline_" + analyses["quality"]["id"] + "_selected"
    app.selectbox(key=key).set_value(found["id"]).run()
    clean()
    next(s for s in app.selectbox if s.label == "Review status").set_value("artifact")
    click("Save review")
    assert registry.review_history(found["id"])[0]["status"] == "artifact"
    click("Open interval in EEG Laboratory")
    assert app.session_state["studio_page"] == "lab"
    assert app.number_input(key=f"lab_{active}_start").value == found["start"]
    assert app.multiselect(key=f"lab_{active}_channels").value == [0]
    focused = json.loads(app.get("plotly_chart")[0].proto.spec)["layout"]
    assert any(marker["x0"] == found["start"] and marker["x1"] == found["end"] for marker in focused["shapes"])
    click("Next epoch")
    assert app.number_input(key=f"lab_{active}_start").value == found["start"] + 30

    go("deviations")
    click("Detect statistical deviations")
    latest = registry.latest(active)
    assert "deviations" in latest
    charts(2 if "staging" in latest else 1)
    if "staging" in latest:
        staged = latest["staging"]["id"]
        event = registry.events(staged)[0]
        predicted = app.tabs[2]
        next(s for s in predicted.selectbox if s.key == f"review_state_{event['id']}").set_value("expert")
        next(b for b in predicted.button if b.label == "Save review").click().run()
        clean()
        assert registry.review_history(event["id"])[0]["status"] == "expert"
        report = build_report(registry, next(r for r in records if r["id"] == active))
        finding = next(row for row in report["findings"] if row.get("id") == event["id"])
        assert finding["review_status"] == "expert" and "EEG Fpz-Cz" in finding["channel"]
    go("analytics")
    click("Compare recordings")
    click("Calculate delta trajectories")
    charts(3)
    go("report")
    assert len(app.get("download_button")) == 4
    go("findings")
    click("Extract reference and respiratory observations")
    charts(1)
    click("Open interval in EEG Laboratory")
    assert app.session_state["studio_page"] == "lab"
    go("reliability")
    assert any("development cohort" in caption.value for caption in app.caption)
    go("breathing")
    charts(2)
    go("biomarkers")
    app.selectbox(key="cognitive_second").set_value(1).run()
    clean()
    charts(1)
    go("settings")
    go("docs")
    assert any("Using HypnoTrust Research Studio" in row.value for row in app.markdown)
    go("participants")
    app.text_input(key="people_search").set_value("demo-a").run()
    assert len(app.dataframe[0].value) == 1
    go("datasets")
    assert app.metric[3].value == "0"
    go("overview")
    assert app.metric[0].value == "2"
    assert app.metric[1].value == "2"
    app.sidebar.selectbox(key="studio_language").set_value("bg").run()
    clean()
    assert app.title[0].value == "Общ преглед"
    assert registry.setting("language") == "bg"
    go("findings")
    assert app.title[0].value == "Находки"
    charts(1)


def test_overview_counts_union_of_saved_intervals(tmp_path, monkeypatch):
    root = tmp_path / "studio"
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(root))
    registry = Registry(root)
    person = registry.register("R1")
    rec = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    for start, end in [(0, 100), (50, 150), (200, 300)]:
        registry.save_analysis(rec, "spectral", {"start": start, "end": end}, {})
    registry.save_analysis(rec, "spectral", {"start": 300, "end": 360}, {}, status="failed")
    app = AppTest.from_file(APP).run()
    assert not app.exception
    assert app.metric[2].value == "0.07"  # 250 seconds / 3600, without double counting


def test_upload_forms_can_submit_without_waiting_for_a_rerun(tmp_path, monkeypatch):
    root = tmp_path / "studio"
    monkeypatch.setenv("HYPNOTRUST_STUDIO_DATA", str(root))
    registry = Registry(root)
    person = registry.register("R1")
    rec = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    app = AppTest.from_file(APP).run()
    app.sidebar.button(key="nav_registry").click().run()
    assert app.sidebar.selectbox(key="active_recording").value == rec
    for label, message in [
        ("Import recording", "Choose an EDF recording to import."),
        ("Attach EDF+ hypnogram", "Choose an EDF+ hypnogram to attach."),
    ]:
        button = next(b for b in app.button if b.label == label)
        assert not button.disabled
        button.click().run()
        assert any(info.value == message for info in app.info)
        assert not app.exception
