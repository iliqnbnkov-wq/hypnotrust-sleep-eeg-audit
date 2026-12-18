"""The scripted Workstation demo runs end to end on the synthetic EDF without errors."""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_demo_script_runs_on_synthetic(tmp_path):
    result = subprocess.run(
        [sys.executable, "-P", "-E", str(REPO / "scripts" / "demo" / "workstation_demo.py"), "--out", str(tmp_path)],
        capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    timings = json.loads((tmp_path / "demo_timings.json").read_text(encoding="utf-8"))
    assert timings["ok"] and "Not clinically validated" in timings["label"]
    steps = {s["step"] for s in timings["steps"] if s["record"] == "synthetic"}
    assert {"load_edf", "analysis_staging_v2", "view_hypnograms", "review_decide", "report_html_bg"} <= steps
    assert (tmp_path / "report_synthetic.html").stat().st_size > 0
