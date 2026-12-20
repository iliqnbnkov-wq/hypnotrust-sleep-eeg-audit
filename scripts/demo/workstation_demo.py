"""Scripted Workstation demo: load -> automatic analysis -> visualisation -> expert review -> report.

Runs headless through the same backend calls the Workstation pages use, on
  * the seeded synthetic EDF (always available), and
  * one permitted Sleep-EDF development night (SC4001, ~22 h), if its PSG and
    hypnogram are found in --sleep-edf-dir with the SHA-256 the Studio manifest pins.

Every step is timed. The run fails (exit code 1) if any step raises.
Research tool only: nothing here is a clinical result. The saved staging is the frozen
Temporal V2; the frozen Temporal V3 research model (hgb+hmm) is also timed on the
synthetic record.

Usage:
  python -P -E scripts/demo/workstation_demo.py --out <dir> [--sleep-edf-dir <dir>] [--root <registry dir>]
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from hypnotrust.studio.full_night import NightJobs  # noqa: E402
from hypnotrust.studio.quality import DEFAULT_QUALITY, scan  # noqa: E402
from hypnotrust.studio.registry import Registry  # noqa: E402
from hypnotrust.studio.review_backend import ReviewBackend  # noqa: E402
from hypnotrust.studio.signal_io import open_edf, synthetic_edf  # noqa: E402
from hypnotrust.studio.sleep import stage_record, uncertainty_events  # noqa: E402
from hypnotrust.studio.sleep_edf import COHORT, DEVELOPMENT_NIGHTS  # noqa: E402

DEMO_LABEL = "Research tool. Not clinically validated. Not for diagnosis."


class Timer:
    def __init__(self):
        self.steps: list[dict] = []

    def run(self, record: str, name: str, fn, *args, **kwargs):
        tick = time.perf_counter()
        try:
            value = fn(*args, **kwargs)
            self.steps.append({"record": record, "step": name, "seconds": round(time.perf_counter() - tick, 3), "ok": True})
            print(f"[{record}] {name}: {self.steps[-1]['seconds']:.2f} s", flush=True)
            return value
        except Exception as error:  # noqa: BLE001 - the demo reports every failure and exits non-zero
            self.steps.append({"record": record, "step": name, "seconds": round(time.perf_counter() - tick, 3), "ok": False,
                               "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=4)})
            print(f"[{record}] {name}: FAILED {type(error).__name__}: {error}", flush=True)
            raise


def review_and_report(timer: Timer, registry: Registry, rid: str, tag: str, out: Path, duration: float) -> dict:
    backend = ReviewBackend(registry)
    context = timer.run(tag, "review_context", backend.context, rid)
    sha = context["recording_sha256"]
    record = registry.recording(rid)
    eeg = tuple(ch["index"] for ch in record["channels"] if ch["kind"] in ("EEG", "EOG"))[:3]

    def window(start, end, sampling):
        return backend.signal({"recording": rid, "recording_sha256": sha, "start": start, "end": end,
                               "channel_indices": eeg, "sampling": sampling, "max_points": 1200})

    middle = max(0.0, min(duration / 2, duration - 300))
    timer.run(tag, "view_30s_native", window, middle, middle + 30, "native")
    timer.run(tag, "view_5min_display", window, middle, min(duration, middle + 300), "display")
    hyp = timer.run(tag, "view_hypnograms", backend.hypnograms, context)
    queue = timer.run(tag, "review_queue", backend.queue, context)
    decided = None
    if queue["groups"]:
        group = queue["groups"][0]
        detail = timer.run(tag, "review_open_group", backend.group, context, group["id"])
        revision = detail["history"][0]["id"] if detail["history"] else None
        timer.run(tag, "review_decide", backend.decide, context, group["id"], "expected_variation",
                  expected_revision=revision, notes="Demo decision (scripted).")
        decided = group["id"]
    context = backend.context(rid)
    html = timer.run(tag, "report_html_bg", backend.report, context, "html", "bg")
    data = timer.run(tag, "report_json_en", backend.report, context, "json", "en")
    (out / f"report_{tag}.html").write_bytes(html)
    (out / f"report_{tag}.json").write_bytes(data)
    return {"queue_groups": len(queue["groups"]), "decided_group": decided,
            "reference_epochs": len((hyp["reference"] or {}).get("epochs", [])),
            "predicted_epochs": len((hyp["prediction"] or {}).get("epochs", []))}


def synthetic_path(timer: Timer, registry: Registry, out: Path) -> dict:
    participant = registry.register("SIM-DEMO", "Synthetic")
    rid = timer.run("synthetic", "load_edf", registry.import_recording, participant, "synthetic_demo.edf",
                    synthetic_edf(), "synthetic")
    record = registry.recording(rid)
    path = registry.raw_path(rid)
    eeg = [ch for ch in record["channels"] if ch["kind"] == "EEG"]

    def quality():
        result, flags = scan(open_edf(path), eeg, 0.0, record["duration"], DEFAULT_QUALITY)
        registry.save_analysis(rid, "quality", DEFAULT_QUALITY | {"channel_ids": [c["index"] for c in eeg],
                               "recording_sha256": record["digest"], "start": 0.0, "end": record["duration"]}, result, flags)
        return len(flags)

    def staging():
        result = stage_record(path, record["channels"], 0.2, keep_probabilities=True)
        registry.save_analysis(rid, "staging", {"calibration": False, "review_fraction": 0.2,
                               "recording_sha256": record["digest"], "start": 0.0, "end": record["duration"],
                               "epoch_length_s": 30}, result, uncertainty_events(result))
        return len(result["epochs"])

    def staging_v3():  # frozen Temporal V3 research model; timed only, the saved staging stays V2
        return len(stage_record(path, record["channels"], 0.2, model="t3")["epochs"])

    def night_overview():  # Night at a glance: spectrogram + metrics from the saved V2 probabilities
        from hypnotrust.studio.night_overview import night_report, night_spectrogram, whole_channel

        values, fs, _ = whole_channel(path, eeg[0])
        night_spectrogram(values, fs)
        annotated = registry.latest_annotations(rid)
        night = night_report(registry.history(rid, 50), annotated["epochs"] if annotated else None)
        return sorted(night["metrics"]) if night else []

    flags = timer.run("synthetic", "analysis_quality", quality)
    timer.run("synthetic", "analysis_staging_v3_research", staging_v3)
    epochs = timer.run("synthetic", "analysis_staging_v2", staging)
    timer.run("synthetic", "analysis_night_overview", night_overview)
    summary = review_and_report(timer, registry, rid, "synthetic", out, record["duration"])
    return {"duration_s": record["duration"], "quality_flags": flags, "staged_epochs": epochs} | summary


def sleep_edf_path(timer: Timer, registry: Registry, out: Path, source: Path) -> dict:
    night = DEVELOPMENT_NIGHTS[0]  # SC4001, a permitted development night
    psg, hyp = source / night.psg.name, source / night.hypnogram.name
    if not (psg.is_file() and hyp.is_file()):
        return {"skipped": f"{night.psg.name} not found in {source}"}

    def load():
        with psg.open("rb") as stream:
            rid = registry.import_recording(night.participant, night.psg.name, stream, "sleep_edf", night=night)
        with hyp.open("rb") as stream:
            registry.attach_annotations(rid, night.hypnogram.name, stream, confirmed=True)
        return rid

    rid = timer.run("sleep_edf", "load_edf_and_hypnogram", load)
    record = registry.recording(rid)
    jobs = NightJobs(registry)
    job = timer.run("sleep_edf", "analysis_enqueue", jobs.enqueue, record)
    timer.run("sleep_edf", "analysis_full_night", jobs.work)
    status = jobs.status(job)[0]
    if status["state"] not in ("complete", "partial"):
        raise RuntimeError(f"full-night job ended as {status['state']}: {status['error']}")
    summary = review_and_report(timer, registry, rid, "sleep_edf", out, record["duration"])
    return {"participant": night.participant, "night": night.night, "duration_s": record["duration"],
            "caveat": "SC400 was a Temporal V2 training participant: staging agreement on this night is in-sample "
                      "and must not be presented as model performance.",
            "job_state": status["state"], "job_problems": status["summary"].get("problems")} | summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sleep-edf-dir", type=Path)
    ap.add_argument("--root", type=Path, help="registry directory (default: a fresh temporary one)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    result = {"label": DEMO_LABEL, "git_commit": commit, "python": platform.python_version(),
              "machine": platform.processor(), "records": {}}
    ok = True
    with tempfile.TemporaryDirectory(prefix="ht-demo-") as temp:
        registry = Registry(args.root or Path(temp) / "studio")
        try:
            result["records"]["synthetic"] = synthetic_path(timer, registry, args.out)
            if args.sleep_edf_dir:
                result["records"]["sleep_edf"] = sleep_edf_path(timer, registry, args.out, args.sleep_edf_dir)
        except Exception:  # noqa: BLE001
            ok = False
    result["steps"] = timer.steps
    result["ok"] = ok and all(step["ok"] for step in timer.steps)
    for tag in {s["record"] for s in timer.steps}:
        result[f"total_seconds_{tag}"] = round(sum(s["seconds"] for s in timer.steps if s["record"] == tag), 3)
    (args.out / "demo_timings.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(DEMO_LABEL)
    print("DEMO OK" if result["ok"] else "DEMO FAILED")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
