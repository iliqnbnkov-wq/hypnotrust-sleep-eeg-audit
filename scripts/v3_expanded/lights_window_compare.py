"""Compare the experiment's hypnogram-based night window with the lights-off time from SC-subjects.xls.

Development participants only (descriptive; no model is run). Sleep-EDF cassette publishes lights-off but
no lights-on time, so only the start of the window can be taken from the laboratory log.

usage: python scripts/v3_expanded/lights_window_compare.py <cassette dir> <SC_LIGHTS_OFF.csv> <manifest_development.json> <out.json>
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

EPOCH_S = 30
SC_SUBJECTS_SHA256 = "93d65494096d375ee302f1ce3a0506575b17a918b93d7cdaa5a2b32727366080"  # SHA256SUMS.txt, sleep-edfx 1.0.0


def edf_start(path: Path) -> datetime:
    header = path.read_bytes()[:256].decode("ascii")
    day, month, year = (int(x) for x in header[168:176].split("."))
    hour, minute, second = (int(x) for x in header[176:184].split("."))
    return datetime(1900 + year if year >= 85 else 2000 + year, month, day, hour, minute, second)


def lights_off_seconds(start: datetime, clock) -> float:
    """Seconds from recording start to the first lights-off clock time at or after the start."""
    moment = datetime.combine(start.date(), clock)
    if moment < start:
        moment += timedelta(days=1)
    return (moment - start).total_seconds()


def load_subjects(path: Path) -> dict[tuple[str, int], time]:
    """SC_LIGHTS_OFF.csv: subject, night and LightsOff columns copied from SC-subjects.xls (sha256 below)."""
    table = pd.read_csv(path, dtype=str)
    return {(f"SC4{int(r.subject):02d}", int(r.night)): time.fromisoformat(r.LightsOff) for r in table.itertuples()}


def main() -> int:
    data_dir, subjects_xls, manifest_path, out = (Path(a) for a in sys.argv[1:5])
    lights = load_subjects(subjects_xls)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["recordings"] if "recordings" in manifest else manifest["records"]
    rows = []
    for rec in records:
        start = edf_start(data_dir / rec["psg"])
        off_epoch = lights_off_seconds(start, lights[(rec["participant"], rec["night"])]) / EPOCH_S
        crop_start, crop_stop = rec["window"]
        first_sleep = crop_start + 60 if crop_start > 0 else None
        rows.append({
            "participant": rec["participant"], "night": rec["night"],
            "lights_off_epoch": round(off_epoch, 2), "crop_start": crop_start, "crop_stop": crop_stop,
            "first_sleep_epoch": first_sleep, "epochs_total": rec["epochs_total"],
            "start_diff_min": round((off_epoch - crop_start) * EPOCH_S / 60, 1),
        })
    diffs = np.array([r["start_diff_min"] for r in rows])
    latency = np.array([(r["first_sleep_epoch"] - r["lights_off_epoch"]) * EPOCH_S / 60
                        for r in rows if r["first_sleep_epoch"] is not None])
    summary = {
        "nights": len(rows), "participants": len({r["participant"] for r in rows}),
        "lights_off_minus_crop_start_min": {"median": float(np.median(diffs)), "p05": float(np.percentile(diffs, 5)),
                                            "p95": float(np.percentile(diffs, 95)), "min": float(diffs.min()), "max": float(diffs.max())},
        "sleep_latency_from_lights_off_min": {"median": float(np.median(latency)), "min": float(latency.min()),
                                              "max": float(latency.max()), "nights_scored_sleep_before_lights_off": int((latency < 0).sum()),
                                              "nights_scored_sleep_over_60_min_before_lights_off": int((latency < -60).sum())},
        "lights_on_available": False,
        "nights_lights_off_before_crop_start": int((diffs < 0).sum()),
    }
    out.write_text(json.dumps({"summary": summary, "nights": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
