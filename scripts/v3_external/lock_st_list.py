"""Lock the Sleep-EDF Sleep Telemetry (ST) recording list before any PSG or hypnogram is downloaded.

Inputs are the two public metadata files of sleep-edfx 1.0.0 (PhysioNet):
  SHA256SUMS.txt   - the official checksum list (gives the ST file names and their SHA-256)
  ST-subjects.csv  - ST-subjects.xls saved as CSV (only subject, placebo night, temazepam night and
                     their lights-off clock times are read; age and sex are not read or stored)
Output: ST_LOCKED_LIST.json, committed with protocol amendment 3 before the data download.

Usage: python -P -E lock_st_list.py <SHA256SUMS.txt> <ST-subjects.xls> <ST-subjects.csv> <out.json>
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

XLS_SHA256 = "b377133e03897559e3e9fa8ef468f4505becaecebe1bc0c988d39a9158267758"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(sums_path: Path, xls_path: Path, csv_path: Path, out: Path) -> int:
    sums = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        sums[name.strip()] = digest
    if sums.get("ST-subjects.xls") != XLS_SHA256 or sha256(xls_path) != XLS_SHA256:
        raise SystemExit("ST-subjects.xls does not match the official SHA256SUMS.txt")
    files = {name.split("/", 1)[1]: digest for name, digest in sums.items() if name.startswith("sleep-telemetry/")}
    psg = {(int(m[1]), int(m[2])): n for n in files if (m := re.fullmatch(r"ST7(\d\d)(\d)J0-PSG\.edf", n))}
    hyp = {(int(m[1]), int(m[2])): n for n in files if (m := re.fullmatch(r"ST7(\d\d)(\d)J.-Hypnogram\.edf", n))}
    if len(psg) != 44 or set(psg) != set(hyp) or len(files) != 88:
        raise SystemExit(f"unexpected ST file set: {len(psg)} PSG, {len(hyp)} hypnograms, {len(files)} files")
    rows = list(csv.reader(csv_path.read_text(encoding="utf-8").splitlines()))[2:]
    recordings = []
    for row in rows:
        if not row or not row[0].strip():
            continue
        subject, placebo_night, placebo_off, drug_night, drug_off = int(row[0]), int(row[3]), row[4], int(row[5]), row[6]
        if {placebo_night, drug_night} != {1, 2}:
            raise SystemExit(f"subject {subject}: nights {placebo_night}/{drug_night}")
        for condition, night, lights_off in (("placebo", placebo_night, placebo_off), ("temazepam", drug_night, drug_off)):
            key = (subject, night)
            recordings.append({"participant": f"ST7{subject:02d}", "night": night, "condition": condition,
                               "lights_off_clock": lights_off.strip(),
                               "psg": psg[key], "psg_sha256": files[psg[key]],
                               "hypnogram": hyp[key], "hypnogram_sha256": files[hyp[key]]})
    if len(recordings) != 44 or {(r["participant"], r["night"]) for r in recordings} != \
            {(f"ST7{s:02d}", n) for s, n in psg}:
        raise SystemExit("subject sheet and file list disagree")
    recordings.sort(key=lambda r: (r["participant"], r["night"]))
    locked = {
        "dataset": "Sleep-EDF Expanded 1.0.0, sleep-telemetry (PhysioNet, ODC-BY 1.0)",
        "base_url": "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/sleep-telemetry/",
        "sha256sums_txt_sha256": sha256(sums_path), "st_subjects_xls_sha256": XLS_SHA256,
        "fields_read_from_subject_sheet": ["subject", "placebo night", "temazepam night", "lights off (both nights)"],
        "participants": sorted({r["participant"] for r in recordings}),
        "primary_set": "placebo", "secondary_set": "temazepam",
        "recordings": recordings,
    }
    out.write_text(json.dumps(locked, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(locked['participants'])} participants, {len(recordings)} recordings -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*(Path(a) for a in sys.argv[1:5])))
