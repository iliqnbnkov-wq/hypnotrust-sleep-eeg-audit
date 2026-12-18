"""Whole-record Baseline v1 features for development nights (no crop), for label-free window analyses.

Development participants only (LOCKED_SPLIT role "development"); locked-test and secondary files are never read.
Same feature code as extract_features.py; the temporal context is built later, inside whichever window is analysed.

usage: python scripts/v3_expanded/extract_full_baseline.py <cassette dir> <out dir>
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2]), str(HERE.parents[2] / "src")]
from extract_features import CHANNELS, load_split, recordings_for, sha256  # noqa: E402
from core.feature_extraction import extract_baseline_features_from_raw  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402


def one(data_dir: Path, participant: str, night: int, psg_name: str, hyp_name: str):
    psg, hyp = data_dir / psg_name, data_dir / hyp_name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_edf(psg, include=CHANNELS, preload=True, verbose="error")
        raw.set_annotations(mne.read_annotations(hyp), emit_warning=False)
    baseline, labels = extract_baseline_features_from_raw(raw, raw.annotations, subject=int(participant[3:]),
                                                           recording=night)
    baseline["Stage"] = [lab if lab is not None else "" for lab in labels]
    baseline["Participant"] = participant
    baseline["Night"] = night
    return baseline, {"participant": participant, "night": night, "psg": psg_name, "psg_sha256": sha256(psg),
                      "hypnogram_sha256": sha256(hyp), "epochs": int(len(baseline))}


def main() -> int:
    data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split()
    development = set(split["roles"]["development"])
    jobs = recordings_for(split, development)
    done = Parallel(n_jobs=4, verbose=5)(delayed(one)(data_dir, *job) for job in jobs)
    frames, info = [d[0] for d in done], [d[1] for d in done]
    table = pd.concat(frames, ignore_index=True)
    path = out_dir / "baseline_full_development.parquet"
    table.to_parquet(path, index=False)
    (out_dir / "baseline_full_development.json").write_text(json.dumps(
        {"role": "development", "participants": sorted(development), "recordings": info,
         "rows": int(len(table)), "table_sha256": sha256(path), "mne": mne.__version__,
         "numpy": np.__version__, "pandas": pd.__version__}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
