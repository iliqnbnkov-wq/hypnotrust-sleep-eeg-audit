"""Extract raw 30 s epochs (EEG Fpz-Cz, EOG horizontal) for candidate 4 (protocol amendment 1).

The epoch window and labels are exactly those of extract_features.py (same label code, 30 min wake
trim). Each channel is standardised within its recording window (median, IQR), clipped to +/-20 and
stored as float16. Unscored epochs stay in the window (they serve as context) but are marked unkept.
Role gating is identical to extract_features.py.

Usage: python -P -E extract_raw_epochs.py <data_dir> <out_dir> --role development [--final-test]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_features as ef  # noqa: E402  (also puts the repository on sys.path)

import mne  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from core.feature_extraction import _labels_from_annotations, _resolve_channel  # noqa: E402

CHANNELS = ("Fpz-Cz", "horizontal")
STAGES = ("Wake", "N1", "N2", "N3", "REM")


def extract_one(data_dir: Path, participant: str, night: int, psg_name: str, hyp_name: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_edf(data_dir / psg_name, include=ef.CHANNELS, preload=True, verbose="error")
        raw.set_annotations(mne.read_annotations(data_dir / hyp_name), emit_warning=False)
    fs = float(raw.info["sfreq"])
    per = int(round(30 * fs))
    signals = {c: raw.get_data(picks=[_resolve_channel(raw, c)])[0] * 1e6 for c in ("Fpz-Cz", "Pz-Oz", "horizontal")}
    n_epochs = min(len(s) // per for s in signals.values())  # same count as the feature extractor
    labels = _labels_from_annotations(raw.annotations, n_epochs, 30)
    labels = np.array([lab if lab is not None else "" for lab in labels], dtype=object)
    sleep_idx = np.flatnonzero(np.isin(labels, ["N1", "N2", "N3", "REM"]))
    start = max(0, sleep_idx[0] - ef.WAKE_TRIM_EPOCHS)
    stop = min(len(labels), sleep_idx[-1] + ef.WAKE_TRIM_EPOCHS + 1)
    x = np.stack([signals[c][start * per: stop * per].reshape(stop - start, per) for c in CHANNELS], axis=1)
    for ch in range(x.shape[1]):
        med = np.median(x[:, ch])
        iqr = np.subtract(*np.percentile(x[:, ch], [75, 25])) or 1.0
        x[:, ch] = np.clip((x[:, ch] - med) / iqr, -20, 20)
    window_labels = labels[start:stop]
    return {"participant": participant, "night": night, "x": x.astype(np.float16),
            "y": np.array([STAGES.index(s) if s else -1 for s in window_labels], dtype=np.int8),
            "epoch": np.arange(start, stop, dtype=np.int32)}  # absolute epoch numbers, as in the feature table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--role", required=True, choices=["development", "secondary_external", "locked_test"])
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    if args.role == "locked_test" and not args.final_test:
        raise SystemExit("locked_test is opened once, for the final evaluation only (--final-test).")
    split = ef.load_split()
    participants = set(split["roles"][args.role]) - (ef.HOLDOUT_ONLY if args.role == "development" else set())
    recs = ef.recordings_for(split, participants)
    for _, _, *names in recs:
        for name in names:
            if ef.sha1(args.data_dir / name) != split["files"][name]["sha1"]:
                raise SystemExit(f"SHA-1 mismatch for {name}")
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(extract_one)(args.data_dir, *r) for r in recs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"raw_{args.role}.npz"
    np.savez(out, x=np.concatenate([r["x"] for r in results]), y=np.concatenate([r["y"] for r in results]),
             epoch=np.concatenate([r["epoch"] for r in results]),
             subject=np.concatenate([[r["participant"]] * len(r["y"]) for r in results]),
             recording=np.concatenate([[r["night"]] * len(r["y"]) for r in results]).astype(np.int8))
    manifest = {"role": args.role, "participants": sorted(participants), "channels": list(CHANNELS),
                "standardisation": "per recording window: (x - median) / IQR, clipped to +/-20, float16",
                "file": out.name, "file_sha256": ef.sha256(out), "locked_split_sha256": ef.SPLIT_SHA256,
                "windows": int(sum(len(r["y"]) for r in results)),
                "kept_epochs": int(sum(int((r["y"] >= 0).sum()) for r in results))}
    (args.out_dir / f"raw_manifest_{args.role}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "participants"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
