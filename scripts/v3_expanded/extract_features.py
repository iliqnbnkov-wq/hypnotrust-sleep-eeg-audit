"""Extract Temporal V3 feature tables from verified Sleep-EDF cassette files.

Features are the 13 locked Baseline v1 features computed by the repository's own
``core.feature_extraction.extract_baseline_features_from_raw`` (the same code path
the app uses for Temporal V2 inference), expanded to 65 temporal features with
``hypnotrust.temporal.build_temporal_feature_dataframe``.

Per protocol: wake is trimmed to 30 minutes before the first and after the last
sleep epoch; S3/S4 are merged into N3; Movement and '?' epochs are dropped after
the temporal context is built.

Role gating: ``locked_test`` participants are refused unless ``--final-test`` is
passed, which is reserved for the single final evaluation.

Usage: python -P -E extract_features.py <data_dir> <out_dir> --role development [--final-test]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from core.feature_extraction import extract_baseline_features_from_raw  # noqa: E402
from hypnotrust.temporal import build_temporal_feature_dataframe  # noqa: E402

SPLIT = REPO / "experiments" / "v3_expanded_sleep_edf" / "LOCKED_SPLIT.json"
SPLIT_SHA256 = "00cf05a076e4f4999d1445ce55a0a20a0dc71346106216b423de6ee2d0590c7a"
# CLAUDE.md keeps subject 9 as holdout only for the V1/V2 work. For Temporal V3 the
# project owner released SC409 into development on 2026-12-16, as the approved
# protocol specifies. No participant is excluded from the development role here.
HOLDOUT_ONLY: set[str] = set()
WAKE_TRIM_EPOCHS = 60  # 30 minutes
CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split() -> dict:
    # Hash with LF line endings so a Windows (autocrlf) checkout verifies the same bytes as git stores.
    digest = hashlib.sha256(SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != SPLIT_SHA256:
        raise RuntimeError(f"LOCKED_SPLIT.json changed since lock: {digest}")
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def recordings_for(split: dict, participants: set[str]) -> list[tuple[str, int, str, str]]:
    psg, hyp = {}, {}
    for name, meta in split["files"].items():
        key = (f"SC4{meta['subject']:02d}", meta["night"])
        (psg if meta["type"] == "PSG" else hyp)[key] = name
    return [(p, n, psg[(p, n)], hyp[(p, n)]) for (p, n) in sorted(psg) if p in participants]


def extract_one(data_dir: Path, participant: str, night: int, psg_name: str, hyp_name: str) -> tuple[pd.DataFrame, dict]:
    psg, hyp = data_dir / psg_name, data_dir / hyp_name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_edf(psg, include=CHANNELS, preload=True, verbose="error")
        raw.set_annotations(mne.read_annotations(hyp), emit_warning=False)
    baseline, labels = extract_baseline_features_from_raw(
        raw, raw.annotations, subject=int(participant[3:]), recording=night
    )
    labels = np.array([lab if lab is not None else "" for lab in labels], dtype=object)
    sleep_idx = np.flatnonzero(np.isin(labels, ["N1", "N2", "N3", "REM"]))
    start = max(0, sleep_idx[0] - WAKE_TRIM_EPOCHS)
    stop = min(len(labels), sleep_idx[-1] + WAKE_TRIM_EPOCHS + 1)
    window = baseline.iloc[start:stop].reset_index(drop=True)
    window_labels = labels[start:stop]
    temporal = build_temporal_feature_dataframe(window)
    temporal["Stage"] = window_labels
    temporal["Subject"] = participant  # store the SC4xx participant code (the validator needed an integer)
    temporal = temporal[temporal["Stage"] != ""].reset_index(drop=True)
    info = {
        "participant": participant, "night": night, "psg": psg_name, "hypnogram": hyp_name,
        "psg_sha256": sha256(psg), "hypnogram_sha256": sha256(hyp),
        "epochs_total": int(len(labels)), "window": [int(start), int(stop)],
        "epochs_kept": int(len(temporal)), "epochs_dropped_unscored": int((window_labels == "").sum()),
        "stage_counts": temporal["Stage"].value_counts().to_dict(),
    }
    return temporal, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--role", required=True, choices=["development", "secondary_external", "locked_test"])
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--dry-run-available", action="store_true",
                    help="pipeline check on participants whose files are already present; never used for selection")
    args = ap.parse_args()

    if args.role == "locked_test" and not args.final_test:
        raise SystemExit("locked_test is opened once, for the final evaluation only (--final-test).")
    if args.dry_run_available and args.role != "development":
        raise SystemExit("dry runs are limited to the development role")
    split = load_split()
    participants = set(split["roles"][args.role]) - (HOLDOUT_ONLY if args.role == "development" else set())
    recs = recordings_for(split, participants)
    if args.dry_run_available:
        present = {r[0] for r in recs if all((args.data_dir / f).exists() for f in (r[2], r[3]))}
        complete = {p for p in present if all((args.data_dir / f).exists() for q, _, *fs in recs if q == p for f in fs)}
        participants = complete
        recs = [r for r in recs if r[0] in participants]
    for _, _, *names in recs:  # every input must match the SHA-1 fixed in the locked split
        for name in names:
            if sha1(args.data_dir / name) != split["files"][name]["sha1"]:
                raise SystemExit(f"SHA-1 mismatch for {name}")
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(extract_one)(args.data_dir, *rec) for rec in recs
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.concat([r[0] for r in results], ignore_index=True)
    out = args.out_dir / f"features_{args.role}.parquet"
    table.to_parquet(out, index=False)
    manifest = {
        "role": args.role, "dry_run": bool(args.dry_run_available), "participants": sorted(participants), "excluded_holdout_only": sorted(HOLDOUT_ONLY & set(split["roles"][args.role])),
        "locked_split_sha256": SPLIT_SHA256, "mne": mne.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "feature_table": out.name, "feature_table_sha256": sha256(out), "rows": int(len(table)),
        "recordings": [r[1] for r in results],
    }
    (args.out_dir / f"manifest_{args.role}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{args.role}: {len(recs)} recordings, {len(table)} epochs -> {out}")
    print(table["Stage"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
