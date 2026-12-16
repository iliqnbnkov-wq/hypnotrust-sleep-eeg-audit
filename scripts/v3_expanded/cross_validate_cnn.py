"""Candidate 4 (protocol amendment 1): participant-grouped CV of cnn and cnn+hmm on development only.

Folds are recomputed exactly as in cross_validate.py on the feature table (same rows, same seed), and
each participant keeps its fold. Out-of-fold probabilities are saved in feature-table row order, so the
same metrics and HMM code apply. Then the stop rule over candidates 1-4 is applied and written to
selection.json.

Usage: <venv python> -P -E cross_validate_cnn.py <features_dir> <raw_dir> <cv_dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import cnn_model  # noqa: E402
from v3lib import STAGES, decode_frame, feature_columns, fit_temperature, metrics, transition_model  # noqa: E402

TARGET = 0.80


def main(features_dir: Path, raw_dir: Path, cv_dir: Path) -> int:
    log_path = cv_dir / "cnn_train.log"

    def log(msg):
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    df = pd.read_parquet(features_dir / "features_development.parquet")
    df = df.sort_values(["Subject", "Recording", "Epoch"]).reset_index(drop=True)
    cols = feature_columns(df)
    y = df["Stage"].map({s: i for i, s in enumerate(STAGES)}).to_numpy()
    groups = df["Subject"].to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(df[cols], y, groups))
    fold_of = {s: k for k, (_, te) in enumerate(folds) for s in set(groups[te])}

    raw = np.load(raw_dir / "raw_development.npz")
    rsub, rrec, repo, ry = raw["subject"].astype(str), raw["recording"].astype(int), raw["epoch"], raw["y"].astype(int)
    kept = np.flatnonzero(ry >= 0)
    keys = pd.DataFrame({"Subject": rsub[kept], "Recording": rrec[kept], "Epoch": repo[kept], "row": kept})
    aligned = df[["Subject", "Recording", "Epoch"]].merge(keys, how="left", on=["Subject", "Recording", "Epoch"])
    assert aligned["row"].notna().all() and len(aligned) == len(df) == len(kept)
    raw_row = aligned["row"].to_numpy(dtype=np.int64)  # feature-table row -> raw window row
    assert (ry[raw_row] == y).all(), "raw labels differ from feature labels"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device} torch={torch.__version__} rows={len(df)} windows={len(ry)}")
    x = torch.from_numpy(raw["x"])  # float16, CPU
    ctx = cnn_model.context_index(rsub, rrec)
    proba = np.zeros((len(df), 5))
    for k, (tr, te) in enumerate(folds):
        tick = time.time()
        log(f"fold {k + 1}/5: train {len(tr)} test {len(te)}")
        model = cnn_model.train(x, ctx, raw_row[tr], ry, device, log)
        proba[te] = cnn_model.predict(model, x, ctx, raw_row[te], device)
        log(f"fold {k + 1}/5 acc {(proba[te].argmax(1) == y[te]).mean():.4f} ({(time.time() - tick) / 60:.1f} min)")
        torch.save(model.state_dict(), cv_dir / f"cnn_fold{k + 1}.pt")
    np.save(cv_dir / "oof_proba_cnn.npy", proba)

    pred_hmm = np.empty(len(df), dtype=np.int64)
    for tr, te in folds:
        prior, trans = transition_model(df.iloc[tr])
        pred_hmm[te] = decode_frame(df.iloc[te], proba[te], prior, trans)
    out = {}
    for name, pred in (("cnn", proba.argmax(1)), ("cnn+hmm", pred_hmm)):
        m = metrics(y, pred, groups, proba)
        m["fold_accuracy"] = [float((pred[te] == y[te]).mean()) for _, te in folds]
        m["temperature_fitted_on_oof"] = fit_temperature(proba, y)
        out[name] = m
        log(f"{name}: acc={m['accuracy']:.4f} CI={m['accuracy_ci95_participant_bootstrap']} kappa={m['kappa']:.4f} "
            f"macroF1={m['macro_f1']:.4f} N1 F1={m['per_stage']['N1']['f1']:.4f}")

    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    report = {"amendment": "PROTOCOL_AMENDMENT_1.md", "git_commit": commit, "worktree_dirty": dirty,
              "torch": torch.__version__, "device": device, "raw_manifest": json.loads(
                  (raw_dir / "raw_manifest_development.json").read_text(encoding="utf-8")) | {"participants": "see features"},
              "candidates": out}
    (cv_dir / "cv_report_cnn.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    base = json.loads((cv_dir / "cv_report.json").read_text(encoding="utf-8"))
    order = ["rf", "hgb", "hgb+hmm", "cnn+hmm"]
    acc = {n: (base["candidates"] | out)[n]["accuracy"] for n in order}
    selected = next((n for n in order if acc[n] >= TARGET), None)
    selection = {"order": order, "accuracy": acc, "target": TARGET, "selected_by_stop_rule": selected,
                 "frozen_candidate": selected or max(order, key=acc.get),
                 "rule": "first candidate with OOF accuracy >= target; otherwise the best of the four"}
    (cv_dir / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    log(json.dumps(selection))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
