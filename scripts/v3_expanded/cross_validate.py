"""Participant-grouped cross-validation of Temporal V3 candidates on the development role only.

Candidates run in protocol order and selection stops at the first whose pooled
out-of-fold accuracy reaches 0.80:
  1. rf       - Temporal V2 Random Forest recipe, retrained on more participants
  2. hgb      - gradient boosting on the same 65 features
  3. hgb+hmm  - hybrid-HMM Viterbi decoding over the hgb out-of-fold probabilities
                (transitions and priors fitted on training folds only)

Usage: python -P -E cross_validate.py <features_dir> <out_dir>
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from v3lib import STAGES, decode_frame, feature_columns, fit_temperature, make_model, metrics, transition_model  # noqa: E402

TARGET = 0.80


def main(features_dir: Path, out_dir: Path) -> int:
    manifest = json.loads((features_dir / "manifest_development.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(features_dir / "features_development.parquet")
    assert manifest["role"] == "development" and set(df["Subject"]) == set(manifest["participants"])
    df = df.sort_values(["Subject", "Recording", "Epoch"]).reset_index(drop=True)
    cols = feature_columns(df)
    y = df["Stage"].map({s: i for i, s in enumerate(STAGES)}).to_numpy()
    groups = df["Subject"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(df[cols], y, groups))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])

    out_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    report = {
        "role": "development", "dry_run": bool(manifest.get("dry_run")), "participants": manifest["participants"], "n_participants": len(manifest["participants"]),
        "features_sha256": manifest["feature_table_sha256"], "locked_split_sha256": manifest["locked_split_sha256"],
        "git_commit": commit, "worktree_dirty": dirty, "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "fold_participants": [sorted(set(groups[te])) for _, te in folds],
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "target_accuracy": TARGET, "candidates": {}, "selected": None,
    }

    oof_cache: dict[str, np.ndarray] = {}
    for name in ("rf", "hgb", "hgb+hmm"):
        base = name.split("+")[0]
        if base not in oof_cache:
            proba = np.zeros((len(df), 5))
            for k, (tr, te) in enumerate(folds):
                model = make_model(base).fit(df.iloc[tr][cols], y[tr])
                proba[te] = model.predict_proba(df.iloc[te][cols])
                print(f"{base} fold {k + 1}/5 done", flush=True)
            oof_cache[base] = proba
        proba = oof_cache[base]
        if name.endswith("+hmm"):
            pred = np.empty(len(df), dtype=np.int64)
            for tr, te in folds:
                prior, trans = transition_model(df.iloc[tr])
                pred[te] = decode_frame(df.iloc[te], proba[te], prior, trans)
        else:
            pred = proba.argmax(1)
        m = metrics(y, pred, groups, proba)
        m["fold_accuracy"] = [float((pred[te] == y[te]).mean()) for _, te in folds]
        m["temperature_fitted_on_oof"] = fit_temperature(proba, y)
        report["candidates"][name] = m
        np.save(out_dir / f"oof_proba_{base}.npy", proba)
        print(f"{name}: acc={m['accuracy']:.4f} kappa={m['kappa']:.4f} macroF1={m['macro_f1']:.4f} "
              f"N1 F1={m['per_stage']['N1']['f1']:.4f}", flush=True)
        if m["accuracy"] >= TARGET:
            report["selected"] = name
            break

    (out_dir / "cv_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("selected:", report["selected"])
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
