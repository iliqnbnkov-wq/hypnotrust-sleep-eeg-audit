"""EXPLORATORY, development role only: per-recording robust standardisation.

Not part of the approved protocol and not used for selection. It answers one
question for the project owner: would standardising each feature within its own
night (median / IQR, no labels involved) close the gap to 80%? The folds, models,
HMM and metrics are the same as in cross_validate.py.

Usage: python -P -E explore_recording_norm.py <features_dir> <out_dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from v3lib import STAGES, decode_frame, feature_columns, make_model, metrics, transition_model  # noqa: E402


def normalise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby(["Subject", "Recording"])[cols]
    med = g.transform("median")
    iqr = g.transform(lambda s: s.quantile(0.75) - s.quantile(0.25)).replace(0, 1.0)
    out[cols] = (out[cols] - med) / iqr
    return out


def main(features_dir: Path, out_dir: Path) -> int:
    df = pd.read_parquet(features_dir / "features_development.parquet")
    df = df.sort_values(["Subject", "Recording", "Epoch"]).reset_index(drop=True)
    cols = feature_columns(df)
    df = normalise(df, cols)
    y = df["Stage"].map({s: i for i, s in enumerate(STAGES)}).to_numpy()
    groups = df["Subject"].to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(df[cols], y, groups))
    proba = np.zeros((len(df), 5))
    pred_hmm = np.empty(len(df), dtype=np.int64)
    for tr, te in folds:
        proba[te] = make_model("hgb").fit(df.iloc[tr][cols], y[tr]).predict_proba(df.iloc[te][cols])
        prior, trans = transition_model(df.iloc[tr])
        pred_hmm[te] = decode_frame(df.iloc[te], proba[te], prior, trans)
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = {"exploratory": True, "not_in_protocol": True, "git_commit": commit,
              "normalisation": "per recording (median, IQR) on all 65 temporal features",
              "hgb": metrics(y, proba.argmax(1), groups, proba), "hgb+hmm": metrics(y, pred_hmm, groups, proba)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "explore_recording_norm.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for k in ("hgb", "hgb+hmm"):
        m = report[k]
        print(f"norm {k}: acc={m['accuracy']:.4f} CI={m['accuracy_ci95_participant_bootstrap']} kappa={m['kappa']:.4f} N1 F1={m['per_stage']['N1']['f1']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
