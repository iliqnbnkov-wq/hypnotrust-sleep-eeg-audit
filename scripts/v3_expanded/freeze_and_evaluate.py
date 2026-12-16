"""Freeze the selected Temporal V3 model, then evaluate it once on the locked test.

Step 1 (freeze): fit the candidate chosen by cross-validation on all development
participants, with the temperature and HMM transitions fitted on development data
only, and record the SHA-256 of the saved model.

Step 2 (evaluate): runs only against a frozen model whose SHA-256 still matches,
only once (a marker file blocks reruns), and scores Temporal V3 and the frozen
Temporal V2 on the same locked-test epochs, plus the secondary external set.

Usage:
  python -P -E freeze_and_evaluate.py freeze   <features_dir> <cv_dir> <out_dir>
  python -P -E freeze_and_evaluate.py evaluate <features_dir> <out_dir>
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from v3lib import STAGES, apply_temperature, decode_frame, feature_columns, fit_temperature, make_model, metrics, transition_model  # noqa: E402

V2_MODEL = REPO / "results" / "temporal_v2" / "sleep_stage_random_forest_temporal_v2.joblib"
V2_FEATURES = REPO / "results" / "temporal_v2" / "sleep_stage_temporal_v2_features.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def load(features_dir: Path, role: str) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((features_dir / f"manifest_{role}.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(features_dir / manifest["feature_table"])
    assert sha256(features_dir / manifest["feature_table"]) == manifest["feature_table_sha256"]
    return df.sort_values(["Subject", "Recording", "Epoch"]).reset_index(drop=True), manifest


def freeze(features_dir: Path, cv_dir: Path, out_dir: Path) -> int:
    cv = json.loads((cv_dir / "cv_report.json").read_text(encoding="utf-8"))
    if cv.get("dry_run", True):
        raise SystemExit("Refusing to freeze from a dry-run cross-validation.")
    name = cv["selected"] or max(cv["candidates"], key=lambda k: cv["candidates"][k]["accuracy"])
    df, manifest = load(features_dir, "development")
    cols = feature_columns(df)
    y = df["Stage"].map({s: i for i, s in enumerate(STAGES)}).to_numpy()
    base = name.split("+")[0]
    model = make_model(base).fit(df[cols], y)
    oof = np.load(cv_dir / f"oof_proba_{base}.npy")
    prior, trans = transition_model(df)
    bundle = {"name": name, "model": model, "columns": cols, "temperature": fit_temperature(oof, y),
              "use_hmm": name.endswith("+hmm"), "prior": prior, "trans": trans, "stages": STAGES}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "temporal_v3_model.joblib"
    joblib.dump(bundle, path)
    frozen = {"model": name, "selected_by_cv": cv["selected"] is not None, "model_sha256": sha256(path),
              "trained_on": manifest["participants"], "development_epochs": int(len(df)),
              "features_sha256": manifest["feature_table_sha256"], "git_commit": git_commit(),
              "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "FROZEN_MODEL.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    print(json.dumps(frozen, indent=1))
    return 0


def predict(bundle: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    proba = apply_temperature(bundle["model"].predict_proba(df[bundle["columns"]]), bundle["temperature"])
    pred = decode_frame(df, proba, bundle["prior"], bundle["trans"]) if bundle["use_hmm"] else proba.argmax(1)
    return proba, pred


def v2_predict(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    model = joblib.load(V2_MODEL)
    cols = json.loads(V2_FEATURES.read_text(encoding="utf-8"))
    cols = cols.get("feature_columns", cols.get("features", cols)) if isinstance(cols, dict) else cols
    proba = model.predict_proba(df[cols])
    classes = [str(c) for c in model.classes_]
    reorder = np.zeros((len(df), 5))
    for j, c in enumerate(classes):
        reorder[:, STAGES.index(c)] = proba[:, j]
    return reorder, reorder.argmax(1)


def evaluate(features_dir: Path, out_dir: Path) -> int:
    marker = out_dir / "LOCKED_TEST_EVALUATED.json"
    if marker.exists():
        raise SystemExit(f"The locked test was already evaluated: {marker.read_text(encoding='utf-8')}")
    frozen = json.loads((out_dir / "FROZEN_MODEL.json").read_text(encoding="utf-8"))
    path = out_dir / "temporal_v3_model.joblib"
    if sha256(path) != frozen["model_sha256"]:
        raise SystemExit("Frozen model changed after freezing.")
    marker.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "model_sha256": frozen["model_sha256"]}), encoding="utf-8")
    bundle = joblib.load(path)
    report = {"frozen_model": frozen, "git_commit": git_commit(), "v2_model_sha256": sha256(V2_MODEL), "sets": {}}
    for role in ("locked_test", "secondary_external"):
        df, manifest = load(features_dir, role)
        assert not set(df["Subject"]) & set(frozen["trained_on"])
        y = df["Stage"].map({s: i for i, s in enumerate(STAGES)}).to_numpy()
        subj = df["Subject"].to_numpy()
        p3, y3 = predict(bundle, df)
        p2, y2 = v2_predict(df)
        report["sets"][role] = {"participants": manifest["participants"], "features_sha256": manifest["feature_table_sha256"],
                                "temporal_v3": metrics(y, y3, subj, p3), "temporal_v2_frozen": metrics(y, y2, subj, p2)}
        pd.DataFrame({"Subject": subj, "Recording": df["Recording"], "Epoch": df["Epoch"], "Stage": df["Stage"],
                      "V3": [STAGES[i] for i in y3], "V2": [STAGES[i] for i in y2]}).to_csv(out_dir / f"predictions_{role}.csv", index=False)
    (out_dir / "locked_test_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for role, r in report["sets"].items():
        for k in ("temporal_v3", "temporal_v2_frozen"):
            m = r[k]
            print(f"{role} {k}: acc={m['accuracy']:.4f} CI={m['accuracy_ci95_participant_bootstrap']} kappa={m['kappa']:.4f} "
                  f"N1 F1={m['per_stage']['N1']['f1']:.4f}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "freeze":
        sys.exit(freeze(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
    if cmd == "evaluate":
        sys.exit(evaluate(Path(sys.argv[2]), Path(sys.argv[3])))
    raise SystemExit(__doc__)
