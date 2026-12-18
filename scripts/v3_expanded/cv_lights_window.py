"""PROTOCOL AMENDMENT 2 (draft): does V3 hold when its night window comes from lights-off instead of the hypnogram?

NOT RUN until the owner approves amendment 2 and chooses the end-of-night rule. Development participants only.

For each of the five folds of the original V3 CV (fold_participants in cv_report.json), the frozen V3 recipe
(hgb, fixed hyper-parameters, HMM fitted on training labels) is refitted on the training participants'
experiment-window epochs, exactly as V3 was built. The held-out participants are then staged twice:
  - "experiment": the hypnogram window (reproduces the original CV setting), and
  - "lights": LightsOff .. LightsOff + <hours> h (or end of record), no hypnogram used.
Temporal context is rebuilt inside each window; scoring uses epochs with a scored stage only.
Fold models are analysis models and are never saved.

usage: python scripts/v3_expanded/cv_lights_window.py <baseline_full_development.parquet> <SC_LIGHTS_OFF.csv>
       <cassette dir> <cv_report.json> <hours> <out dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2]), str(HERE.parents[2] / "src")]
from lights_window_compare import edf_start, lights_off_seconds, load_subjects  # noqa: E402
from v3lib import STAGES, decode_frame, feature_columns, make_model, metrics, transition_model  # noqa: E402

EPOCH_S = 30
WAKE_TRIM_EPOCHS = 60
SLEEP = ("N1", "N2", "N3", "REM")


def experiment_window(stages: np.ndarray) -> tuple[int, int]:
    idx = np.flatnonzero(np.isin(stages, SLEEP))
    return max(0, idx[0] - WAKE_TRIM_EPOCHS), min(len(stages), idx[-1] + WAKE_TRIM_EPOCHS + 1)


def lights_window(lights_off_epoch: float, hours: float, n_epochs: int) -> tuple[int, int]:
    start = int(np.ceil(lights_off_epoch - 1e-9))
    stop = min(n_epochs, int(np.floor(lights_off_epoch + hours * 3600 / EPOCH_S + 1e-9)))
    if not 0 <= start < stop:
        raise ValueError("empty lights window")
    return start, stop


def window_features(night: pd.DataFrame, start: int, stop: int) -> pd.DataFrame:
    """Temporal V2 features rebuilt inside [start, stop), unscored epochs dropped afterwards."""
    from hypnotrust.temporal import build_temporal_feature_dataframe

    part = night.iloc[start:stop].reset_index(drop=True)
    stages = part["Stage"].to_numpy()
    meta = part[["Participant", "Night"]].copy()
    part = part.drop(columns=["Participant", "Night"])
    part["Epoch"] = np.arange(start, stop)
    part["Stage"] = np.where(stages == "", "Wake", stages)  # placeholder as in core.feature_extraction; not a feature
    temporal = build_temporal_feature_dataframe(part)
    temporal["Stage"] = stages
    temporal["Subject"] = meta["Participant"].to_numpy()
    temporal["Recording"] = meta["Night"].to_numpy()
    return temporal[temporal["Stage"].isin(STAGES)].reset_index(drop=True)


def build(full: pd.DataFrame, lights: dict, data_dir: Path, hours: float) -> dict[str, pd.DataFrame]:
    out = {"experiment": [], "lights": []}
    for (participant, night), frame in full.groupby(["Participant", "Night"], sort=True):
        frame = frame.reset_index(drop=True)
        psg = next(data_dir.glob(f"SC4{participant[3:]}{night}*-PSG.edf"))
        off_epoch = lights_off_seconds(edf_start(psg), lights[(participant, int(night))]) / EPOCH_S
        out["experiment"].append(window_features(frame, *experiment_window(frame["Stage"].to_numpy())))
        out["lights"].append(window_features(frame, *lights_window(off_epoch, hours, len(frame))))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def main() -> int:
    full_path, lights_csv, data_dir, cv_report, hours, out_dir = sys.argv[1:7]
    hours = float(hours)
    full = pd.read_parquet(full_path)
    folds = json.loads(Path(cv_report).read_text(encoding="utf-8"))["fold_participants"]
    windows = build(full, load_subjects(Path(lights_csv)), Path(data_dir), hours)
    cols = feature_columns(windows["experiment"])
    idx = {s: i for i, s in enumerate(STAGES)}
    preds = {k: np.empty(len(v), dtype=np.int64) for k, v in windows.items()}
    for k, test in enumerate(folds):
        train = windows["experiment"][~windows["experiment"]["Subject"].isin(test)]
        model = make_model("hgb").fit(train[cols], train["Stage"].map(idx).to_numpy())
        prior, trans = transition_model(train)
        for name, frame in windows.items():
            rows = frame["Subject"].isin(test).to_numpy()
            proba = model.predict_proba(frame.loc[rows, cols])
            preds[name][rows] = decode_frame(frame.loc[rows].reset_index(drop=True), proba, prior, trans)
        print(f"fold {k + 1}/5 done", flush=True)
    report = {"amendment": 2, "role": "development", "hours_after_lights_off": hours, "windows": {}}
    for name, frame in windows.items():
        y = frame["Stage"].map(idx).to_numpy()
        report["windows"][name] = metrics(y, preds[name], frame["Subject"].to_numpy())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"cv_lights_{hours:g}h.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, m in report["windows"].items():
        print(name, m["epochs"], f"acc={m['accuracy']:.4f} kappa={m['kappa']:.4f}", m["accuracy_ci95_participant_bootstrap"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
