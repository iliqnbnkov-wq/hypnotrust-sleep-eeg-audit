"""External check of the frozen Temporal V3 on Sleep-EDF Sleep Telemetry (protocol amendment 3).

Steps (each refuses to run if the locked inputs changed):
  download  <data_dir>             fetch the 88 files in ST_LOCKED_LIST.json, verify each SHA-256
  extract   <data_dir> <work_dir>  locked-test window rule and features, one table per condition
  evaluate  <work_dir>             score frozen V3 and frozen V2 exactly once (a marker blocks reruns)

Nothing is fitted, tuned or selected here. The frozen artifacts are only read after their SHA-256 checks.
Research result on a population with mild difficulty falling asleep; not clinical validation.

Usage: python -P -E evaluate_st.py download|extract|evaluate ...
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPANDED = REPO / "scripts" / "v3_expanded"
sys.path[:0] = [str(EXPANDED), str(REPO), str(REPO / "src")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXPERIMENT = REPO / "experiments" / "v3_external_sleep_telemetry"
LOCKED_LIST = EXPERIMENT / "ST_LOCKED_LIST.json"
# Fixed in PROTOCOL_AMENDMENT_3.md before any ST PSG or hypnogram was downloaded (LF bytes).
LOCKED_LIST_SHA256 = "e9cc487af1f0b814c9499b14afd861ab057d7e554955ce0a0b4b729da8ff878b"
LOCKED_SPLIT_SHA256 = "00cf05a076e4f4999d1445ce55a0a20a0dc71346106216b423de6ee2d0590c7a"
V3_SHA256 = "a8a57def990f7a2abbd4dc6f41ca73fd04c0f569b89d190514b1416343796484"
V2_SHA256 = "e9f22f087743cbd32b50a73d7368493c9c003fa90364d442526a7b13eae5dcb9"
CONDITIONS = ("placebo", "temazepam")  # primary, secondary; never pooled into one headline number
N_BOOT, BOOT_SEED = 2000, 20261216
ECE_DEFINITION = ("v3lib.ece: top-label, 15 equal-width confidence bins (lo, hi], weighted |accuracy - mean "
                  "confidence|; V3 on temperature-scaled HGB probabilities before HMM, V2 on raw forest probabilities")


def sha256_file(path: Path, *, lf: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if lf else data).hexdigest()


def locked_list() -> dict:
    if sha256_file(LOCKED_LIST, lf=True) != LOCKED_LIST_SHA256:
        raise SystemExit("ST_LOCKED_LIST.json changed after the protocol was locked")
    split = REPO / "experiments" / "v3_expanded_sleep_edf" / "LOCKED_SPLIT.json"
    if sha256_file(split, lf=True) != LOCKED_SPLIT_SHA256:
        raise SystemExit("LOCKED_SPLIT.json changed")
    return json.loads(LOCKED_LIST.read_text(encoding="utf-8"))


def fetch(base: str, data_dir: Path, name: str, expected: str) -> tuple[str, bool]:
    target = data_dir / name
    if target.exists() and sha256_file(target) == expected:
        return name, True
    part = data_dir / (name + ".part")
    for _ in range(5):
        subprocess.run(["curl.exe", "-L", "-s", "-S", "-C", "-", "--retry", "5", "--retry-delay", "3",
                        "--speed-limit", "1000", "--speed-time", "60", "-o", str(part), base + name], check=False)
        if part.exists() and sha256_file(part) == expected:
            part.replace(target)
            return name, True
        part.unlink(missing_ok=True)
    return name, False


def download(data_dir: Path) -> int:
    locked = locked_list()
    data_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(r[kind], r[kind + "_sha256"]) for r in locked["recordings"] for kind in ("psg", "hypnogram")]
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda job: fetch(locked["base_url"], data_dir, *job), jobs))
    failed = [name for name, ok in results if not ok]
    print(f"verified {len(results) - len(failed)}/{len(results)}; failed={failed}")
    return 1 if failed else 0


def baseline_without_nan_check(raw, annotations, subject: int, night: int) -> tuple[pd.DataFrame, np.ndarray]:
    """``core.feature_extraction.extract_baseline_features_from_raw`` with the same helpers, in the same order,
    minus its final whole-recording NaN refusal (addendum B). Rows of zero-signal epochs keep their NaN."""
    import core.feature_extraction as fe
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS

    sfreq = float(raw.info["sfreq"])
    spe = int(round(30 * sfreq))
    names = {c: fe._resolve_channel(raw, c) for c in ("Fpz-Cz", "Pz-Oz", "horizontal")}
    epochs = {c: fe._epoch_signal(raw.get_data(picks=[a])[0] * 1e6, spe) for c, a in names.items()}
    n = min(len(a) for a in epochs.values())
    epochs = {c: a[:n] for c, a in epochs.items()}
    labels = fe._labels_from_annotations(annotations=annotations, n_epochs=n, epoch_length_sec=30)
    rows = {"Subject": [subject] * n, "Recording": [night] * n, "Epoch": list(range(n)),
            "Stage": [lab if lab is not None else "Wake" for lab in labels]}
    for channel in fe.EEG_CHANNELS:
        powers = fe._relative_bandpowers(epochs[channel], sfreq)
        for band in ("Delta", "Theta", "Alpha", "Sigma", "Beta"):
            rows[f"{channel}_{band}"] = powers[band]
    rows.update(fe._eog_features(epochs[fe.EOG_CHANNEL], sfreq))
    df = pd.DataFrame(rows).loc[:, ["Subject", "Recording", "Epoch", "Stage"] + list(BASELINE_FEATURE_COLUMNS)]
    return df, np.array([lab if lab is not None else "" for lab in labels], dtype=object)


def extract_one_zero_signal(data_dir: Path, participant: str, night: int, psg_name: str, hyp_name: str):
    """``extract_features.extract_one`` with addendum B: the window is set on the full epoch sequence exactly as
    before; zero-signal epochs (NaN features) inside it are then removed from the input and from scoring, and
    the temporal context is built on the remaining epochs."""
    import warnings

    import mne
    from extract_features import CHANNELS, WAKE_TRIM_EPOCHS
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS
    from hypnotrust.temporal import build_temporal_feature_dataframe

    psg, hyp = data_dir / psg_name, data_dir / hyp_name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_edf(psg, include=CHANNELS, preload=True, verbose="error")
        raw.set_annotations(mne.read_annotations(hyp), emit_warning=False)
    baseline, labels = baseline_without_nan_check(raw, raw.annotations, int(participant[3:]), night)
    sleep_idx = np.flatnonzero(np.isin(labels, ["N1", "N2", "N3", "REM"]))
    start = max(0, sleep_idx[0] - WAKE_TRIM_EPOCHS)
    stop = min(len(labels), sleep_idx[-1] + WAKE_TRIM_EPOCHS + 1)
    window = baseline.iloc[start:stop].reset_index(drop=True)
    window_labels = labels[start:stop]
    zero = window[list(BASELINE_FEATURE_COLUMNS)].isna().any(axis=1).to_numpy()
    removed = window.loc[zero, "Epoch"].astype(int).tolist()
    removed_scored = [int(e) for e, lab in zip(window["Epoch"], window_labels) if lab != ""
                      and int(e) in set(removed)]
    window, window_labels = window.loc[~zero].reset_index(drop=True), window_labels[~zero]
    # Context over the remaining epochs (addendum B, point 3): number them consecutively for the context
    # builder, which requires it, then restore the original epoch numbers. Identity when nothing was removed.
    original_epochs = window["Epoch"].to_numpy()
    window["Epoch"] = np.arange(start, start + len(window))
    temporal = build_temporal_feature_dataframe(window)
    assert (temporal["Epoch"].to_numpy() == window["Epoch"].to_numpy()).all()
    temporal["Epoch"] = original_epochs
    temporal["Stage"] = window_labels
    temporal["Subject"] = participant
    temporal = temporal[temporal["Stage"] != ""].reset_index(drop=True)
    info = {"participant": participant, "night": night, "psg": psg_name, "hypnogram": hyp_name,
            "psg_sha256": sha256_file(psg), "hypnogram_sha256": sha256_file(hyp),
            "epochs_total": int(len(labels)), "window": [int(start), int(stop)],
            "zero_signal_epochs_removed": removed, "zero_signal_scored_epochs_removed": removed_scored,
            "epochs_kept": int(len(temporal)), "epochs_dropped_unscored": int((window_labels == "").sum()),
            "stage_counts": temporal["Stage"].value_counts().to_dict()}
    return temporal, info


def extract(data_dir: Path, work_dir: Path) -> int:
    extract_one = extract_one_zero_signal  # addendum B; identical to extract_features.extract_one without zero-signal epochs

    locked = locked_list()
    work_dir.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        recs = [r for r in locked["recordings"] if r["condition"] == condition]
        tables, infos, excluded = [], [], []
        for r in recs:
            for kind in ("psg", "hypnogram"):
                if sha256_file(data_dir / r[kind]) != r[kind + "_sha256"]:
                    raise SystemExit(f"SHA-256 mismatch for {r[kind]}")
            try:  # amendment 3, addendum A: a recording the unchanged feature code rejects is excluded, not repaired
                table, info = extract_one(data_dir, r["participant"], r["night"], r["psg"], r["hypnogram"])
            except ValueError as error:
                excluded.append({"participant": r["participant"], "night": r["night"], "psg": r["psg"],
                                 "reason": f"feature extraction refused the recording: {error}"})
                print(condition, r["participant"], r["night"], "EXCLUDED", error, flush=True)
                continue
            tables.append(table)
            infos.append(info | {"condition": condition})
            print(condition, r["participant"], r["night"], info["epochs_kept"], flush=True)
        out = work_dir / f"features_st_{condition}.parquet"
        pd.concat(tables, ignore_index=True).to_parquet(out, index=False)
        manifest = {"condition": condition, "participants": sorted({i["participant"] for i in infos}), "excluded": excluded,
                    "feature_table": out.name, "feature_table_sha256": sha256_file(out),
                    "rows": int(sum(len(t) for t in tables)), "recordings": infos,
                    "locked_list_sha256": LOCKED_LIST_SHA256}
        (work_dir / f"manifest_st_{condition}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 0


def macro_f1_ci(y_true, y_pred, subjects) -> list[float]:
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(BOOT_SEED)
    uniq = np.unique(subjects)
    pos = {u: np.flatnonzero(subjects == u) for u in uniq}
    values = []
    for _ in range(N_BOOT):
        idx = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        values.append(f1_score(y_true[idx], y_pred[idx], average="macro", labels=list(range(5)), zero_division=0))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def evaluate(work_dir: Path) -> int:
    from freeze_and_evaluate import git_commit, predict, v2_predict
    from v3lib import STAGES, metrics
    from hypnotrust.studio.temporal_v3 import V3_MODEL_PATH, load_v3_bundle, v3_training_participants

    locked_list()
    out_dir = EXPERIMENT / "results"
    out_dir.mkdir(exist_ok=True)
    marker = out_dir / "ST_EVALUATED.json"
    if marker.exists():
        raise SystemExit(f"Sleep Telemetry was already evaluated: {marker.read_text(encoding='utf-8')}")
    v2_path = REPO / "results" / "temporal_v2" / "sleep_stage_random_forest_temporal_v2.joblib"
    if sha256_file(V3_MODEL_PATH) != V3_SHA256 or sha256_file(v2_path) != V2_SHA256:
        raise SystemExit("A frozen model changed")
    frames = {}
    for condition in CONDITIONS:
        manifest = json.loads((work_dir / f"manifest_st_{condition}.json").read_text(encoding="utf-8"))
        table = work_dir / manifest["feature_table"]
        if sha256_file(table) != manifest["feature_table_sha256"] or manifest["locked_list_sha256"] != LOCKED_LIST_SHA256:
            raise SystemExit(f"{condition} features changed after extraction")
        frames[condition] = (pd.read_parquet(table).sort_values(["Subject", "Recording", "Epoch"]).reset_index(drop=True),
                             manifest)
    marker.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "v3_sha256": V3_SHA256, "v2_sha256": V2_SHA256,
                                  "locked_list_sha256": LOCKED_LIST_SHA256}), encoding="utf-8")
    bundle = load_v3_bundle()
    assert not {p for df, _ in frames.values() for p in df["Subject"]} & set(v3_training_participants())
    report = {"protocol": "experiments/v3_external_sleep_telemetry/PROTOCOL_AMENDMENT_3.md",
              "label": "Research result on Sleep-EDF Sleep Telemetry (mild difficulty falling asleep); "
                       "not clinical validation. Descriptive: no model, threshold or window is changed on it.",
              "git_commit": git_commit(), "v3_model_sha256": V3_SHA256, "v2_model_sha256": V2_SHA256,
              "locked_list_sha256": LOCKED_LIST_SHA256, "ece_definition": ECE_DEFINITION,
              "bootstrap": {"unit": "participant", "replicates": N_BOOT, "seed": BOOT_SEED}, "sets": {}}
    for condition, (df, manifest) in frames.items():
        y = df["Stage"].map({s: i for i, s in enumerate(STAGES)}).to_numpy()
        subjects = df["Subject"].to_numpy()
        p3, y3 = predict(bundle, df)
        p2, y2 = v2_predict(df)
        result = {"participants": manifest["participants"], "features_sha256": manifest["feature_table_sha256"],
                  "recordings": manifest["recordings"], "excluded": manifest["excluded"]}
        for name, pred, proba in (("temporal_v3", y3, p3), ("temporal_v2_frozen", y2, p2)):
            m = metrics(y, pred, subjects, proba, n_boot=N_BOOT, seed=BOOT_SEED)
            m["macro_f1_ci95_participant_bootstrap"] = macro_f1_ci(y, pred, subjects)
            result[name] = m
        report["sets"][condition] = result
        pd.DataFrame({"Subject": subjects, "Recording": df["Recording"], "Epoch": df["Epoch"], "Stage": df["Stage"],
                      "V3": [STAGES[i] for i in y3], "V2": [STAGES[i] for i in y2]}).to_csv(
            out_dir / f"predictions_st_{condition}.csv", index=False)
    (out_dir / "st_external_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for condition, r in report["sets"].items():
        for name in ("temporal_v3", "temporal_v2_frozen"):
            m = r[name]
            print(f"{condition} {name}: acc={m['accuracy']:.4f} {m['accuracy_ci95_participant_bootstrap']} "
                  f"kappa={m['kappa']:.4f} macroF1={m['macro_f1']:.4f} {m['macro_f1_ci95_participant_bootstrap']} "
                  f"ECE={m['ece']:.4f}")
    return 0


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "download":
        sys.exit(download(Path(sys.argv[2])))
    if command == "extract":
        sys.exit(extract(Path(sys.argv[2]), Path(sys.argv[3])))
    if command == "evaluate":
        sys.exit(evaluate(Path(sys.argv[2])))
    raise SystemExit(__doc__)
