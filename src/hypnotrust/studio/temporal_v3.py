"""Read-only adapter for the frozen Temporal V3 research model (hgb+hmm).

Temporal V3 is a research result, not a clinically validated model. It was frozen
on 2026-12-16 (FROZEN_MODEL.json) and scored once on the locked test; this module
only loads that frozen artifact after a SHA-256 check and applies it. It never fits,
tunes, recalibrates or re-evaluates anything.

Inference repeats the experiment's own steps (scripts/v3_expanded/freeze_and_evaluate.py):
HistGradientBoosting probabilities on the 65 Temporal V2 features, the frozen
temperature, then Viterbi decoding over the whole recording with the frozen
stage prior and transition matrix.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import warnings

import numpy as np

REPO = Path(__file__).resolve().parents[3]
V3_MODEL_PATH = REPO / "results" / "temporal_v3" / "temporal_v3_hgb_hmm.joblib"
V3_MODEL_SHA256 = "a8a57def990f7a2abbd4dc6f41ca73fd04c0f569b89d190514b1416343796484"
V3_RESULTS = REPO / "experiments" / "v3_expanded_sleep_edf" / "results_locked_test"
V3_FROZEN_MANIFEST = V3_RESULTS / "FROZEN_MODEL.json"
V3_LOCKED_REPORT = V3_RESULTS / "locked_test_report.json"
V3_STAGES = ("Wake", "N1", "N2", "N3", "REM")
V3_RELEASE = "Temporal V3 · hgb+hmm (research)"
V3_SKLEARN = "1.8.0"

# One-shot locked-test result (12 participants, 27 221 epochs), copied from
# locked_test_report.json; tests check these values against that file.
V3_LOCKED_TEST = {
    "accuracy": 0.7593, "accuracy_ci95": (0.7154, 0.8010), "kappa": 0.6754,
    "kappa_ci95": (0.6134, 0.7340), "macro_f1": 0.7171, "participants": 12, "epochs": 27221,
    "v2_accuracy": 0.5933, "v2_kappa": 0.4537,
}


def v3_status() -> str:
    from importlib.metadata import PackageNotFoundError, version

    if not V3_MODEL_PATH.is_file():
        return "model_missing"
    try:
        if version("scikit-learn") != V3_SKLEARN:
            return "model_version_mismatch"
    except PackageNotFoundError:
        return "model_dependency_missing"
    return "model_available"


def v3_artifact_hashes() -> dict:
    _verified_payload()
    return {V3_MODEL_PATH.name: V3_MODEL_SHA256}


def v3_training_participants() -> tuple[str, ...]:
    return tuple(json.loads(V3_FROZEN_MANIFEST.read_text(encoding="utf-8"))["trained_on"])


def is_v3_prediction(series: dict) -> bool:
    """True when a saved prediction series (or its provenance) came from Temporal V3."""
    provenance = series.get("provenance") or {}
    return V3_RELEASE in (series.get("model"), provenance.get("model"))


def _verified_payload() -> bytes:
    payload = V3_MODEL_PATH.read_bytes()
    if sha256(payload).hexdigest() != V3_MODEL_SHA256:
        raise ValueError("Release SHA-256 mismatch for Temporal V3")
    return payload


@lru_cache(maxsize=1)
def load_v3_bundle() -> dict:
    """Load the frozen bundle only after its SHA-256 matches FROZEN_MODEL.json."""
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning

    payload = _verified_payload()
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array",
                                category=DeprecationWarning, module=r"joblib\.numpy_pickle")
        try:
            bundle = joblib.load(BytesIO(payload))
        except InconsistentVersionWarning as error:
            raise ValueError("model_version_mismatch") from error
    if bundle.get("name") != "hgb+hmm" or tuple(bundle.get("stages", ())) != V3_STAGES:
        raise ValueError("Unexpected Temporal V3 bundle")
    return bundle


def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(proba, 1e-9, None)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def viterbi_decode(proba: np.ndarray, prior: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Same hybrid HMM decoding as scripts/v3_expanded/v3lib.py (prior only for the first state)."""
    log_e = np.log(np.clip(proba, 1e-9, None))
    log_t = np.log(trans)
    n = len(proba)
    score = np.log(prior) + log_e[0]
    back = np.zeros((n, 5), dtype=np.int64)
    for t in range(1, n):
        cand = score[:, None] + log_t
        back[t] = cand.argmax(0)
        score = cand.max(0) + log_e[t]
    path = np.empty(n, dtype=np.int64)
    path[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


# Night cropping of the V3 experiment (scripts/v3_expanded/extract_features.py):
# keep 30 minutes of wake before the first and after the last scored sleep epoch;
# epochs without a recognised stage are dropped after the temporal context is built.
WAKE_TRIM_EPOCHS = 60
SLEEP_LABELS = ("N1", "N2", "N3", "REM")
CROP_RULE = ("experiment night crop: reference hypnogram, first/last N1-REM epoch ± 60 epochs (30 min); "
             "unscored epochs dropped after temporal context")


def experiment_window(labels) -> tuple[int, int] | None:
    """The experiment's window [start, stop) over epoch indices, or None without scored sleep."""
    labels = np.array([label if label is not None else "" for label in labels], dtype=object)
    sleep_idx = np.flatnonzero(np.isin(labels, SLEEP_LABELS))
    if not len(sleep_idx):
        return None
    return int(max(0, sleep_idx[0] - WAKE_TRIM_EPOCHS)), int(min(len(labels), sleep_idx[-1] + WAKE_TRIM_EPOCHS + 1))


def predict_v3_cropped(temporal_df, labels, stage_order) -> dict:
    """Stage only the experiment's window, rebuilding temporal context inside it as the experiment did.

    ``temporal_df`` is the whole-record Temporal V2 feature table (one row per epoch,
    in order); ``labels`` holds one reference stage per epoch ("" or None if unscored).
    Returns the absolute epoch rows that were staged, their probabilities and stages.
    """
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS, METADATA_COLUMNS
    from hypnotrust.temporal import build_temporal_feature_dataframe

    n = len(temporal_df)
    labels = [(labels[i] if i < len(labels) and labels[i] in V3_STAGES else "") for i in range(n)]
    window = experiment_window(labels)
    if window is None:
        raise ValueError("v3_no_reference_sleep")
    start, stop = window
    scored = np.array([labels[i] != "" for i in range(start, stop)])
    return _predict_window(temporal_df, start, stop, scored, stage_order)


def _predict_window(temporal_df, start: int, stop: int, keep, stage_order) -> dict:
    """Rebuild temporal context inside [start, stop), keep the ``keep`` rows, then predict and HMM-decode."""
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS, METADATA_COLUMNS
    from hypnotrust.temporal import build_temporal_feature_dataframe

    baseline = temporal_df.loc[:, list(METADATA_COLUMNS)].copy()
    for name in BASELINE_FEATURE_COLUMNS:
        baseline[name] = temporal_df[f"t0__{name}"].to_numpy()
    part = baseline.iloc[start:stop].reset_index(drop=True)
    part["Epoch"] = np.arange(start, stop)
    temporal = build_temporal_feature_dataframe(part)
    temporal = temporal[keep].reset_index(drop=True)
    proba, stages = predict_v3(temporal, stage_order)
    rows = np.arange(start, stop)[keep]
    return {"rows": rows, "probabilities": proba, "stages": stages, "window": (start, stop),
            "excluded_unscored": int((~keep).sum())}


# Label-free alternative: the laboratory's lights-off and lights-on times (the AASM
# "time in bed"). NOT the input V3 was tested with: research comparison only, see
# experiments/v3_expanded_sleep_edf/PROTOCOL_AMENDMENT_2.md.
LIGHTS_RULE = ("lights window: epochs from lights-off to lights-on (laboratory log), no hypnogram used; "
               "not the input V3 was tested with")


def lights_window(lights_off_s: float, lights_on_s: float, n_epochs: int, epoch_s: float = 30.0) -> tuple[int, int]:
    """Epochs [start, stop) whose 30 s span lies inside lights-off..lights-on (seconds from recording start)."""
    if not (0 <= lights_off_s < lights_on_s):
        raise ValueError("v3_lights_invalid")
    start = int(np.ceil(lights_off_s / epoch_s - 1e-9))
    stop = min(n_epochs, int(np.floor(lights_on_s / epoch_s + 1e-9)))
    if stop - start < 2:
        raise ValueError("v3_lights_invalid")
    return start, stop


def edf_start_clock(path) -> "datetime.time | None":
    """Recording start clock time from the EDF header (bytes 176-184, hh.mm.ss), or None if unreadable."""
    import datetime

    try:
        with open(path, "rb") as handle:
            text = handle.read(184)[176:184].decode("ascii")
        hour, minute, second = (int(x) for x in text.split("."))
        return datetime.time(hour, minute, second)
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def lights_offsets(start, lights_off, lights_on) -> tuple[float, float]:
    """Seconds from the recording start to lights-off and lights-on clock times (next occurrence, in order)."""
    def seconds(clock) -> float:
        return float((clock.hour * 3600 + clock.minute * 60 + clock.second)
                     - (start.hour * 3600 + start.minute * 60 + start.second)) % 86400.0
    off = seconds(lights_off)
    on = seconds(lights_on)
    if on <= off:
        on += 86400.0
    return off, on


def predict_v3_lights(temporal_df, lights_off_s: float, lights_on_s: float, stage_order) -> dict:
    """Stage only the lights-off..lights-on window, rebuilding temporal context inside it."""
    start, stop = lights_window(lights_off_s, lights_on_s, len(temporal_df))
    return _predict_window(temporal_df, start, stop, np.ones(stop - start, dtype=bool), stage_order)


def predict_v3(feature_df, stage_order) -> tuple[np.ndarray, list[str]]:
    """Probabilities (columns in ``stage_order``) and HMM-decoded stages for one recording."""
    from hypnotrust.temporal import TEMPORAL_FEATURE_COLUMNS

    bundle = load_v3_bundle()
    columns = list(bundle["columns"])
    if tuple(columns) != TEMPORAL_FEATURE_COLUMNS:
        raise ValueError("Temporal V3 feature schema differs from the Temporal V2 schema.")
    frame = feature_df.loc[:, columns]
    if frame.isna().any().any():
        raise ValueError("Feature DataFrame contains NaN values in required columns.")
    if set(stage_order) != set(V3_STAGES):
        raise ValueError("stage_order does not match the Temporal V3 classes.")
    proba = apply_temperature(bundle["model"].predict_proba(frame), bundle["temperature"])
    path = viterbi_decode(proba, bundle["prior"], bundle["trans"]) if bundle["use_hmm"] else proba.argmax(1)
    order = [V3_STAGES.index(stage) for stage in stage_order]
    return proba[:, order], [V3_STAGES[i] for i in path]
