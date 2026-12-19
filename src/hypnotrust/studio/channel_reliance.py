"""Which input channels the frozen staging models rely on, measured by occlusion on one recording.

Research explanation only. For each channel group the models read (Fpz-Cz, Pz-Oz, EOG)
the group's 30 s features are replaced by their median over the same recording, the
temporal context is rebuilt, and the frozen model predicts again. The shift between the
original and the occluded probabilities (total variation distance, 0-1) and the epochs
whose stage changes show how much that prediction leaned on the channel.

No labels are used, nothing is fitted, and the frozen artifacts are only read after their
SHA-256 checks. It is not a clinical explanation and not a measure of accuracy.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable
import warnings

import numpy as np

RELIANCE_REVISION = "channel-reliance-occlusion/1"
EPOCH_S = 30.0
CHANNEL_GROUPS: dict[str, str] = {"Fpz-Cz": "Fpz-Cz_", "Pz-Oz": "Pz-Oz_", "EOG": "EOG_"}
METHOD = ("occlusion: one channel group's 30 s features set to their median over this recording, "
          "temporal context rebuilt, frozen model applied again; shift = total variation distance "
          "between probability vectors; stage change uses each model's own decoding")


def baseline_from_temporal(temporal_df):
    """The 13 per-epoch baseline features (the t0 columns) with their metadata, in epoch order."""
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS, METADATA_COLUMNS

    baseline = temporal_df.loc[:, list(METADATA_COLUMNS)].copy().reset_index(drop=True)
    for name in BASELINE_FEATURE_COLUMNS:
        baseline[name] = temporal_df[f"t0__{name}"].to_numpy()
    baseline["Epoch"] = np.arange(len(baseline))
    return baseline


def occlusion_reliance(temporal_df, predict: Callable) -> dict:
    """Occlude each channel group in turn; ``predict(temporal_df) -> (probabilities, stages)``."""
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS
    from hypnotrust.temporal import build_temporal_feature_dataframe

    baseline = baseline_from_temporal(temporal_df)
    reference_p, reference_s = predict(build_temporal_feature_dataframe(baseline))
    reference_p = np.asarray(reference_p, dtype=float)
    reference_s = np.asarray(reference_s, dtype=object)
    groups = {}
    for group, prefix in CHANNEL_GROUPS.items():
        columns = [name for name in BASELINE_FEATURE_COLUMNS if name.startswith(prefix)]
        occluded = baseline.copy()
        for name in columns:
            occluded[name] = float(np.median(baseline[name].to_numpy()))
        probabilities, stages = predict(build_temporal_feature_dataframe(occluded))
        shift = 0.5 * np.abs(np.asarray(probabilities, dtype=float) - reference_p).sum(axis=1)
        changed = np.asarray(stages, dtype=object) != reference_s
        groups[group] = {
            "features": columns,
            "mean_shift": round(float(shift.mean()), 6),
            "changed_fraction": round(float(changed.mean()), 6),
            "changed_epochs": int(changed.sum()),
            "shift": np.round(shift, 4).tolist(),
            "changed": changed.tolist(),
        }
    return {"epochs": int(len(reference_s)), "stages": reference_s.tolist(), "groups": groups}


def channel_reliance(path: Path, channels: list[dict]) -> dict:
    """Occlusion reliance of the frozen Temporal V2 and Temporal V3 models over the whole recording."""
    from core.config import get_default_pipeline_config
    from core.pipeline import run_full_pipeline
    from core.prediction import run_prediction
    from sklearn.exceptions import InconsistentVersionWarning
    import mne

    from .sleep import MODEL_RELEASE, _required_labels, inputs_supported, model_artifact_hashes
    from .temporal_v3 import V3_RELEASE, predict_v3, v3_artifact_hashes, v3_status

    if not inputs_supported(channels):
        raise ValueError("incompatible_model_channels")
    config = get_default_pipeline_config()
    required = _required_labels(channels)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array",
                                    category=DeprecationWarning, module=r"joblib\.numpy_pickle")
            warnings.filterwarnings("ignore", message="X has feature names, but RandomForestClassifier",
                                    category=UserWarning, module=r"sklearn\.utils\.validation")
            with mne.io.read_raw_edf(path, include=required, preload=False, verbose="ERROR") as raw:
                if raw.n_times * len(required) > 30_000_000:
                    raise ValueError("staging_size")
                features = run_full_pipeline(raw, config=config, subject=0, recording=1).epochs_df
            models = {"v2": {"model": MODEL_RELEASE, "artifacts": model_artifact_hashes(calibration=False),
                             **occlusion_reliance(features, lambda frame: run_prediction(frame, config))}}
            if v3_status() == "model_available":
                models["t3"] = {"model": V3_RELEASE, "artifacts": v3_artifact_hashes(), "research_only": True,
                                **occlusion_reliance(features,
                                                     lambda frame: predict_v3(frame, config.stage_order))}
    except InconsistentVersionWarning as error:
        raise ValueError("model_version_mismatch") from error
    return {"revision": RELIANCE_REVISION, "method": METHOD, "epoch_s": EPOCH_S,
            "scope": "whole recording", "input_channels": required, "models": models}


def cached_channel_reliance(registry, recording: dict) -> dict:
    """``channel_reliance`` for a verified Sleep-EDF night, cached in the registry by input and artifacts."""
    from importlib.metadata import version

    from .sleep import model_artifact_hashes
    from .staging_cache import approved_path
    from .temporal_v3 import v3_artifact_hashes

    path = approved_path(registry, recording)
    signature = {"revision": RELIANCE_REVISION, "psg_sha256": recording["digest"],
                 "artifacts": model_artifact_hashes(calibration=False) | v3_artifact_hashes(),
                 "runtime": {p: version(p) for p in ("scikit-learn", "mne", "scipy", "numpy", "pandas", "joblib")}}
    key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    directory = registry.root / "reliance-cache"
    if directory.is_symlink() or directory.resolve().parent != registry.root:
        raise ValueError("registry_storage")
    directory.mkdir(exist_ok=True)
    target = directory / (key + ".json")
    if target.is_file() and not target.is_symlink():
        try:
            cached = json.loads(target.read_text(encoding="utf-8"))
            if cached["signature"] == signature:
                return cached["result"]
        except (ValueError, KeyError, TypeError):
            pass
    result = channel_reliance(path, recording["channels"])
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".part", delete=False) as pending:
            temporary = Path(pending.name)
            json.dump({"signature": signature, "result": result}, pending, allow_nan=False, separators=(",", ":"))
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return result


def cached_reliance_if_present(registry, recording: dict) -> dict | None:
    """The cached result for this recording, without computing anything."""
    directory = registry.root / "reliance-cache"
    if not directory.is_dir():
        return None
    for target in directory.glob("*.json"):
        try:
            cached = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if cached.get("signature", {}).get("psg_sha256") == recording["digest"] and \
                cached["signature"].get("revision") == RELIANCE_REVISION:
            return cached["result"]
    return None
