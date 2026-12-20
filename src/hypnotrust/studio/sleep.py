"""Adapter for the existing Temporal v2 model and source-specific stage summaries."""

from __future__ import annotations

from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path
import math
import warnings

import numpy as np

from core.release_integrity import BASELINE, CALIBRATOR, EXPECTED, FEATURES, MANIFEST_BLOB, MODEL, verified_bytes
from hypnotrust.constants import STAGE_ORDER
from .signal_io import annotated_epochs, open_edf, read_window
from .spectral import band_power, welch

EPOCH_S = 30
MODEL_RELEASE = "Temporal v2 Random Forest / v3"
# Read from the frozen Temporal v2 sklearn pickle metadata without unpickling.
MODEL_SKLEARN = "1.8.0"


def model_status(config=None) -> str:
    if config is None:
        from core.config import get_default_app_config
        config = get_default_app_config()
    if not (config.model_path.is_file() and config.features_path.is_file()):
        return "model_missing"
    if config.apply_calibration and (config.calibrator_path is None or not config.calibrator_path.is_file()):
        return "calibrator_missing"
    try:
        installed = version("scikit-learn")
    except PackageNotFoundError:
        return "model_dependency_missing"
    if installed != MODEL_SKLEARN:
        return "model_version_mismatch"
    return "model_available"


def inputs_supported(channels: list[dict]) -> bool:
    from core.loader import REQUIRED_CHANNELS, _find_best_channel_match
    available = [ch["label"] for ch in channels]
    resolved = [_find_best_channel_match(required, available) for required in REQUIRED_CHANNELS]
    if None in resolved or len(set(resolved)) != len(REQUIRED_CHANNELS):
        return False
    inputs = [ch for ch in channels if ch["label"] in resolved]
    return (
        len(inputs) == len(REQUIRED_CHANNELS)
        and len({ch["fs"] for ch in inputs}) == 1
        and all(ch["fs"] > 60 and ch["unit"].strip().replace("µ", "u").replace("μ", "u")
                in {"V", "mV", "uV", "nV"} for ch in inputs)
    )


def model_artifact_hashes(*, calibration=False) -> dict:
    from core.config import get_default_app_config

    config = get_default_app_config()
    paths = [(MODEL, config.model_path), (FEATURES, config.features_path)]
    if calibration:
        paths.append((CALIBRATOR, config.calibrator_path))
    artifacts = {}
    for identity, path in paths:
        if path is None:
            raise ValueError("calibrator_missing")
        verified_bytes(path, identity)
        artifacts[path.name] = EXPECTED[identity]
    return artifacts


STAGING_MODELS = ("v2", "t3")  # frozen Temporal V2; frozen Temporal V3 research model (hgb+hmm)


def stage_record(path: Path, channels: list[dict], review_fraction: float,
                 *, calibration: bool = False, model: str = "v2", reference: list[dict] | None = None,
                 lights: tuple[float, float] | None = None, keep_probabilities: bool = False) -> dict:
    """Stage one recording. ``reference`` (annotated epochs) lets V3 use the experiment's night crop;
    ``lights`` (lights-off, lights-on in seconds from the start) selects the label-free lights window instead.
    ``keep_probabilities`` keeps the per-epoch probability rows and their ``stage_order`` (display only;
    the stages are identical either way)."""
    if lights is not None and model != "t3":
        raise ValueError("lights_only_for_v3")
    if model not in STAGING_MODELS:
        raise ValueError("unknown_staging_model")
    if model == "t3" and calibration:
        raise ValueError("calibration_not_for_v3")  # the V3b calibrator was fitted on Temporal V2 outputs
    key = "t3" if model == "t3" else "v3b" if calibration else "v2"
    result = stage_versions(path, channels, review_fraction, calibration=calibration, temporal_v3=model == "t3",
                            v3_reference=None if lights is not None else reference, v3_lights=lights)[key]
    if not keep_probabilities:
        result.pop("probabilities")
        result.pop("stage_order")
    return result


def stage_versions(path: Path, channels: list[dict], review_fraction: float, *,
                   calibration: bool = True, start: float = 0, end: float | None = None,
                   temporal_v3: bool = False, v3_reference: list[dict] | None = None,
                   v3_lights: tuple[float, float] | None = None) -> dict:
    """Extract frozen features once, with separate raw and calibrated predictions.

    With ``temporal_v3`` the same features also feed the frozen Temporal V3 research
    model (variant ``t3``), HMM-decoded. When ``v3_reference`` (annotated epochs with
    scored sleep) is given, V3 sees only the experiment's night crop; otherwise it
    stages the whole recording and says so in ``v3_input``.
    """
    from .temporal_v3 import (
        CROP_RULE, LIGHTS_RULE, V3_RELEASE, WAKE_TRIM_EPOCHS, experiment_window, predict_v3, predict_v3_cropped,
        predict_v3_lights,
        v3_artifact_hashes, v3_status,
    )
    from core.config import get_default_app_config, get_default_pipeline_config
    from core.pipeline import run_full_pipeline
    from core.prediction import load_model, predict_stages_from_probabilities
    from core.review_queue import build_review_queue
    from core.uncertainty_adapter import compute_uncertainty_dataframe
    from hypnotrust.calibration import apply_calibrator
    from sklearn.exceptions import InconsistentVersionWarning
    import mne

    state = model_status(replace(get_default_app_config(), apply_calibration=calibration))
    if state != "model_available":
        raise ValueError(state)
    if temporal_v3 and (v3_state := v3_status()) != "model_available":
        raise ValueError(v3_state)
    if not inputs_supported(channels):
        raise ValueError("incompatible_model_channels")
    required = _required_labels(channels)
    config = get_default_pipeline_config()
    try:
        with mne.io.read_raw_edf(path, include=required, preload=False, verbose="ERROR") as raw:
            n_epochs = int(raw.n_times / raw.info["sfreq"] // EPOCH_S)
            if n_epochs <= 0:
                raise ValueError("short_window")
            if raw.n_times * len(required) > 30_000_000:
                raise ValueError("staging_size")
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array",
                                        category=DeprecationWarning, module=r"joblib\.numpy_pickle")
                warnings.filterwarnings("ignore", message="X has feature names, but RandomForestClassifier",
                                        category=UserWarning, module=r"sklearn\.utils\.validation")
                result = run_full_pipeline(raw, config=config, subject=0, recording=1)
                probabilities = {"v2": result.probabilities}
                if calibration:
                    probabilities["v3b"] = apply_calibrator(load_model(config.calibrator_path, calibration=True), result.probabilities)
    except InconsistentVersionWarning as error:
        raise ValueError("model_version_mismatch") from error
    epoch_start = np.arange(len(result.probabilities)) * EPOCH_S
    rows = {key: np.arange(len(epoch_start)) for key in probabilities}
    decoded, v3_input = {}, None
    if temporal_v3:
        # HMM decoding runs over the staged sequence before the requested window is
        # applied, like the frozen experiment; the window is applied afterwards.
        labels = _reference_labels(v3_reference, len(epoch_start))
        if v3_lights is not None:
            lit = predict_v3_lights(result.epochs_df, float(v3_lights[0]), float(v3_lights[1]), config.stage_order)
            probabilities["t3"], decoded["t3"], rows["t3"] = lit["probabilities"], lit["stages"], lit["rows"]
            first, stop = lit["window"]
            v3_input = {"mode": "lights_window", "rule": LIGHTS_RULE,
                        "lights_s": [float(v3_lights[0]), float(v3_lights[1])],
                        "window_s": [first * EPOCH_S, stop * EPOCH_S], "staged_epochs": len(lit["rows"]),
                        "excluded_unscored_epochs": 0, "not_staged_epochs": len(epoch_start) - len(lit["rows"]),
                        "validated": False}
        elif labels is not None and experiment_window(labels) is not None:
            cropped = predict_v3_cropped(result.epochs_df, labels, config.stage_order)
            probabilities["t3"], decoded["t3"], rows["t3"] = cropped["probabilities"], cropped["stages"], cropped["rows"]
            first, stop = cropped["window"]
            v3_input = {"mode": "experiment_crop", "rule": CROP_RULE, "wake_trim_epochs": WAKE_TRIM_EPOCHS,
                        "window_s": [first * EPOCH_S, stop * EPOCH_S], "staged_epochs": len(cropped["rows"]),
                        "excluded_unscored_epochs": cropped["excluded_unscored"],
                        "not_staged_epochs": len(epoch_start) - len(cropped["rows"])}
        else:
            probabilities["t3"], decoded["t3"] = predict_v3(result.epochs_df, config.stage_order)
            rows["t3"] = np.arange(len(epoch_start))
            v3_input = {"mode": "whole_record", "rule": "no reference hypnogram with scored sleep: whole record staged",
                        "window_s": [0, len(epoch_start) * EPOCH_S], "staged_epochs": len(epoch_start),
                        "excluded_unscored_epochs": 0, "not_staged_epochs": 0}

    in_window = (epoch_start >= start) & (epoch_start + EPOCH_S <= (float("inf") if end is None else end))
    if not in_window.any():
        raise ValueError("short_window")
    variants = {}
    for key, matrix in probabilities.items():
        use = in_window[rows[key]]
        timeline = epoch_start[rows[key]][use]
        matrix = matrix[use]
        if not len(timeline):
            raise ValueError("short_window")
        if key in decoded:
            predicted = [stage for stage, keep in zip(decoded[key], use) if keep]
        else:
            predicted = predict_stages_from_probabilities(matrix, config.stage_order)
        uncertainty = compute_uncertainty_dataframe(matrix, predicted, config)
        queue = build_review_queue(uncertainty, predicted, review_fraction)
        review = set(queue.review_table["epoch"].tolist())
        epochs = [
            {"start": int(time), "stage": row.predicted_stage, "confidence": float(row.confidence),
             "entropy": float(row.entropy), "margin": float(row.margin), "review": int(row.epoch) in review}
            for time, row in zip(timeline, uncertainty.itertuples(index=False))
        ]
        if key == "t3":
            identity = {"model": V3_RELEASE, "model_artifacts": v3_artifact_hashes(),
                        "artifact_verification": {"frozen_manifest": "experiments/v3_expanded_sleep_edf/"
                                                  "results_locked_test/FROZEN_MODEL.json",
                                                  "field": "model_sha256", "algorithm": "SHA-256"},
                        "research_only": True, "v3_input": v3_input,
                        "confidence_definition": "max temperature-scaled HGB probability per epoch, before HMM decoding"}
        else:
            identity = {"model": MODEL_RELEASE,
                        "artifact_verification": {"baseline": BASELINE, "manifest_blob": MANIFEST_BLOB,
                                                  "field": "canonical_git_blob_sha256", "algorithm": "SHA-256"},
                        "model_artifacts": model_artifact_hashes(calibration=key == "v3b")}
        variants[key] = {"source": "predicted", "calibrated": key == "v3b", **identity,
                         "input_channels": required, "epochs": epochs, "stage_order": list(config.stage_order),
                         "probabilities": matrix.tolist(), "review_fraction": review_fraction,
                         "policy": config.uncertainty_policy,
                         "review_cutoff": float(queue.confidence_threshold)}
    return variants


def uncertainty_events(result: dict) -> list[dict]:
    threshold = {"limit": result["review_cutoff"], "unit": "probability",
                 "policy": result["policy"], "fraction": result["review_fraction"]}
    return [
        {"channel": -1, "start": epoch["start"], "end": epoch["start"] + EPOCH_S,
         "method": "uncertain_prediction", "value": epoch["confidence"],
         "threshold": threshold, "severity": "review"}
        for epoch in result["epochs"] if epoch["review"]
    ]


def _reference_labels(reference: list[dict] | None, n_epochs: int) -> list[str] | None:
    """One reference stage per model epoch ("" where unscored), from annotated 30 s epochs."""
    if not reference:
        return None
    labels = [""] * n_epochs
    for epoch in reference:
        index = int(epoch["start"]) // EPOCH_S
        if 0 <= index < n_epochs and int(epoch["start"]) % EPOCH_S == 0 and epoch["stage"] in STAGE_ORDER:
            labels[index] = epoch["stage"]
    return labels


def _required_labels(channels: list[dict]) -> list[str]:
    from core.loader import REQUIRED_CHANNELS, _find_best_channel_match
    available = [ch["label"] for ch in channels]
    return [_find_best_channel_match(required, available) for required in REQUIRED_CHANNELS]


def recording_annotations(registry, recording: str, *, edf=None) -> dict:
    attachment = registry.latest_annotations(recording)
    if attachment:
        return {
            "source": "annotated",
            "epochs": attachment["epochs"],
            "provenance": {"origin": "annotations_companion", "revision": attachment["id"],
                           "sha256": attachment["digest"]},
        }
    if edf is None:
        edf = open_edf(registry.raw_path(recording))
    return {"source": "annotated", "epochs": annotated_epochs(edf),
            "provenance": {"origin": "annotations_embedded"}}


def stage_summary(epochs: list[dict]) -> tuple[list[dict], list[dict]]:
    available = {stage: sum(epoch["stage"] == stage for epoch in epochs) for stage in STAGE_ORDER}
    known = sum(available.values())
    durations = [
        {"stage": s, "epochs": n, "seconds": n * EPOCH_S, "percent": 100 * n / known if known else None}
        for s, n in available.items()
    ]
    durations.append({"stage": "Unknown", "epochs": len(epochs) - known,
                      "seconds": (len(epochs) - known) * EPOCH_S, "percent": None})
    transitions = {(a, b): 0 for a in STAGE_ORDER for b in STAGE_ORDER}
    for a, b in zip(epochs, epochs[1:]):
        pair = (a["stage"], b["stage"])
        if b["start"] - a["start"] == EPOCH_S and pair in transitions:
            transitions[pair] += 1
    return durations, [{"from": a, "to": b, "count": n} for (a, b), n in transitions.items()]


def boundaries(epochs: list[dict], k: int) -> list[dict]:
    """Stable N2↔N3 boundaries on contiguous labelled epochs, preserving unknown gaps."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("invalid_stability")
    series = []
    for _, block in groupby(enumerate(epochs), key=lambda pair: pair[1]["start"] - pair[0] * EPOCH_S):
        runs = [list(group) for _, group in groupby((epoch for _, epoch in block), key=lambda epoch: epoch["stage"])]
        for left, right in zip(runs, runs[1:]):
            a, b = left[-1]["stage"], right[0]["stage"]
            if {a, b} == {"N2", "N3"} and len(left) >= k and len(right) >= k:
                series.append({"start": right[0]["start"], "direction": f"{a}→{b}"})
    return series


def delta_trajectories(edf, channel: dict, epochs: list[dict], k: int,
                       half_window: int, direction: str | None = None) -> list[dict]:
    if not 15 <= half_window <= 120 or half_window % 5:
        raise ValueError("invalid_window")
    if channel["kind"] != "EEG" or not math.isfinite(channel["fs"]) or channel["fs"] <= 8:
        raise ValueError("invalid_sampling")
    rows = []
    for event in boundaries(epochs, k):
        b = event["start"]
        if direction and event["direction"] != direction:
            continue
        if b - half_window < 0 or b + half_window > edf.duration:
            continue
        window = read_window(edf, channel, b - half_window, half_window * 2)
        for start in range(0, half_window * 2 - 9, 5):
            samples = window.values[round(start * window.fs):round((start + 10) * window.fs)]
            if not np.isfinite(samples).all():
                continue
            f, psd = welch(samples, window.fs)
            rows.append(event | {"relative_s": start + 5 - half_window,
                                  "power": band_power(f, psd, 0.5, 4), "unit": window.unit})
    return rows
