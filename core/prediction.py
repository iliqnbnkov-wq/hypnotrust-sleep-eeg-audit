from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from core.release_integrity import CALIBRATOR, MODEL, verified_bytes
from core.types import PipelineConfig
from hypnotrust.constants import METADATA_COLUMNS
from hypnotrust.temporal import TEMPORAL_FEATURE_COLUMNS
from hypnotrust.uncertainty import validate_probability_matrix


def load_model(model_path: str | Path, *, calibration: bool = False) -> Any:
    """
    Load a locked model artifact from disk.

    The app must only load existing artifacts.
    It must not train, tune, or overwrite models.
    """

    path = Path(model_path)

    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    payload = verified_bytes(path, CALIBRATOR if calibration else MODEL)
    return joblib.load(BytesIO(payload))


def _get_model_classes(model: Any) -> list[str]:
    """
    Extract class labels from a fitted sklearn model or sklearn Pipeline.

    RandomForestClassifier exposes classes_ directly.
    A sklearn Pipeline usually exposes classes_ on the final step.
    """

    if hasattr(model, "classes_"):
        return [str(x) for x in model.classes_]

    if hasattr(model, "named_steps"):
        steps = list(model.named_steps.values())

        if steps:
            final_step = steps[-1]

            if hasattr(final_step, "classes_"):
                return [str(x) for x in final_step.classes_]

    raise ValueError(
        "Could not find model classes_. "
        "The model must expose class order for safe probability alignment."
    )


def prepare_feature_frame(
    feature_df: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Accept model inputs or the full temporal extractor output with metadata."""
    if tuple(feature_columns) != TEMPORAL_FEATURE_COLUMNS:
        raise ValueError("Configured features must match the ordered Temporal V2 schema.")
    columns = tuple(feature_df.columns)
    if columns not in (TEMPORAL_FEATURE_COLUMNS, METADATA_COLUMNS + TEMPORAL_FEATURE_COLUMNS):
        raise ValueError("Feature frame must match the ordered Temporal V2 schema.")
    ordered = feature_df.loc[:, list(TEMPORAL_FEATURE_COLUMNS)].copy()

    if ordered.isna().any().any():
        nan_columns = ordered.columns[ordered.isna().any()].tolist()
        raise ValueError(
            "Feature DataFrame contains NaN values in required columns: "
            f"{nan_columns[:20]}"
            + ("..." if len(nan_columns) > 20 else "")
        )

    return ordered


def _reorder_probabilities_to_stage_order(
    probabilities: np.ndarray,
    model_classes: list[str],
    stage_order: tuple[str, ...],
) -> np.ndarray:
    """
    Reorder predict_proba columns to match PipelineConfig.stage_order.

    sklearn returns probabilities in model.classes_ order.
    The app uses stage_order consistently for plotting and exports.
    """

    model_class_set = set(model_classes)
    stage_set = set(stage_order)

    if model_class_set != stage_set or len(model_classes) != len(model_class_set) or len(stage_order) != len(stage_set):
        raise ValueError(
            "Model classes do not match configured stage_order. "
            f"model_classes={model_classes}, stage_order={stage_order}"
        )

    class_to_index = {stage: index for index, stage in enumerate(model_classes)}
    reorder_indices = [class_to_index[stage] for stage in stage_order]

    return probabilities[:, reorder_indices]


def _validated_stage_order(stage_order: Sequence[str] | np.ndarray) -> tuple[str, ...]:
    if (not isinstance(stage_order, (Sequence, np.ndarray)) or isinstance(stage_order, (str, bytes))
            or isinstance(stage_order, np.ndarray) and stage_order.ndim != 1):
        raise ValueError("stage_order must be a one-dimensional sequence of class labels.")
    labels = tuple(stage_order)
    if len(labels) < 2 or any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("stage_order must contain at least two nonempty class labels.")
    if len(set(labels)) != len(labels):
        raise ValueError("stage_order class labels must be unique.")
    return labels


def predict_probabilities(
    model: Any,
    feature_df: pd.DataFrame,
    config: PipelineConfig,
) -> np.ndarray:
    """
    Run model.predict_proba on a validated feature DataFrame.

    Returns probabilities in config.stage_order column order.
    """

    if not hasattr(model, "predict_proba"):
        raise ValueError("Loaded model does not support predict_proba().")
    stage_order = _validated_stage_order(config.stage_order)

    model_input = prepare_feature_frame(
        feature_df=feature_df,
        feature_columns=config.feature_columns,
    )

    if hasattr(model, "feature_names_in_") and tuple(model.feature_names_in_) != TEMPORAL_FEATURE_COLUMNS:
        raise ValueError("Model feature names must match the ordered Temporal V2 schema.")
    if getattr(model, "n_features_in_", len(TEMPORAL_FEATURE_COLUMNS)) != len(TEMPORAL_FEATURE_COLUMNS):
        raise ValueError("Model feature count must match the Temporal V2 schema.")
    model_classes = _get_model_classes(model)
    probabilities = validate_probability_matrix(
        model.predict_proba(model_input), expected_rows=len(model_input), expected_classes=len(model_classes),
    )

    return _reorder_probabilities_to_stage_order(
        probabilities=probabilities,
        model_classes=model_classes,
        stage_order=stage_order,
    )

def predict_stages_from_probabilities(
    probabilities: np.ndarray,
    stage_order: Sequence[str] | np.ndarray,
) -> list[str]:
    """
    Convert probability matrix to predicted sleep stage labels.
    """

    stage_order = _validated_stage_order(stage_order)
    probabilities = validate_probability_matrix(probabilities, expected_classes=len(stage_order))

    predicted_indices = np.argmax(probabilities, axis=1)

    return [stage_order[index] for index in predicted_indices]


def run_prediction(
    feature_df: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[np.ndarray, list[str]]:
    """
    Load the configured model and return probabilities plus predicted stages.

    This is the main prediction entry point used by core.pipeline.
    """

    model = load_model(config.model_path)

    probabilities = predict_probabilities(
        model=model,
        feature_df=feature_df,
        config=config,
    )

    predicted_stages = predict_stages_from_probabilities(
        probabilities=probabilities,
        stage_order=config.stage_order,
    )

    return probabilities, predicted_stages
