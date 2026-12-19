"""Occlusion reliance of the frozen staging models (synthetic features only; models are only read)."""

import numpy as np
import pandas as pd
import pytest

from hypnotrust.constants import BASELINE_FEATURE_COLUMNS
from hypnotrust.studio.channel_reliance import CHANNEL_GROUPS, baseline_from_temporal, occlusion_reliance
from hypnotrust.temporal import build_temporal_feature_dataframe


def _temporal(n=40, seed=0):
    rng = np.random.default_rng(seed)
    baseline = pd.DataFrame({"Subject": 0, "Recording": 1, "Epoch": np.arange(n), "Stage": "Wake"})
    for name in BASELINE_FEATURE_COLUMNS:
        baseline[name] = rng.random(n) + (2.0 if name.startswith("Fpz-Cz_") else 0.0) * (np.arange(n) % 2)
    return build_temporal_feature_dataframe(baseline)


def test_groups_cover_every_model_feature_once():
    covered = [name for prefix in CHANNEL_GROUPS.values() for name in BASELINE_FEATURE_COLUMNS if name.startswith(prefix)]
    assert sorted(covered) == sorted(BASELINE_FEATURE_COLUMNS)


def test_rebuilt_temporal_context_equals_the_original():
    temporal = _temporal()
    rebuilt = build_temporal_feature_dataframe(baseline_from_temporal(temporal))
    pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), temporal.reset_index(drop=True), check_dtype=False)


def test_a_model_that_reads_one_channel_relies_only_on_it():
    def predict(frame):
        # A toy model that only reads the Fpz-Cz delta feature of the current epoch.
        p = 1 / (1 + np.exp(-4 * (frame["t0__Fpz-Cz_Delta"].to_numpy() - 1.5)))
        probabilities = np.column_stack([p, 1 - p])
        return probabilities, np.where(p > 0.5, "N3", "Wake")

    result = occlusion_reliance(_temporal(), predict)
    assert result["epochs"] == 40
    assert result["groups"]["Fpz-Cz"]["mean_shift"] > 0.3 and result["groups"]["Fpz-Cz"]["changed_epochs"] > 0
    for group in ("Pz-Oz", "EOG"):
        assert result["groups"][group]["mean_shift"] == 0 and result["groups"][group]["changed_epochs"] == 0
        assert len(result["groups"][group]["shift"]) == 40


@pytest.mark.parametrize("model", ["v2", "t3"])
def test_frozen_models_run_read_only(model):
    from core.config import get_default_pipeline_config
    from core.prediction import run_prediction
    from hypnotrust.studio.temporal_v3 import predict_v3, v3_status

    config = get_default_pipeline_config()
    if model == "t3":
        if v3_status() != "model_available":
            pytest.skip("frozen V3 artifact not present")
        predict = lambda frame: predict_v3(frame, config.stage_order)  # noqa: E731
    else:
        if not config.model_path.exists():
            pytest.skip("frozen V2 artifact not present")
        predict = lambda frame: run_prediction(frame, config)  # noqa: E731
    temporal = _temporal()
    first = occlusion_reliance(temporal, predict)
    again = occlusion_reliance(temporal, predict)
    assert first == again
    for group in first["groups"].values():
        assert 0 <= group["mean_shift"] <= 1 and 0 <= group["changed_fraction"] <= 1
