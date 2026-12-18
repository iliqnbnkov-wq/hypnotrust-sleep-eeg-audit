"""Window rules of the amendment-2 analysis script (synthetic data only; the analysis itself is not run here)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v3_expanded"))
from cv_lights_window import experiment_window, lights_window, window_features  # noqa: E402


def test_experiment_window_matches_the_v3_rule():
    stages = np.array(["Wake"] * 100 + ["N2"] * 10 + ["Wake"] * 100, dtype=object)
    assert experiment_window(stages) == (40, 170)


def test_lights_window_starts_at_lights_off_and_is_clipped_to_the_record():
    assert lights_window(100.0, 1.0, 1000) == (100, 220)
    assert lights_window(100.5, 1.0, 1000) == (101, 220)
    assert lights_window(900.0, 9.0, 1000) == (900, 1000)
    with pytest.raises(ValueError):
        lights_window(1000.0, 1.0, 1000)


def test_window_features_rebuild_context_and_drop_unscored():
    from hypnotrust.constants import BASELINE_FEATURE_COLUMNS, METADATA_COLUMNS

    n = 12
    rng = np.random.default_rng(0)
    # Same column order as baseline_full_development.parquet: metadata, then features.
    frame = pd.DataFrame({"Subject": 0, "Recording": 1, "Epoch": np.arange(n),
                          "Stage": ["Wake"] * 4 + ["N2", "", "N3"] + ["Wake"] * 5})
    for c in BASELINE_FEATURE_COLUMNS:
        frame[c] = rng.normal(size=n)
    assert list(frame.columns[:len(METADATA_COLUMNS)]) == list(METADATA_COLUMNS)
    frame["Participant"], frame["Night"] = "SC400", 1
    out = window_features(frame, 3, 9)
    assert out["Epoch"].tolist() == [3, 4, 6, 7, 8]
    assert set(out["Subject"]) == {"SC400"} and set(out["Recording"]) == {1}
    first = BASELINE_FEATURE_COLUMNS[0]
    assert out[f"t0__{first}"].tolist() == pytest.approx(frame[first].iloc[[3, 4, 6, 7, 8]].tolist())
    assert out[f"t-2__{first}"].iloc[0] == pytest.approx(frame[first].iloc[3])  # context edge-padded inside the window
