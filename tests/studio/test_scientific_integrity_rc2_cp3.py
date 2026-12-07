"""Synthetic schema and prediction regression without model loading or fitting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from core.config import load_feature_columns
from core.prediction import predict_probabilities, prepare_feature_frame
from hypnotrust.constants import METADATA_COLUMNS
from hypnotrust.temporal import TEMPORAL_FEATURE_COLUMNS


class TemporalSchema(unittest.TestCase):
    def setUp(self):
        self.schema = TEMPORAL_FEATURE_COLUMNS
        self.frame = pd.DataFrame([range(65)], columns=self.schema)
        self.config = SimpleNamespace(feature_columns=self.schema, stage_order=("Wake", "REM"))

    def test_metadata_and_frame_reject_schema_drift(self):
        canonical = self.schema
        for altered in (canonical[::-1], canonical[:-1], canonical + ("extra",),
                        canonical[:-1] + (canonical[0],), canonical[:-1] + ("different",)):
            with self.subTest(altered=altered), TemporaryDirectory() as root:
                path = Path(root) / "synthetic.json"
                path.write_text(json.dumps(list(altered)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_feature_columns(path)
                with self.assertRaises(ValueError):
                    prepare_feature_frame(pd.DataFrame(columns=altered), canonical)
                with self.assertRaises(ValueError):
                    prepare_feature_frame(self.frame, altered)

    def test_valid_predictions_preserve_order_and_values(self):
        def predict(frame):
            pd.testing.assert_frame_equal(frame, self.frame)
            return np.array([[0.25, 0.75]])
        model = SimpleNamespace(classes_=("REM", "Wake"), predict_proba=predict,
                                feature_names_in_=self.schema, n_features_in_=65)
        metadata = pd.DataFrame([[0, 1, 0, "Wake"]], columns=METADATA_COLUMNS)
        for frame in (self.frame, pd.concat([metadata, self.frame], axis=1)):
            np.testing.assert_array_equal(predict_probabilities(model, frame, self.config), [[0.75, 0.25]])
        model.feature_names_in_ = self.schema[::-1]
        with self.assertRaises(ValueError):
            predict_probabilities(model, self.frame, self.config)


if __name__ == "__main__":
    unittest.main()
