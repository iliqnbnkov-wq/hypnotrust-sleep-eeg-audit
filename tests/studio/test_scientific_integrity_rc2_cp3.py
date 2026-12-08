"""Synthetic schema and prediction regression without model loading or fitting."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib

import numpy as np
import pandas as pd

from core import release_integrity as release
from core.config import load_feature_columns
from core.prediction import load_model, predict_probabilities, prepare_feature_frame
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
                with patch.dict(release.EXPECTED, {release.FEATURES: sha256(path.read_bytes()).hexdigest()}):
                    with self.assertRaisesRegex(ValueError, "schema"):
                        load_feature_columns(path)
                with self.assertRaises(ValueError):
                    prepare_feature_frame(pd.DataFrame(columns=altered), canonical)
                with self.assertRaises(ValueError):
                    prepare_feature_frame(self.frame, altered)

    def test_verified_synthetic_artifacts(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "synthetic.joblib"
            joblib.dump({"synthetic": True}, path)
            for identity in (release.MODEL, release.CALIBRATOR):
                with patch.dict(release.EXPECTED, {identity: sha256(path.read_bytes()).hexdigest()}):
                    self.assertEqual(load_model(path, calibration=identity == release.CALIBRATOR), {"synthetic": True})
                    with patch("core.prediction.joblib.load") as deserialize:
                        with self.assertRaisesRegex(ValueError, "SHA-256"):
                            load_model(path, calibration=identity != release.CALIBRATOR)
                        deserialize.assert_not_called()
            schema = Path(root) / "synthetic.json"
            schema.write_bytes(json.dumps(self.schema).encode())
            with patch.dict(release.EXPECTED, {release.FEATURES: sha256(schema.read_bytes()).hexdigest()}):
                self.assertEqual(load_feature_columns(schema), self.schema)
                schema.write_bytes(b"invalid JSON")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_feature_columns(schema)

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
