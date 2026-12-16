"""Approved RC.1 SHA-256 values for canonical Git blob contents."""
from hashlib import sha256
from pathlib import Path

BASELINE = "219929ec16d50331c13ff30e2043043fb6d6e5b6"
MANIFEST_BLOB = "fdcf23483babc322793e77af0566dfde07de6aa8"
MODEL = "results/temporal_v2/sleep_stage_random_forest_temporal_v2.joblib"
CALIBRATOR = "results/calibration_v3b/calibrator_v3b.joblib"
FEATURES = "results/temporal_v2/sleep_stage_temporal_v2_features.json"
EXPECTED = {
    MODEL: "e9f22f087743cbd32b50a73d7368493c9c003fa90364d442526a7b13eae5dcb9",
    CALIBRATOR: "4ee699530afe403c12dfea723ca4edc53fe5233a65a216b814c224ae40d4f484",
    FEATURES: "2144ca82b12384ba5c28cd25148232db7ff957dbb8025b6e081067053a67a9ed",
}


def verified_bytes(path: Path, identity: str) -> bytes:
    """Return exactly the bytes verified for the caller's expected artifact."""
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != EXPECTED[identity]:
        raise ValueError(f"Release SHA-256 mismatch for {identity}")
    return payload
