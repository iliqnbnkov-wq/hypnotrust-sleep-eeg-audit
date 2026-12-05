"""Reuse frozen staging only for verified development inputs and identical runtime."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .sleep import model_artifact_hashes, stage_versions
from .sleep_edf import approved_night, verified_file

STAGING_REVISION = "temporal-v2-studio/1"


def staging_signature(calibration=True) -> dict:
    return {"definitions": STAGING_REVISION, "artifacts": model_artifact_hashes(calibration=calibration),
            "runtime": {p: version(p) for p in ("scikit-learn", "mne", "scipy", "numpy", "pandas", "joblib")}}


def approved_path(registry, recording: dict) -> Path:
    night = approved_night(recording)
    if night is None:
        raise ValueError("outside_development")
    path = registry.raw_path(recording["id"])
    if verified_file([path], night.psg) is None:
        raise ValueError("checksum_mismatch")
    return path


def cached_stage_versions(registry, recording: dict, *, calibration=True, start=0.0, end=None,
                          review_fraction=0.20) -> dict:
    path = approved_path(registry, recording)
    end = float(recording["duration"]) if end is None else float(end)
    signature = staging_signature(calibration) | {
        "psg_sha256": recording["digest"], "start": float(start), "end": end,
        "review_fraction": float(review_fraction), "calibration": calibration,
    }
    key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    directory = registry.root / "staging-cache"
    if directory.is_symlink() or directory.resolve().parent != registry.root:
        raise ValueError("registry_storage")
    directory.mkdir(exist_ok=True)
    target = directory / (key + ".json")
    if target.is_file() and not target.is_symlink():
        try:
            cached = json.loads(target.read_text(encoding="utf-8"))
            if cached["signature"] == signature:
                return cached["variants"]
        except (ValueError, KeyError, TypeError):
            pass
    variants = stage_versions(path, recording["channels"], review_fraction, calibration=calibration,
                              start=float(start), end=end)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".part", delete=False) as pending:
            temporary = Path(pending.name)
            json.dump({"signature": signature, "variants": variants}, pending, allow_nan=False, separators=(",", ":"))
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return variants
