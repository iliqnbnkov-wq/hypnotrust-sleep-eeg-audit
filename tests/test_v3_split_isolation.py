"""Temporal V3: no locked-test participant can reach development extraction, training or calibration."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "v3_expanded"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_locked_split_unchanged_and_roles_disjoint():
    extract = _load("extract_features")
    split = extract.load_split()  # raises if the file's SHA-256 changed
    roles = {k: set(v) for k, v in split["roles"].items()}
    assert not roles["locked_test"] & roles["development"]
    assert not roles["locked_test"] & roles["secondary_external"]
    assert not roles["development"] & roles["secondary_external"]
    assert len(roles["locked_test"]) == 12


def test_development_recordings_exclude_locked_test_participants():
    extract = _load("extract_features")
    split = extract.load_split()
    dev = set(split["roles"]["development"]) - extract.HOLDOUT_ONLY
    recs = extract.recordings_for(split, dev)
    assert recs
    assert not {r[0] for r in recs} & set(split["roles"]["locked_test"])
    assert all(r[2].startswith(r[0]) and r[3].startswith(r[0]) for r in recs)


def test_locked_test_extraction_requires_final_flag(tmp_path):
    result = subprocess.run(
        [sys.executable, "-P", "-E", str(SCRIPTS / "extract_features.py"), str(tmp_path), str(tmp_path), "--role", "locked_test"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "final evaluation only" in (result.stderr + result.stdout)
    assert not list(tmp_path.iterdir())


def test_viterbi_respects_transitions():
    import numpy as np

    lib = _load("v3lib")
    prior = np.full(5, 0.2)
    trans = np.full((5, 5), 1e-6)
    np.fill_diagonal(trans, 1.0)
    trans /= trans.sum(1, keepdims=True)
    proba = np.tile([0.1, 0.1, 0.6, 0.1, 0.1], (5, 1))
    proba[2] = [0.1, 0.5, 0.2, 0.1, 0.1]  # isolated N1 blip is smoothed away
    assert lib.viterbi_decode(proba, prior, trans).tolist() == [2] * 5


def test_raw_locked_test_extraction_requires_final_flag(tmp_path):
    result = subprocess.run(
        [sys.executable, "-P", "-E", str(SCRIPTS / "extract_raw_epochs.py"), str(tmp_path), str(tmp_path), "--role", "locked_test"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "final evaluation only" in (result.stderr + result.stdout)
    assert not list(tmp_path.iterdir())