"""Both requirement files install the scikit-learn version the frozen models were written with."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_requirements.py"


def test_requirement_files_agree():
    spec = importlib.util.spec_from_file_location("check_requirements", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.problems() == []


def test_frozen_pin_matches_the_v3_adapter():
    import sys

    sys.path.insert(0, str(SCRIPT.parents[1] / "src"))
    from hypnotrust.studio.temporal_v3 import V3_SKLEARN

    spec = importlib.util.spec_from_file_location("check_requirements", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.FROZEN_SKLEARN == V3_SKLEARN
