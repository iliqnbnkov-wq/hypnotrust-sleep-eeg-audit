"""Fail when requirements.txt and requirements-studio.txt pin different versions.

The frozen Temporal V2, calibrator V3b and Temporal V3 artifacts were written by scikit-learn 1.8.0
and refuse to load under another version, so both files must agree with that pin.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN_SKLEARN = "1.8.0"


def pins(path: Path) -> dict[str, str]:
    found = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)==([^\s;#]+)\s*(?:#.*)?", line)
        if match:
            found[match[1].lower().replace("_", "-")] = match[2]
    return found


def problems() -> list[str]:
    full, studio = pins(REPO / "requirements.txt"), pins(REPO / "requirements-studio.txt")
    issues = [f"{name}: requirements.txt {full.get(name)} vs requirements-studio.txt {version}"
              for name, version in studio.items() if full.get(name) != version]
    for label, table in (("requirements.txt", full), ("requirements-studio.txt", studio)):
        if table.get("scikit-learn") != FROZEN_SKLEARN:
            issues.append(f"{label}: scikit-learn must be {FROZEN_SKLEARN} for the frozen models")
    return issues


if __name__ == "__main__":
    found = problems()
    for issue in found:
        print(issue)
    sys.exit(1 if found else 0)
