"""Standalone Streamlit entrypoint for the HypnoTrust Biomedical Workstation UX."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from hypnotrust.studio.ux.app import main

main()
