"""Download the public Sleep-EDF Expanded sleep-cassette files listed in LOCKED_SPLIT.json.

Files come from PhysioNet's open-data mirror (physionet.org redirects there) and
are fetched in parallel with curl (resumable, with retries). Every file is
verified against the SHA-1 recorded in the locked split before the split commit
was made. Nothing is opened or parsed here.

Usage: python -I download_cassette.py <data_dir> [workers]
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/sleep-cassette/"
SPLIT = Path(__file__).resolve().parents[2] / "experiments" / "v3_expanded_sleep_edf" / "LOCKED_SPLIT.json"


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(data_dir: Path, name: str, expected: str) -> tuple[str, bool, str]:
    target = data_dir / name
    if target.exists() and sha1(target) == expected:
        return name, True, "cached"
    part = data_dir / (name + ".part")
    for attempt in range(5):
        subprocess.run(
            ["curl.exe", "-L", "-s", "-S", "-C", "-", "--retry", "5", "--retry-delay", "3",
             "--speed-limit", "1000", "--speed-time", "60", "-o", str(part), BASE_URL + name],
            check=False,
        )
        if part.exists():
            digest = sha1(part)
            if digest == expected:
                part.replace(target)
                return name, True, f"ok after {attempt + 1} attempt(s)"
    if part.exists() and part.stat().st_size and sha1(part) != expected:
        part.unlink()
    return name, False, "sha1 mismatch or download failure"


def main(data_dir: Path, workers: int) -> int:
    data_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    files = split["files"]
    # Development files first so cross-validation can start; the locked test comes last.
    rank = {p: i for i, role in enumerate(("development", "secondary_external", "locked_test")) for p in split["roles"][role]}
    order = sorted(files.items(), key=lambda kv: (rank.get(f"SC4{kv[1]['subject']:02d}", 9), kv[0]))
    failures, done = [], 0
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(fetch, data_dir, n, m["sha1"]) for n, m in order]
        for fut in as_completed(futures):
            name, ok, msg = fut.result()
            done += 1
            print(f"[{done}/{len(files)}] {'ok ' if ok else 'FAIL'} {name} {msg}", flush=True)
            if not ok:
                failures.append(name)
    print(f"done: {len(files) - len(failures)}/{len(files)} verified; failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8))
