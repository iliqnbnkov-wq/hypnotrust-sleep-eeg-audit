"""Offline inventory and import with a separate, explicit download command."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .development import batch_analyze, import_development, inventory
from .registry import Registry, default_root
from .sleep_edf import default_cache, default_source, download_development


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "import", "download", "quality", "staging"))
    parser.add_argument("--source", type=Path, action="append", help="Additional approved local directory")
    parser.add_argument("--store", type=Path, default=default_root())
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--seconds", type=float, default=300.0, help="Seconds from start for batch quality scans")
    args = parser.parse_args()
    roots = [*(args.source or []), default_source(), args.cache]
    counts = Counter()

    def log(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)
        for key in ("recording_status", "annotation_status", "status"):
            if key in row:
                counts[f"{key}:{row[key]}"] += 1

    if args.command == "download":
        download_development(roots, args.cache, progress=log)
    else:
        registry = Registry(args.store)
        if args.command == "import":
            import_development(registry, roots, progress=log)
        elif args.command == "inventory":
            rows = inventory(registry, roots)
            for row in rows:
                log(row)
            counts.update({"participants_imported": len({r["participant"] for r in rows if r["stored"]}),
                           "psg_imported": sum(r["stored"] for r in rows),
                           "verified_annotations": sum(r["verified_hypnogram"] for r in rows)})
        else:
            batch_analyze(registry, args.command, seconds=args.seconds, progress=log)
    print(json.dumps(dict(counts), sort_keys=True))
    good = {"imported", "already_imported", "available", "downloaded", "complete", "already_analyzed", "not_local"}
    return int(any(":" in key and key.split(":", 1)[1] not in good for key in counts))


if __name__ == "__main__":
    raise SystemExit(main())
