"""Local CPU measurements for the approved development cohort."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

from .cohort_analysis import private_output, write_json
from .registry import Registry, default_root
from .report import build_report, json_report
from .report_figures import pdf_report
from .review_experiment import revision_manifest
from .review_signals import source_fingerprint, window_response
from .review_store import build_groups, ranked_groups
from .sleep import recording_annotations
from .sleep_edf import approved_night


def _timed(function):
    start = perf_counter()
    result = function()
    return result, perf_counter() - start


def run(registry, output):
    output = private_output(output)
    if (output / "benchmark.json").exists():
        raise ValueError("review_output_exists")
    records = sorted((r for r in registry.recordings() if approved_night(r)),
                     key=lambda r: (r["participant"], r["night"]))
    if not records:
        raise ValueError("review_no_development_sources")

    def cohort():
        groups = entries = 0
        for record in records:
            ranked = ranked_groups(build_groups(registry, record), {})
            groups += len(ranked)
            entries += sum(len(g["evidence_ids"]) for g in ranked)
        return groups, entries

    result, cold = _timed(cohort)
    _, warm = _timed(cohort)
    gc.collect()
    tracemalloc.start()
    try:
        traced_result = cohort()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if traced_result != result:
        raise ValueError("review_benchmark_changed")

    record = records[0]
    elapsed = {"full": [], "report": []}
    sizes = {}
    for _ in range(5):
        for name, projected in (("full", False), ("report", True)):
            payload, seconds = _timed(lambda: registry.latest(record["id"], report_projection=projected))
            elapsed[name].append(seconds)
            sizes[name] = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            del payload
    fingerprint = source_fingerprint(registry, record)
    preview, cold_window = _timed(lambda: window_response(registry, record, 30, 60, (0, 1), fingerprint=fingerprint))
    windows = [_timed(lambda: window_response(registry, record, 30, 60, (0, 1), fingerprint=fingerprint))[1]
               for _ in range(5)]
    report, preparation = _timed(lambda: build_report(registry, record, recording_annotations(registry, record["id"])))
    _, json_seconds = _timed(lambda: json_report(report, "bg"))
    _, pdf_seconds = _timed(lambda: pdf_report(report, "bg"))

    summary = {"schema": "ht-review-benchmark/1", "recordings": len(records), "groups": result[0],
               "evidence_entries": result[1], "cohort_seconds_first": cold, "cohort_seconds_second": warm,
               "cohort_python_traced_peak_bytes": peak,
               "database_load_median_seconds": {key: median(values) for key, values in elapsed.items()},
               "database_decoded_json_bytes": sizes, "waveform_first_seconds": cold_window,
               "waveform_median_seconds": median(windows),
               "waveform_native_samples": sum(ch["sample_count"] for ch in preview["channels"]),
               "waveform_sent_points": sum(len(ch["values"]) for ch in preview["channels"]),
               "report_prepare_seconds": preparation, "report_json_seconds": json_seconds,
               "report_pdf_seconds": pdf_seconds}
    write_json(output / "benchmark.json", summary |
               revision_manifest(("review_bench.py", "review_store.py", "review_signals.py", "report.py")))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=default_root())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(Registry(args.store), args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
