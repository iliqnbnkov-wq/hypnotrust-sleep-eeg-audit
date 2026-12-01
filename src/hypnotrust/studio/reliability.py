"""Descriptive reliability of frozen stage probabilities on matched development annotations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from hypnotrust.constants import STAGE_ORDER
from .cohort_analysis import private_output, verified_annotations, write_csv, write_json
from .full_night import NightJobs
from .registry import Registry, default_root
from .sleep_edf import DEVELOPMENT_NIGHTS, approved_night
from .staging_cache import approved_path

VIEWS = ("v2", "v3", "v3b")
SCHEMA = "studio-development-reliability/1"
LIMITS = {"population": "SC400–SC408 development; descriptive/in-sample",
          "ece": "10 equal bins [0,0.1), …, [0.9,1]; weighted absolute confidence–accuracy difference",
          "brier": "mean over epochs of the sum of squared deviations from one-hot truth (multiclass)",
          "log_loss": "negative mean natural logarithm of the assigned true-class probability, floor 1e-15",
          "macro_f1": "unweighted mean over the five frozen classes; undefined per-class F1 contributes 0",
          "risk_coverage": "retain by descending max probability, tied by canonical recording and time",
          "v3": "original per-recording confidence queue, selected before filtering out unmatched reference epochs",
          "cohort": "metrics pooled across matched epochs, with separate participant-level summaries",
          "v4": "unavailable: original policy, configuration and reproducible provenance were not located"}
ORDER = {value: index for index, value in enumerate(STAGE_ORDER)}


def match_epochs(reference: list[dict], variants: dict) -> tuple[dict, dict]:
    truth = {row["start"]: row["stage"] for row in reference}
    if len(truth) != len(reference):
        raise ValueError("annotation_alignment")
    aligned = {}
    for model in ("v2", "v3b"):
        product = variants[model]
        if len(product["stage_order"]) != len(ORDER) or set(product["stage_order"]) != set(ORDER):
            raise ValueError("invalid_stage_probabilities")
        epochs = product["epochs"]
        probability = np.asarray(product["probabilities"], dtype=float)
        probability = probability[:, [product["stage_order"].index(stage) for stage in STAGE_ORDER]]
        if (len(probability) != len(epochs) or not np.isfinite(probability).all()
                or (probability < 0).any() or (probability > 1).any()
                or not np.allclose(probability.sum(axis=1), 1.0, atol=1e-7, rtol=0)):
            raise ValueError("invalid_stage_probabilities")
        rows = {epoch["start"]: (epoch, p.tolist()) for epoch, p in zip(epochs, probability)}
        if len(rows) != len(epochs):
            raise ValueError("invalid_stage_grid")
        aligned[model] = rows
    common = set(truth).intersection(aligned["v2"], aligned["v3b"])
    time = sorted(start for start in common if truth[start] in ORDER)
    by_model = {}
    for model, rows in aligned.items():
        by_model[model] = [{"start": start, "true": ORDER[truth[start]], "predicted": ORDER[rows[start][0]["stage"]],
                           "p": rows[start][1], "review": bool(rows[start][0]["review"])} for start in time]
    counts = {"reference_epochs": len(truth), "matched": len(time),
              "unknown_reference": sum(stage not in ORDER for stage in truth.values()),
              "known_without_both_predictions": sum(stage in ORDER and start not in common for start, stage in truth.items()),
              "v2_without_reference": len(set(aligned["v2"]) - set(truth)),
              "v3b_without_reference": len(set(aligned["v3b"]) - set(truth))}
    return by_model, counts


def _metrics(truth, predicted, probability) -> dict:
    names = ("accuracy", "macro_f1", "kappa", "ece", "brier", "log_loss")
    if len(truth) == 0:
        return dict.fromkeys(names) | {"per_stage": [], "confusion": []}
    index = np.arange(len(truth))
    correct = truth == predicted
    confidence = probability[index, predicted]
    bins = np.minimum((10 * confidence).astype(int), 9)
    bin_count = np.bincount(bins, minlength=10)
    sum_conf = np.bincount(bins, weights=confidence, minlength=10)
    sum_correct = np.bincount(bins, weights=correct, minlength=10)
    confusion = np.zeros((len(ORDER), len(ORDER)), dtype=int)
    np.add.at(confusion, (truth, predicted), 1)
    actual, predictions = confusion.sum(axis=1), confusion.sum(axis=0)
    accuracy = float(correct.mean())
    chance = float(np.dot(actual, predictions) / len(truth)**2)
    per_stage = []
    for i, stage in enumerate(STAGE_ORDER):
        tp, n, p = map(int, (confusion[i, i], actual[i], predictions[i]))
        per_stage.append({"stage": stage, "support": n, "predicted": p,
                          "precision": tp / p if p else None, "recall": tp / n if n else None,
                          "f1": 2 * tp / (n + p) if n + p else 0.0})
    return {"accuracy": accuracy, "macro_f1": float(np.mean([row["f1"] for row in per_stage])),
            "kappa": (accuracy - chance) / (1 - chance) if chance < 1 else None,
            "ece": float(np.abs(sum_correct - sum_conf).sum() / bin_count.sum()),
            "brier": float(np.square(probability - np.eye(len(ORDER))[truth]).sum(axis=1).mean()),
            "log_loss": float(-np.log(np.clip(probability[index, truth], 1e-15, 1)).mean()),
            "per_stage": per_stage, "confusion": confusion.tolist()}


def evaluate(rows: list[dict], view: str, *, curve=False) -> dict:
    truth = np.asarray([row["true"] for row in rows], dtype=int)
    pred = np.asarray([row["predicted"] for row in rows], dtype=int)
    probability = np.asarray([row["p"] for row in rows], dtype=float).reshape(-1, len(ORDER))
    reviews = np.asarray([row["review"] and view != "v2" for row in rows], dtype=bool)
    retained = ~reviews
    scoring = retained if view == "v3" else np.ones(len(rows), dtype=bool)
    correct = truth == pred
    errors = ~correct
    metrics = _metrics(truth[scoring], pred[scoring], probability[scoring])
    metrics.update(matched=len(rows), scored=int(scoring.sum()), reviewed=int(reviews.sum()),
                   coverage=float(retained.mean()) if len(rows) else None,
                   selective_accuracy=float(correct[retained].mean()) if retained.any() else None,
                   captured_errors=int((reviews & errors).sum()), total_errors=int(errors.sum()),
                   review_error_capture=float(reviews[errors].mean()) if errors.any() else None)
    if curve and rows:
        index = np.argsort(-probability[np.arange(len(rows)), pred], kind="stable")
        mistakes = np.cumsum(errors[index])
        sizes = np.unique(np.maximum(1, np.ceil(np.linspace(0, len(rows), 101)).astype(int)))
        metrics["risk_coverage"] = [{"retained": int(n), "coverage": float(n / len(rows)),
                                     "risk": float(mistakes[n - 1] / n)} for n in sizes]
    return metrics


def run(registry: Registry, output: Path) -> dict:
    directory = private_output(output)
    records = {r["source_key"]: r for r in registry.recordings() if approved_night(r)}
    statuses = NightJobs(registry).status()
    sources, excluded = [], []
    all_rows = defaultdict(list)
    by_person = defaultdict(list)
    for night in DEVELOPMENT_NIGHTS:
        rec = records.get(night.key)
        identity = {"participant": night.participant, "night": night.night}
        try:
            if rec is None:
                raise ValueError("recording_missing")
            approved_path(registry, rec)
            reference = verified_annotations(registry, rec)
            status = next((job for job in statuses if job["recording"] == rec["id"] and job["state"] == "complete"
                           and "staging" in job["summary"]["analyses"]), None)
            analysis = registry.analysis(status["summary"]["analyses"]["staging"]) if status else None
            if analysis is None:
                raise ValueError("complete_staging_missing")
            if not set(("v2", "v3b")).issubset(analysis["result"].get("variants", {})):
                raise ValueError("comparison_variants_missing")
            variants = analysis["result"]["variants"]
            matched, counts = match_epochs(reference["epochs"], variants)
            if not counts["matched"]:
                raise ValueError("no_matched_reference")
            sources.append(identity | counts | {"psg_sha256": rec["digest"], "reference_sha256": reference["digest"],
                                                 "analysis": analysis["id"],
                                                 "staging_provenance": analysis["settings"]["staging"],
                                                 "review_fraction": variants["v2"]["review_fraction"]})
            for view in VIEWS:
                rows = matched["v2" if view == "v3" else view]
                all_rows[view].extend(rows)
                by_person[(night.participant, view)].extend(rows)
        except (OSError, ValueError, KeyError) as error:
            excluded.append(identity | {"reason": str(error)})
    metrics = {view: evaluate(all_rows[view], view, curve=True) for view in VIEWS}
    people = [{"participant": participant, "variant": view} | evaluate(rows, view)
              for (participant, view), rows in sorted(by_person.items())]
    summary = {"schema": SCHEMA, "created": datetime.now(timezone.utc).isoformat(),
               "recordings": len(sources), "participants": len({row["participant"] for row in sources}),
               "matched_epochs": sum(row["matched"] for row in sources),
               "unknown_reference_epochs": sum(row["unknown_reference"] for row in sources),
               "excluded_recordings": len(excluded), "methods": LIMITS,
               "stage_order": list(STAGE_ORDER), "variants": metrics, "v4": "unavailable"}
    write_json(directory / "reliability.json", summary)
    write_json(directory / "reliability_provenance.json", {"sources": sources, "excluded": excluded, "methods": LIMITS})
    omit = {"confusion", "per_stage", "risk_coverage"}
    write_csv(directory / "reliability_by_participant.csv",
              [{k: v for k, v in row.items() if k not in omit} for row in people])
    write_csv(directory / "reliability_by_stage.csv",
              [{"variant": view} | row for view, evaluation in metrics.items() for row in evaluation["per_stage"]])
    write_csv(directory / "risk_coverage.csv",
              [{"variant": view} | row for view, evaluation in metrics.items() for row in evaluation.get("risk_coverage", [])])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(Registry(args.root), args.output or args.root / "reliability")
    print(json.dumps({k: v for k, v in result.items() if k != "methods"} |
        {"variants": {variant: {k: v for k, v in evaluation.items() if k not in ("per_stage","risk_coverage","confusion")}
                      for variant, evaluation in result["variants"].items()}}, ensure_ascii=False))
    return int(result["recordings"] != len(DEVELOPMENT_NIGHTS))


if __name__ == "__main__":
    raise SystemExit(main())
