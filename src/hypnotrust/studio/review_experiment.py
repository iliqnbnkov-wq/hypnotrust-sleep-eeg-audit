"""Descriptive development-only comparison of EEG review policies at equal budgets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import mean, pstdev
import subprocess
import sys
from time import perf_counter

import numpy as np

from hypnotrust.constants import STAGE_ORDER
from .cohort_analysis import file_digest_path, private_output, verified_annotations, write_csv, write_json
from .full_night import NightJobs
from .registry import Registry, default_root
from .review_budget import ReviewBudget, duration_and_epochs, interval_union, select_budget
from .review_engine import GroupPolicy
from .review_priority import PriorityPolicy, epoch_priority, ranking_key
from .review_store import build_groups, evidence_revisions, ranked_groups
from .sleep_edf import DEVELOPMENT_NIGHTS, approved_night
from .staging_cache import approved_path


SCHEMA = "ht-review-efficiency/1"
SEEDS = (1701, 1702, 1703, 1704, 1705)
BUDGETS = (tuple(("count", n) for n in (10, 25, 50, 100)) + tuple(("percent", n) for n in (5, 10, 20))
           + tuple(("minutes", n) for n in (5, 15, 30, 60)) + (("all", 1),))
STAGES = set(STAGE_ORDER)


def matching_candidates(reference: list[dict], stages: list[dict], record: dict, duration: float) -> list[dict]:
    truth = {r["start"]: r["stage"] for r in reference}
    if len(truth) != len(reference):
        raise ValueError("annotation_alignment")
    candidates = []
    seen = set()
    for epoch in stages:
        start = epoch["start"]
        if start in seen or not isinstance(start, (int, float)) or not 0 <= start <= duration - 30 or start % 30:
            raise ValueError("invalid_stage_grid")
        seen.add(start)
        if truth.get(start) in STAGES and epoch["stage"] in STAGES:
            candidates.append(record | {"start": start, "end": start + 30,
                                         "confidence": epoch.get("confidence"), "entropy": epoch.get("entropy"),
                                         "margin": epoch.get("margin"), "error": epoch["stage"] != truth[start]})
    return candidates


def chronology(row):
    return row["participant"], row["night"], row["start"], row["recording"], row.get("id", "")


def _confidence(row):
    value = row.get("confidence")
    return value if isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 else math.inf


def epoch_orders(rows: list[dict], policy: PriorityPolicy = PriorityPolicy()) -> dict[str, list[dict]]:
    chronological = sorted(rows, key=chronology)
    ranked = {"chronological": chronological,
              "confidence": sorted(chronological, key=_confidence),
              "explainable": sorted(chronological, key=lambda row: -epoch_priority(row, policy))}
    for seed in SEEDS:
        trial = chronological.copy()
        Random(seed).shuffle(trial)
        ranked[f"random_{seed}"] = trial
    return ranked


def _count(number, kind, amount):
    if kind == "percent":
        return math.ceil(number * amount / 100)
    if kind == "count":
        return min(number, amount)
    if kind == "minutes":
        return min(number, 2 * amount)
    return number


def error_metrics(number: int, errors: int, reviewed: int, captured: int) -> dict:
    kept = number - reviewed
    remaining = errors - captured
    return {"eligible_epochs": number, "errors": errors, "reviewed_epochs": reviewed,
            "reviewed_errors": captured, "error_capture": captured / errors if errors else None,
            "errors_remaining": remaining, "unique_seconds": reviewed * 30,
            "review_coverage": reviewed / number if number else None,
            "retained_coverage": kept / number if number else None,
            "retained_accuracy": (kept - remaining) / kept if kept else None,
            "retained_risk": remaining / kept if kept else None}


def compare_epochs(rows: list[dict], policy: PriorityPolicy = PriorityPolicy()) -> tuple[list[dict], list[dict], list[dict]]:
    if len({(row["recording"], row["start"]) for row in rows}) != len(rows):
        raise ValueError("invalid_stage_grid")
    ranked = epoch_orders(rows, policy)
    budgets, people, curve = [], [], []
    participant = defaultdict(Counter)
    for row in rows:
        participant[row["participant"]].update(epochs=1, errors=int(row["error"]))
    total, errors = len(rows), sum(row["error"] for row in rows)
    for approach, order in ranked.items():
        prefix = np.r_[0, np.cumsum([row["error"] for row in order], dtype=np.int64)]
        for kind, amount in BUDGETS:
            n = _count(total, kind, amount)
            key = {"approach": approach, "kind": kind, "amount": amount, "scope": "cohort", "unit": "30_s_epoch"}
            budgets.append(key | error_metrics(total, errors, n, int(prefix[n])))
            per_person = defaultdict(Counter)
            for row in order[:n]:
                per_person[row["participant"]].update(reviewed=1, reviewed_errors=int(row["error"]))
            people.extend(key | {"participant": p} |
                          error_metrics(m["epochs"], m["errors"], per_person[p]["reviewed"], per_person[p]["reviewed_errors"])
                          for p, m in sorted(participant.items()))
        for percent in range(0, 100, 5):
            n = _count(total, "percent", percent)
            curve.append({"approach": approach, "review_percent_nominal": percent} |
                         error_metrics(total, errors, n, int(prefix[n])))
    return budgets, people, curve


def _random_ranges(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    for row in rows:
        if row["approach"].startswith("random_"):
            buckets[(row["kind"], row["amount"])].append(row)
    result = []
    for (kind, amount), trials in buckets.items():
        tally = {"kind": kind, "amount": amount, "trials": len(trials)}
        for name in ("error_capture", "reviewed_errors", "retained_accuracy"):
            values = [trial[name] for trial in trials if trial[name] is not None]
            for label, fn in (("mean", mean), ("sd", pstdev), ("min", min), ("max", max)):
                tally[name + "_" + label] = fn(values) if values else None
        result.append(tally)
    return result


def compare_groups(groups: list[dict]) -> tuple[list[dict], list[dict]]:
    comparisons, people = [], []
    for lane in sorted({g["lane"] for g in groups}):
        rows = [g for g in groups if g["lane"] == lane]
        chronological = sorted(rows, key=chronology)
        orderings = {"chronological": chronological, "explainable": sorted(rows, key=ranking_key)}
        if lane in {"technical", "deviation"}:
            def magnitude(group):
                value = group["priority"]["components"]["magnitude"]
                return -value if value is not None else math.inf
            orderings["normalized_magnitude"] = sorted(chronological, key=magnitude)
        if lane == "uncertainty":
            orderings["confidence"] = sorted(chronological, key=lambda g: min(
                (_confidence({"confidence": r.get("score")}) for r in g["evidence"]), default=math.inf))
        for seed in SEEDS:
            trial = chronological.copy()
            Random(seed).shuffle(trial)
            orderings[f"random_{seed}"] = trial
        for approach, ranked in orderings.items():
            for kind, amount in BUDGETS:
                selected, summary = select_budget(ranked, ReviewBudget(kind, amount, "cohort"))
                dimensions = {"lane": lane, "approach": approach, "kind": kind, "amount": amount,
                              "scope": "cohort", "unit": "group"}
                categories = Counter(category for g in selected for category in g["categories"])
                comparisons.append(dimensions | {k: v for k, v in summary.items() if k != "budget"} |
                                   {"category_representation": json.dumps(categories, sort_keys=True)})
                participants = defaultdict(list)
                for group in selected:
                    participants[group["participant"]].append(group)
                for person in sorted({group["participant"] for group in ranked}):
                    subset = participants[person]
                    seconds, epochs, _ = duration_and_epochs(interval_union(subset))
                    people.append(dimensions | {"participant": person, "selected_groups": len(subset),
                                                "unique_seconds": seconds, "unique_full_epochs": epochs})
    return comparisons, people


def consolidation_statistics(groups: list[dict]) -> dict:
    evidence = [row for group in groups for row in group["evidence"]]
    seconds, epochs, intersecting = duration_and_epochs(interval_union(groups))
    original_s, _, _ = duration_and_epochs(interval_union(evidence))
    durations = [group["end"] - group["start"] for group in groups]
    return {"original_evidence": len(evidence), "groups": len(groups),
            "entries_per_group": len(evidence) / len(groups) if groups else None,
            "original_unique_seconds": original_s, "group_unique_seconds": seconds,
            "group_unique_full_epochs": epochs, "group_unique_intersecting_epochs": intersecting,
            "over_cap_singletons": sum(g["oversized"] for g in groups),
            "duration_s_quantiles": {str(q): float(np.quantile(durations, q)) for q in (0, .25, .5, .75, .95, 1)}
            if durations else {},
            "categories_original": dict(Counter(r["category"] for r in evidence)),
            "categories_groups": dict(Counter(key for g in groups for key in g["categories"])),
            "groups_by_lane": dict(Counter(g["lane"] for g in groups))}


def _risk_figure(output, curve):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(7.1, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for method, color in (("chronological", "#718096"), ("confidence", "#23588a"), ("explainable", "#107d6e")):
        points = sorted((r for r in curve if r["approach"] == method and r["retained_risk"] is not None),
                        key=lambda r: r["retained_coverage"])
        if points:
            ax.plot([100*r["retained_coverage"] for r in points], [100*r["retained_risk"] for r in points],
                    label=method.title(), color=color, linewidth=1.8)
    random = defaultdict(list)
    for row in curve:
        if row["approach"].startswith("random_") and row["retained_risk"] is not None:
            random[row["retained_coverage"]].append(100*row["retained_risk"])
    if random:
        coverage = sorted(random)
        ax.plot([100*x for x in coverage], [mean(random[x]) for x in coverage],
                label="Random mean", color="#a25422", linewidth=1.5)
        ax.fill_between([100*x for x in coverage], [min(random[x]) for x in coverage],
                        [max(random[x]) for x in coverage], alpha=0.15, color="#a25422", label="Random range")
    ax.set(xlabel="Retained matched epochs (%)", ylabel="Retained stage error (%)",
           title="Frozen V2 · development-cohort review comparison")
    ax.grid(alpha=.22)
    if ax.lines:
        ax.legend(frameon=False, loc="best")
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"retained_risk.{suffix}", dpi=300)


def revision_manifest(names: tuple[str, ...]) -> dict:
    root = Path(__file__).resolve().parents[3]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    return {"code_commit": revision.stdout.strip() if revision.returncode == 0 else None,
            "implementation_sha256": {p: file_digest_path(Path(__file__).with_name(p)) for p in names},
            "python": platform.python_version(), "system": platform.platform(),
            "packages": {package: version(package) for package in ("numpy", "streamlit", "matplotlib", "scipy", "edfio")}}


def _markdown(summary, epochs, random):
    completed = summary["recordings"]
    count = summary["consolidation"]
    lines = ["# Ефективност на изследователския преглед", "",
             f"Описателен анализ в кохортата за разработка, {summary['participants']} участници и {completed} записа.",
             f"От {count['original_evidence']:,} доказателства са получени {count['groups']:,} групи. "
             f"Покритието на обединените групи е {count['group_unique_seconds']/3600:.3f} часа PSG.", "",
             "| Бюджет на епохите | Метод | Прегледани | Намерени грешки | Дял |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in epochs:
        if row["kind"] == "percent" and not row["approach"].startswith("random_"):
            lines.append(f"| {row['amount']}% | {row['approach']} | {row['reviewed_epochs']} | {row['reviewed_errors']} | "
                         f"{100 * (row['error_capture'] or 0):.2f}% |")
    for row in random:
        if row["kind"] == "percent" and row["error_capture_mean"] is not None:
            lines.append(f"| {row['amount']}% | Случайно, средно ± SD | — | {row['reviewed_errors_mean']:.1f} | "
                         f"{100 * row['error_capture_mean']:.2f} ± {100 * row['error_capture_sd']:.2f}% |")
    lines += ["", "Групите са единици за преглед. Референтните хипнограми определят грешките само при съвпадащите епохи.",
              "Отчитането на групите без референтни етикети описва подредба, покритие и представяне на категориите.",
              "Кохортата участва в историческата разработка на модела. Липсват референтни патологични събития и измерено време на специалисти."]
    return "\n".join(lines) + "\n"


def run(registry: Registry, output: Path, grouping: GroupPolicy = GroupPolicy(),
        prioritization: PriorityPolicy = PriorityPolicy()) -> dict:
    begin = perf_counter()
    output = private_output(output)
    if (output / "manifest.json").exists():
        raise ValueError("review_output_exists")
    records = {r["source_key"]: r for r in registry.recordings() if approved_night(r)}
    statuses = NightJobs(registry).status()
    sources, excluded, epochs, groups, durations = [], [], [], [], []
    for night in DEVELOPMENT_NIGHTS:
        rec = records.get(night.key)
        if rec is None:
            excluded.append({"night": night.key, "reason": "recording_missing"})
            continue
        tick = perf_counter()
        try:
            approved_path(registry, rec)
            labels = verified_annotations(registry, rec)
            complete = next((x for x in statuses if x["recording"] == rec["id"] and x["state"] == "complete"), None)
            if not complete or not complete["summary"]["analyses"].get("staging"):
                raise ValueError("complete_staging_missing")
            full = complete["summary"]["analyses"]
            pinned = evidence_revisions(registry, rec["id"]) | {k: v for k, v in full.items()
                                                                if k in {"quality", "deviations", "staging"}}
            frozen = registry.analysis(pinned["staging"])
            stage = frozen["result"].get("variants", {}).get("v2")
            if not stage or stage.get("calibrated"):
                raise ValueError("comparison_variants_missing")
            identity = {"participant": rec["participant"], "night": rec["night"], "recording": rec["id"]}
            matched = matching_candidates(labels["epochs"], stage["epochs"], identity, rec["duration"])
            tick_groups = perf_counter()
            consolidated = build_groups(registry, rec, grouping, pinned)
            ranked = ranked_groups(consolidated, {}, prioritization)
        except (ValueError, KeyError, OSError) as exc:
            excluded.append({"night": night.key, "reason": str(exc)})
            continue
        durations.append({"night": night.key, "load_seconds": tick_groups - tick,
                          "group_rank_seconds": perf_counter() - tick_groups})
        epochs.extend(matched)
        groups.extend(g | {"night": rec["night"]} for g in ranked)
        sources.append(identity | {"source_key": night.key, "psg_sha256": rec["digest"], "reference_sha256": labels["digest"],
                                   "revisions": pinned, "matched_epochs": len(matched),
                                   "unknown_reference": sum(r["stage"] not in STAGES for r in labels["epochs"]),
                                   "duration": rec["duration"], "method": stage["model"]})
    if not sources:
        raise ValueError("review_no_development_sources")
    tick = perf_counter()
    comparisons, epoch_people, curve = compare_epochs(epochs, prioritization)
    group_budgets, group_people = compare_groups(groups)
    comparison_s = perf_counter() - tick
    stats = consolidation_statistics(groups)
    by_people = [{"participant": person} | consolidation_statistics([g for g in groups if g["participant"] == person])
                 for person in sorted({s["participant"] for s in sources})]
    random = _random_ranges(comparisons)
    for name, rows in (("epoch_budgets", comparisons), ("epoch_participants", epoch_people), ("retained_risk", curve),
                       ("random_variability", random), ("group_budgets", group_budgets), ("group_participants", group_people)):
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "consolidation_by_participant.json", by_people)
    write_csv(output / "group_revisions.csv", [
        {"id": g["id"], "participant": g["participant"], "night": g["night"], "start": g["start"], "end": g["end"],
         "lane": g["lane"], "categories": ",".join(g["categories"]), "evidence_ids": ",".join(g["evidence_ids"]),
         "source_revisions": ",".join(g["source_revisions"]), "score": g["priority"]["value"],
         "quality": g["quality"], "over_cap": g["oversized"]}
        for g in groups
    ])
    _risk_figure(output, curve)
    result = {"schema": SCHEMA, "scope": "descriptive_in_sample_SC400_SC408",
              "participants": len(by_people), "recordings": len(sources), "missing_recordings": len(excluded),
              "elapsed_recording_hours": sum(s["duration"] for s in sources)/3600,
              "matched_epochs": len(epochs), "errors": sum(row["error"] for row in epochs),
              "consolidation": stats, "runtime": {"group_rank_seconds": sum(row["group_rank_seconds"] for row in durations),
                  "comparison_seconds": comparison_s, "elapsed_seconds": perf_counter() - begin}}
    write_json(output / "summary.json", result)
    write_json(output / "manifest.json", result | revision_manifest(
        ("review_engine.py", "review_priority.py", "review_budget.py", "review_store.py", "review_experiment.py")) |
        {"grouping": asdict(grouping), "priority": asdict(prioritization), "budget_units": ["group", "30_s_epoch"],
         "budgets": BUDGETS, "random_seeds": SEEDS, "sources": sources, "excluded": excluded,
         "performance_tracking": durations})
    (output / "report_bg.md").write_text(_markdown(result, comparisons, random), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=default_root())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = run(Registry(args.store), args.output)
    print(json.dumps(summary, ensure_ascii=False))
    return int(summary["missing_recordings"] > 0)


if __name__ == "__main__":
    sys.exit(main())
