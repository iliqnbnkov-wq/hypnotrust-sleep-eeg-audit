"""Exploratory annotated N2–N3 transitions in the 18-night development cohort."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys

import numpy as np

from .full_night import METHOD, NightJobs
from .registry import Registry, default_root
from .signal_io import open_edf, read_window
from .sleep import boundaries
from .sleep_edf import DEVELOPMENT_NIGHTS, approved_night
from .spectral import band_power, welch_rows
from .staging_cache import approved_path

STABILITY = (1, 2, 3, 5)
CHANNELS = ("Fpz-Cz", "Pz-Oz")
DIRECTIONS = ("N2→N3", "N3→N2")
METRICS = ("delta_uv2", "relative_delta")
WINDOW_S = 10
STEP_S = 5
DESIGN = "phase3-n2n3/1"


def private_output(path: Path) -> Path:
    path = path.expanduser().resolve()
    if any((folder / ".git").exists() for folder in (path, *path.parents)):
        raise ValueError("output_inside_git")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path: Path, rows: list[dict], columns=()):
    columns = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, document):
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def verified_annotations(registry: Registry, recording: dict) -> dict:
    night = approved_night(recording)
    if night is None:
        raise ValueError("outside_development")
    reference = registry.latest_annotations(recording["id"])
    if reference is None or reference["digest"] != night.hypnogram.digest:
        raise ValueError("verified_reference_missing")
    epochs = reference["epochs"]
    if len(epochs) != int(recording["duration"]) // 30 or any(
            row["start"] != 30 * i for i, row in enumerate(epochs)):
        raise ValueError("annotation_alignment")
    return reference


def _electrode(channel: dict) -> str | None:
    key = re.sub(r"[^a-z]", "", channel["label"].casefold().removeprefix("eeg"))
    return next((name for name in CHANNELS if name.replace("-", "").lower() == key), None)


class QualityMask:
    def __init__(self, coverage: dict | None, events: list[dict]):
        self.coverage = coverage
        by_channel = defaultdict(set)
        for event in events:
            by_channel[event["channel"]].add((event["start"], event["end"]))
        self.intervals = {}
        for channel, spans in by_channel.items():
            merged = []
            for start, end in sorted(spans):
                if merged and start <= merged[-1][1]:
                    merged[-1] = merged[-1][0], max(end, merged[-1][1])
                else:
                    merged.append((start, end))
            self.intervals[channel] = merged

    def status(self, channel: int, start: float, end: float) -> str:
        if not self.coverage or not self.coverage["start"] <= start < end <= self.coverage["end"]:
            return "unassessed"
        if channel not in self.coverage["channels"]:
            return "unassessed"
        intervals = self.intervals.get(channel, [])
        index = bisect_right(intervals, (start, float("inf")))
        if (index and intervals[index - 1][1] > start) or (index < len(intervals) and intervals[index][0] < end):
            return "flagged"
        return "clear"


def analyze_transitions(edf, recording: dict, epochs: list[dict], quality: QualityMask, *,
                        stability=STABILITY, half_window=60) -> tuple[list[dict], list[dict], list[dict]]:
    membership = defaultdict(list)
    for k in stability:
        for event in boundaries(epochs, k):
            membership[(event["start"], event["direction"])].append(k)
    inputs = defaultdict(list)
    for channel in recording["channels"]:
        name = _electrode(channel)
        if name is not None and channel["kind"] == "EEG":
            inputs[name].append(channel)

    coverage = []
    windows = []
    for name in CHANNELS:
        identity = {"participant": recording["participant"], "night": recording["night"], "channel": name}
        available = inputs[name]
        if len(available) != 1 or available[0]["fs"] < 10:
            reason = "missing_channel" if not available else ("ambiguous_channel" if len(available) > 1 else "sampling_rate")
            coverage.append(identity | {"status": reason})
            continue
        channel = available[0]
        if channel["unit"].strip().replace("µ", "u").replace("μ", "u") not in {"V", "mV", "uV", "nV"}:
            coverage.append(identity | {"status": "unrecognized_voltage_unit"})
            continue
        coverage.append(identity | {"status": "available", "fs": channel["fs"]})
        for (center, direction), ks in sorted(membership.items()):
            offsets = list(range(-half_window, half_window - WINDOW_S + 1, STEP_S))
            left, right = max(0, center - half_window), min(edf.duration, center + half_window)
            wave = read_window(edf, channel, left, right - left)
            fs = wave.fs
            origin = round(wave.time[0] * fs)
            valid, rows, spectra = [], [], []
            for offset in offsets:
                first, last = center + offset, center + offset + WINDOW_S
                a, b = round(first * fs) - origin, round(last * fs) - origin
                measured = first >= 0 and last <= edf.duration
                values = wave.values[a:b] if measured else np.empty(0)
                usable = len(values) >= 8 and np.isfinite(values).all()
                detail = identity | {"transition_s": center, "direction": direction,
                    "relative_s": offset + WINDOW_S // 2, "start_s": first, "end_s": last,
                    "qa": quality.status(channel["index"], first, last),
                    "status": "out_of_recording" if not measured else ("usable" if usable else "invalid_signal"),
                    "delta_uv2": None, "relative_delta": None}
                if usable:
                    valid.append(len(rows))
                    spectra.append(values)
                rows.append(detail)
            # Window lengths are equal at Sleep-EDF native EEG rate. Also handle non-integer grids.
            for length in {len(samples) for samples in spectra}:
                group = [(i, s) for i, s in zip(valid, spectra) if len(s) == length]
                f, densities = welch_rows(np.asarray([s for _, s in group]), fs)
                for (i, _), density in zip(group, densities):
                    delta = band_power(f, density, 0.5, 4)
                    total = band_power(f, density, 0.5, min(45, f[-1]))
                    rows[i].update(delta_uv2=delta, relative_delta=delta / total if delta is not None and total else None,
                                   status="usable" if delta is not None and total else "zero_or_missing_band_power")
            for row in rows:
                windows.extend(row | {"k": k} for k in ks)
    transition_rows = [{"participant": recording["participant"], "night": recording["night"],
                        "transition_s": center, "direction": direction, "k": k}
                       for (center, direction), ks in sorted(membership.items()) for k in ks]
    return windows, transition_rows, coverage


def aggregate(windows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    points = ("k", "direction", "channel", "relative_s", "sensitivity")
    by_night = defaultdict(list)
    for row in windows:
        if row["status"] != "usable":
            continue
        key = tuple(row[name] for name in points[:-1])
        for method in (("all", "quality_clear") if row["qa"] == "clear" else ("all",)):
            by_night[(*key, method, row["participant"], row["night"])].append(row)

    nights, people, cohort = [], [], []
    by_person = defaultdict(list)
    for key, events in sorted(by_night.items()):
        estimate = {metric: float(np.median([row[metric] for row in events])) for metric in METRICS}
        row = dict(zip((*points, "participant", "night"), key)) | estimate | {"transitions": len(events)}
        nights.append(row)
        by_person[key[:-1]].append(row)
    by_cohort = defaultdict(list)
    for key, recordings in sorted(by_person.items()):
        estimates = {metric: float(np.mean([row[metric] for row in recordings])) for metric in METRICS}
        row = dict(zip((*points, "participant"), key)) | estimates | {
            "recordings": len(recordings), "transitions": sum(row["transitions"] for row in recordings)}
        people.append(row)
        by_cohort[key[:-1]].append(row)
    for key, subjects in sorted(by_cohort.items()):
        row = dict(zip(points, key)) | {
            "participants": len(subjects), "recordings": sum(s["recordings"] for s in subjects),
            "transitions": sum(s["transitions"] for s in subjects)}
        for metric in METRICS:
            values = [s[metric] for s in subjects]
            row.update({metric: float(np.mean(values)),
                        metric + "_q25": float(np.quantile(values, 0.25)),
                        metric + "_q75": float(np.quantile(values, 0.75))})
        cohort.append(row)
    return nights, people, cohort


def paired_changes(people: list[dict]) -> list[dict]:
    intervals = defaultdict(lambda: {"before": [], "after": []})
    for row in people:
        if -30 <= row["relative_s"] <= -10:
            period = "before"
        elif 10 <= row["relative_s"] <= 30:
            period = "after"
        else:
            continue
        intervals[tuple(row[k] for k in ("k", "direction", "channel", "sensitivity", "participant"))][period].append(row)
    groups = defaultdict(list)
    for key, values in intervals.items():
        # Require all five offset estimates on each side in the same participant.
        if len(values["before"]) == len(values["after"]) == 5:
            groups[key[:-1]].append({
                metric: float(np.mean([p[metric] for p in values["after"]]) -
                              np.mean([p[metric] for p in values["before"]])) for metric in METRICS})
    return [dict(zip(("k", "direction", "channel", "sensitivity"), key)) | {"participants": len(rows)} |
            {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}
            for key, rows in sorted(groups.items())]


def _figure(path: Path, rows: list[dict], metric: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True, constrained_layout=True)
    full_label, clear_label = "All valid PSD windows", "Quality-clear windows"
    line_colors = {1: "#6d788a", 2: "#168372", 3: "#083d77", 5: "#bc5716"}
    for i, name in enumerate(CHANNELS):
        for j, direction in enumerate(DIRECTIONS):
            ax = grid[i, j]
            ax.set_title(f"{name} · {direction}", loc="left")
            points = [r for r in rows if r["channel"] == name and r["direction"] == direction]
            for k, color in line_colors.items():
                values = [r for r in points if r["k"] == k and r["sensitivity"] == "all"]
                if values:
                    x = [r["relative_s"] for r in values]
                    ax.plot(x, [r[metric] for r in values], color=color, label=f"k={k}")
                    if k == 3:
                        ax.fill_between(x, [r[metric + "_q25"] for r in values],
                                        [r[metric + "_q75"] for r in values], alpha=0.12, color=color)
            clean = [r for r in points if r["k"] == 3 and r["sensitivity"] == "quality_clear"]
            if clean:
                ax.plot([r["relative_s"] for r in clean], [r[metric] for r in clean],
                        "--", color="#083d77", label="k=3 QA clear")
            ax.axvline(0, color="#555555", linestyle=":", linewidth=1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e2e8ef", linewidth=0.7)
            if j == 0:
                ax.set_ylabel("Delta power (µV²)" if metric == "delta_uv2" else "Relative delta power")
            if i == 1:
                ax.set_xlabel("Seconds from annotated transition")
    handles, labels = grid[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    fig.suptitle(f"Annotated N2↔N3 transitions · {full_label.lower()} and {clear_label.lower()}",
                 fontsize=12, fontweight="bold")
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + suffix), dpi=300)
    plt.close(fig)


def run(registry: Registry, output: Path, *, stability=STABILITY, half_window=60, invocation=()) -> dict:
    stability = tuple(sorted(set(stability)))
    if not stability or any(k < 1 for k in stability) or not 15 <= half_window <= 120 or half_window % 5:
        raise ValueError("invalid_stability")
    output = private_output(output)
    records = {r["source_key"]: r for r in registry.recordings() if approved_night(r)}
    statuses = NightJobs(registry).status()
    windows, transitions, coverage, provenance = [], [], [], []
    for night in DEVELOPMENT_NIGHTS:
        rec = records.get(night.key)
        try:
            if rec is None:
                raise ValueError("recording_missing")
            path = approved_path(registry, rec)
            labels = verified_annotations(registry, rec)
            job = next((s for s in statuses if s["recording"] == rec["id"] and s["state"] in {"complete", "partial"}
                        and s["config"]["method"] == METHOD and "quality" in s["summary"].get("analyses", {})
                        and s["config"]["start"] == 0 and s["coverage"] == 1), None)
            revision = job["summary"]["analyses"]["quality"] if job else None
            quality = QualityMask({"start": 0, "end": job["summary"]["scan_end"],
                                   "channels": [ch["index"] for ch in job["config"]["channels"]]}
                                  if job else None, registry.events(revision) if revision else [])
            data, events, channels = analyze_transitions(open_edf(path), rec, labels["epochs"], quality,
                                                         stability=stability, half_window=half_window)
            windows.extend(data)
            transitions.extend(events)
            coverage.extend(channels)
            provenance.append({"participant": night.participant, "night": night.night, "duration": rec["duration"],
                               "psg_sha256": rec["digest"], "annotation_sha256": labels["digest"],
                               "quality_revision": revision, "quality_settings": job["config"]["quality"] if job else None,
                               "epochs": len(labels["epochs"]),
                               "unknown_epochs": sum(row["stage"] == "Unknown" for row in labels["epochs"])})
        except (OSError, ValueError) as error:
            coverage.append({"participant": night.participant, "night": night.night, "status": str(error)})
    nights, people, cohort = aggregate(windows)
    changes = paired_changes(people)
    tables = {"windows": windows, "transitions": transitions, "coverage": coverage,
              "per_recording": nights, "per_participant": people, "cohort": cohort, "paired_changes": changes}
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    configuration = {"method": DESIGN, "k": stability, "half_window_s": half_window,
                     "window_s": WINDOW_S, "step_s": STEP_S, "delta_hz": [0.5, 4.0],
                     "relative_denominator_hz": [0.5, 45], "relative_upper_bound": "min(45, available PSD maximum)",
                     "psd": "native rate, unfiltered, Welch Hann, 4 s segments, 50% overlap",
                     "reference": "verified matched sleep-stage hypnogram on absolute 30 s grid",
                     "aggregation": "median across events per recording; equal recordings per person; equal people",
                     "quality_sensitivity": "all valid PSD windows versus windows fully QA-covered with no overlapping flag",
                     "paired_change": "mean of participant-level differences (+10:+30 versus −30:−10 s, five points per side)"}
    write_json(output / "manifest.json", {"configuration": configuration, "sources": provenance,
        "runtime": {p: version(p) for p in ("numpy", "scipy", "edfio", "matplotlib")},
        "invocation": list(invocation),
        "code_sha256": {file: file_digest_path(Path(__file__).with_name(file))
                        for file in ("cohort_analysis.py", "sleep.py", "quality.py", "spectral.py", "signal_io.py")}})
    n_transitions = Counter((r["k"], r["direction"]) for r in transitions)
    counts = Counter((r["k"], r["direction"], r["qa"], r["status"]) for r in windows)
    summary = {"configuration": configuration, "participants": len({r["participant"] for r in provenance}),
               "recordings": len(provenance), "recordings_expected": len(DEVELOPMENT_NIGHTS),
               "recordings_with_quality": sum(bool(r["quality_revision"]) for r in provenance),
               "unknown_annotation_epochs": sum(r["unknown_epochs"] for r in provenance),
               "coverage_status": dict(Counter(r["status"] for r in coverage)),
               "transition_counts": [{"k": k, "direction": d, "count": n_transitions[k, d]}
                                     for k in stability for d in DIRECTIONS],
               "window_counts": [{"k": k, "direction": d, "qa": q, "status": s, "count": n}
                                 for (k, d, q, s), n in sorted(counts.items())],
               "paired_changes": changes}
    write_json(output / "cohort_summary.json", summary)
    for metric in METRICS:
        _figure(output / metric, cohort, metric)
    for language in ("bg", "en"):
        (output / f"report_{language}.md").write_text(_report(summary, language), encoding="utf-8")
    return summary


def file_digest_path(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _report(summary: dict, language: str) -> str:
    bg = language == "bg"
    title = "Динамика на делта мощността около N2↔N3" if bg else "Delta power around annotated N2↔N3"
    n, records, qa = (summary[k] for k in ("participants", "recordings", "recordings_with_quality"))
    lines = [f"# {title}", "",
             (f"Описателно изследване, Phase III. {n} участници, {records} записа, {qa} с пълен контрол на качеството."
              if bg else f"Phase III descriptive study. {n} participants, {records} recordings, {qa} with full QA."),
             ("Стадиите са от съпоставените референтни хипнограми. Кохортните траектории дават еднаква тежест на участниците."
              if bg else "Stages come from matched reference hypnograms. Each participant contributes equally to cohort trajectories."),
             "", "| k | N2→N3 | N3→N2 |", "|---|---:|---:|"]
    counts = {(r["k"], r["direction"]): r["count"] for r in summary["transition_counts"]}
    for k in summary["configuration"]["k"]:
        lines.append(f"| {k} | {counts[k, DIRECTIONS[0]]} | {counts[k, DIRECTIONS[1]]} |")
    lines += ["", ("Промени след спрямо преди прехода за k=3" if bg else "Post-minus-pre changes for k=3"),
              "", "| EEG | Direction | Sensitivity | n | Δ µV² | Δ relative |",
              "|---|---|---|---:|---:|---:|"]
    for row in summary["paired_changes"]:
        if row["k"] == 3:
            lines.append(f"| {row['channel']} | {row['direction']} | {row['sensitivity']} | "
                         f"{row['participants']} | {row['delta_uv2']:+.3f} | {row['relative_delta']:+.4f} |")
    lines += ["", ("Сравнени са средните участникови стойности на +10 до +30 s и −30 до −10 s. "
                    "Петте измервания от всяка страна са условие за включване в тази таблица. "
                    "Прозорците се припокриват, а преходите и записите на един участник са зависими. "
                    "Изключването по QA е чувствителност към технически флагове. Не са изчислявани p-стойности."
                    if bg else "The table compares participant averages at +10 to +30 s and −30 to −10 s, "
                    "requiring five offsets per side. Windows overlap and events and nights of the same "
                    "participant are dependent. Technical QA exclusion is a sensitivity analysis. No p-values were calculated."),
              "", "## " + ("Възпроизвеждане" if bg else "Reproduction"), "",
              "```powershell", '$env:PYTHONPATH="$PWD;$PWD/src"',
              "python -B -m hypnotrust.studio.full_night run",
              'python -B -m hypnotrust.studio.cohort_analysis --output "../HT-P3-003 Cohort Results"',
              "```", "", "manifest.json · cohort_summary.json · coverage.csv · delta_uv2.pdf · relative_delta.pdf"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--half-window", type=int, default=60)
    parser.add_argument("--k", nargs="+", type=int, default=STABILITY)
    args = parser.parse_args(argv)
    result = run(Registry(args.root), args.output, stability=args.k, half_window=args.half_window,
                 invocation=sys.argv[1:] if argv is None else argv)
    print(json.dumps({k: v for k, v in result.items() if k != "window_counts"}, ensure_ascii=False))
    return int(result["recordings"] != len(DEVELOPMENT_NIGHTS))


if __name__ == "__main__":
    raise SystemExit(main())
