"""Matched descriptive contrasts of the published Phase III development trajectories."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from .cohort_analysis import (
    CHANNELS, DESIGN, DIRECTIONS, METRICS, STABILITY, file_digest_path, private_output, write_csv, write_json,
)
from .review_experiment import revision_manifest
from .sleep_edf import DEVELOPMENT_NIGHTS


SCHEMA = "ht-n2n3-extension/1"
PRE = frozenset(range(-30, -9, 5))
POST = frozenset(range(10, 31, 5))
SENSITIVITIES = ("all", "quality_clear")


def _sources(manifest: dict) -> set[tuple[str, int]]:
    if manifest["configuration"]["method"] != DESIGN or tuple(manifest["configuration"]["k"]) != STABILITY:
        raise ValueError("n2n3_invalid_source_method")
    by_identity = {(source.participant, source.night): source for source in DEVELOPMENT_NIGHTS}
    seen = set()
    for row in manifest["sources"]:
        identity = row["participant"], row["night"]
        source = by_identity.get(identity)
        if (identity in seen or source is None or row["psg_sha256"] != source.psg.digest
                or row["annotation_sha256"] != source.hypnogram.digest):
            raise ValueError("outside_development")
        seen.add(identity)
    if not seen:
        raise ValueError("review_no_development_sources")
    return seen


def recording_changes(rows, expected: set[tuple[str, int]]) -> tuple[list[dict], int]:
    tracks = defaultdict(dict)
    for row in rows:
        identity = row["participant"], int(row["night"])
        if identity not in expected:
            raise ValueError("outside_development")
        condition = (int(row["k"]), row["sensitivity"], row["direction"], row["channel"])
        if (condition[0] not in STABILITY or condition[1] not in SENSITIVITIES
                or condition[2] not in DIRECTIONS or condition[3] not in CHANNELS):
            raise ValueError("n2n3_invalid_source_method")
        offset = int(row["relative_s"])
        if offset not in PRE | POST:
            continue
        key = (*identity, *condition)
        values = {name: float(row[name]) for name in METRICS}
        support = int(row["transitions"])
        if (offset in tracks[key] or support <= 0 or not all(math.isfinite(x) for x in values.values())
                or values["delta_uv2"] < 0 or not 0 <= values["relative_delta"] <= 1 + 1e-8):
            raise ValueError("n2n3_invalid_cell")
        tracks[key][offset] = values | {"transitions": support}
    changes = []
    for key, offsets in sorted(tracks.items()):
        if set(offsets) != PRE | POST:
            continue
        values = {metric: mean(offsets[t][metric] for t in POST) - mean(offsets[t][metric] for t in PRE)
                  for metric in METRICS}
        changes.append(dict(zip(("participant", "night", "k", "sensitivity", "direction", "channel"), key)) | values |
                       {"minimum_transitions_pre": min(offsets[t]["transitions"] for t in PRE),
                        "minimum_transitions_post": min(offsets[t]["transitions"] for t in POST)})
    possible = len(expected) * len(STABILITY) * len(SENSITIVITIES) * len(DIRECTIONS) * len(CHANNELS)
    return changes, possible - len(changes)


DIMENSIONS = ("k", "sensitivity", "direction", "channel")


def participant_changes(changes: list[dict]) -> list[dict]:
    tracks = defaultdict(list)
    for row in changes:
        tracks[(row["participant"], *(row[k] for k in DIMENSIONS))].append(row)
    return [dict(zip(("participant", *DIMENSIONS), key)) |
            {metric: mean(r[metric] for r in rows) for metric in METRICS} |
            {"matched_nights": len(rows)} for key, rows in sorted(tracks.items())]


def contrasts(changes: list[dict]) -> list[dict]:
    """Pair within-night cells before averaging, except exact paired nights."""
    lookup = {(r["participant"], r["night"], *(r[k] for k in DIMENSIONS)): r for r in changes}
    pairs = []
    for row in changes:
        person, night, k, qa, direction, channel = (
            row["participant"], row["night"], *(row[key] for key in DIMENSIONS))
        options = []
        if channel == CHANNELS[0]:
            options.append(("channel_f_p", (person, night, k, qa, direction, CHANNELS[1]), direction, "paired", -1))
        if direction == DIRECTIONS[0]:
            options.append(("direction_sum", (person, night, k, qa, DIRECTIONS[1], channel), "paired", channel, 1))
        if night == 2:
            options.append(("night_2_1", (person, 1, k, qa, direction, channel), direction, channel, -1))
        if qa == "quality_clear":
            options.append(("qa_clear_all", (person, night, k, "all", direction, channel), direction, channel, -1))
        for name, match, label_direction, label_channel, sign in options:
            if other := lookup.get(match):
                scope = {"contrast": name, "participant": person, "night": night, "k": k, "sensitivity": qa,
                         "direction": label_direction, "channel": label_channel}
                pairs.append(scope | {metric: row[metric] + sign * other[metric] for metric in METRICS})
    return pairs


def participant_contrasts(pairs):
    axes = ("contrast", "participant", *DIMENSIONS)
    grouped = defaultdict(list)
    for row in pairs:
        grouped[tuple(row[k] for k in axes)].append(row)
    return [dict(zip(axes, key)) | {metric: mean(row[metric] for row in rows) for metric in METRICS} |
            {"matched_pairs": len(rows)} for key, rows in sorted(grouped.items())]


def describe_people(rows: list[dict], columns: tuple[str, ...]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in columns)].append(row)
    summaries = []
    for key, members in sorted(grouped.items()):
        result = dict(zip(columns, key)) | {"participants": len(members)}
        for metric in METRICS:
            values = [row[metric] for row in members]
            for label, estimate in zip(("min", "q25", "median", "q75", "max"), np.quantile(values, [0,.25,.5,.75,1])):
                result[metric + "_" + label] = float(estimate)
            result[metric + "_mean"] = mean(values)
        summaries.append(result)
    return summaries


def _figures(output, people, pair_rows):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    palette = {"all": "#23588a", "quality_clear": "#a65b22"}
    fig = Figure(figsize=(10.8, 6.6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    for i, channel in enumerate(CHANNELS):
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            for q, quality in enumerate(SENSITIVITIES):
                for d, direction in enumerate(DIRECTIONS):
                    rows = [r for r in people if r["channel"] == channel and r["direction"] == direction
                            and r["sensitivity"] == quality]
                    factor = 100 if metric == "relative_delta" else 1
                    for k in STABILITY:
                        points = [r[metric] * factor for r in rows if r["k"] == k]
                        if points:
                            x = k + (d * 2 + q - 1.5) * 0.13
                            lo, mid, hi = np.quantile(points, [.25,.5,.75])
                            ax.scatter([x] * len(points), points, color=palette[quality], marker="o" if d == 0 else "^",
                                       alpha=.27, s=12)
                            ax.errorbar(x, mid, yerr=[[mid-lo], [hi-mid]], capsize=3, color=palette[quality],
                                        marker="o" if d == 0 else "^", linewidth=1.6,
                                        label=f"{direction} · {quality}" if i == 0 and j == 0 and k == 1 else None)
            ax.axhline(0, color="#565e67", linewidth=.8)
            ax.set(xticks=STABILITY, xlabel="Stability k", title=channel,
                   ylabel="Change in delta power (µV²)" if j == 0 else "Change in relative delta (percentage points)")
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.suptitle("Development cohort · Participant changes around annotated N2↔N3\nPoints: participants · bars: empirical interquartile range")
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"participant_deltas.{suffix}", dpi=300)

    names = {"channel_f_p": "Fpz-Cz minus Pz-Oz", "direction_sum": "Signed directional sum",
             "night_2_1": "Night 2 minus night 1", "qa_clear_all": "Quality-clear minus all"}
    figure = Figure(figsize=(11.1, 7.0), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).flat
    for ax, (name, title) in zip(axes, names.items()):
        qa = "quality_clear" if name == "qa_clear_all" else "all"
        chosen = [r for r in pair_rows if r["contrast"] == name and r["sensitivity"] == qa and r["k"] == 3]
        by_label = defaultdict(list)
        for row in chosen:
            by_label[" · ".join(x for x in (row["direction"], row["channel"]) if x != "paired")].append(row["delta_uv2"])
        for i, (label, values) in enumerate(sorted(by_label.items())):
            lo, mid, hi = np.quantile(values, [.25,.5,.75])
            ax.scatter(values, [i] * len(values), s=15, color="#107d6e", alpha=.35)
            ax.errorbar(mid, i, xerr=[[mid-lo], [hi-mid]], marker="o", capsize=3, color="#107d6e")
        ax.axvline(0, color="#565e67", linewidth=.8, linestyle=":")
        ax.set(yticks=list(range(len(by_label))), yticklabels=sorted(by_label), title=title,
               xlabel="Matched participant contrast (µV²)")
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Annotated N2↔N3, k=3 · Paired descriptive contrasts")
    for suffix in ("pdf", "png"):
        figure.savefig(output / f"paired_contrasts.{suffix}", dpi=300)


def run(source_root: Path, output: Path) -> dict:
    source_root = source_root.expanduser().resolve()
    target = output.expanduser().resolve()
    if target == source_root or target.is_relative_to(source_root) or source_root.is_relative_to(target):
        raise ValueError("n2n3_separate_output")
    reference = source_root / "manifest.json"
    table = source_root / "per_recording.csv"
    manifest = json.loads(reference.read_text(encoding="utf-8"))
    identities = _sources(manifest)
    input_hashes = {path.name: file_digest_path(path) for path in (reference, table)}
    with table.open(encoding="utf-8-sig", newline="") as stream:
        changes, missing = recording_changes(csv.DictReader(stream), identities)
    if not changes:
        raise ValueError("n2n3_no_matched_windows")
    output = private_output(target)
    if (output / "manifest.json").exists():
        raise ValueError("review_output_exists")
    people = participant_changes(changes)
    night_pairs = contrasts(changes)
    pair_rows = participant_contrasts(night_pairs)
    main = describe_people(people, DIMENSIONS)
    pair = describe_people(pair_rows, ("contrast", *DIMENSIONS))
    for name, rows in (("recording_changes", changes), ("participant_changes", people), ("night_contrasts", night_pairs),
                       ("participant_contrasts", pair_rows), ("development_summary", main), ("contrast_summary", pair)):
        write_csv(output / f"{name}.csv", rows)
    _figures(output, people, pair_rows)
    summary = {"schema": SCHEMA, "participants": len({r["participant"] for r in people}),
               "recordings": len({(r["participant"],r["night"]) for r in changes}),
               "authorized_recordings": len(identities), "unavailable_recording_cells": missing,
               "primary_scope": "descriptive_in_sample_reference_only",
               "k3": [row for row in main if row["k"] == 3], "paired_k3": [row for row in pair if row["k"] == 3]}
    write_json(output / "summary.json", summary)
    write_json(output / "manifest.json", summary |
               revision_manifest(("n2n3_extension.py", "cohort_analysis.py")) |
               {"source": str(source_root), "input_sha256": input_hashes,
                "original_code_sha256": manifest["code_sha256"],
                "source_method": manifest["configuration"], "before_centers_s": sorted(PRE),
                "after_centers_s": sorted(POST), "stability": STABILITY, "quality_sensitivity": SENSITIVITIES,
                "aggregation": "recording delta, within-night pairing where applicable, equal nights per participant",
                "uncertainty": "participant median and empirical quartiles and range"})
    lines = ["# N2↔N3. Вариация и съпоставени разлики", "",
             f"{summary['participants']} участници и {summary['recordings']} записа. "
             f"Липсват {missing} от възможните клетки на ниво запис.",
             "Пет центъра преди и пет след събитието определят всяка разлика. "
             "Каналите, посоките и QA се съпоставят в една нощ. Нощ 2 се съпоставя с нощ 1 за същия участник.",
             "Линиите показват медианата и емпиричните квартили на участниците. Епохите, прозорците и нощите са зависими.",
             "", "| k=3, всички допустими прозорци | Вид | n | Медиана µV² | Q25–Q75 µV² |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in summary["k3"]:
        if row["sensitivity"] == "all":
            lines.append(f"| {row['channel']} | {row['direction']} | {row['participants']} | "
                         f"{row['delta_uv2_median']:.2f} | {row['delta_uv2_q25']:.2f}–{row['delta_uv2_q75']:.2f} |")
    lines += ["", "Кохортата е развойна. Интерквартилният диапазон описва разпределението на участниците."]
    (output / "report_bg.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source, args.output)
    print(json.dumps({key: value for key, value in result.items() if not key.endswith("k3")}, ensure_ascii=False))
    return int(result["recordings"] < result["authorized_recordings"])


if __name__ == "__main__":
    raise SystemExit(main())
