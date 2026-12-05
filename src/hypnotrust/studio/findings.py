"""Normalize immutable evidence for local human review and build related interval groups."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from .cohort_analysis import verified_annotations
from .i18n import translate
from .registry import Registry, default_root
from .signal_io import open_edf, read_window
from .sleep import recording_annotations
from .sleep_edf import approved_night
from .staging_cache import approved_path

CATEGORIES = ("signal_quality", "technical_artifact", "spectral_deviation", "temporal_deviation",
              "stage_uncertainty", "unusual_transition", "sleep_architecture", "respiratory_observation")
REVIEW_KINDS = ("quality", "deviations", "staging", "observations")
RESPIRATORY_KINDS = {"Airflow", "Thoracic", "Abdominal", "Respiratory", "SpO2"}
OBSERVATION_REVISION = "studio-observations/1"


def _category(method: str) -> str:
    if method in {"invalid", "flatline"}:
        return "signal_quality"
    if method in {"deviation_relative_delta", "deviation_band_entropy"}:
        return "spectral_deviation"
    if method.startswith("deviation_"):
        return "temporal_deviation"
    field = {"uncertain_prediction": "stage_uncertainty", "annotated_stage_reversal": "unusual_transition",
             "longest_n3": "sleep_architecture", "respiratory_sample": "respiratory_observation"}
    return field.get(method, "technical_artifact")


def _candidate(channel, start, end, method, value, threshold, severity="review"):
    return {"channel": channel, "start": start, "end": end, "method": method,
            "value": value, "threshold": threshold, "severity": severity}


def _runs(epochs: list[dict]):
    for _, block in groupby(enumerate(epochs), key=lambda row: row[1]["start"] - 30 * row[0]):
        series = []
        for stage, group in groupby((row for _, row in block), key=lambda row: row["stage"]):
            batch = list(group)
            series.append((stage, batch[0]["start"], batch[-1]["start"] + 30))
        yield series


def reference_events(epochs: list[dict]) -> list[dict]:
    n3 = []
    events = []
    for series in _runs(epochs):
        n3.extend((start, end) for stage, start, end in series if stage == "N3")
        for a, b, c in zip(series, series[1:], series[2:]):
            if a[0] == c[0] and {a[0], b[0]} == {"N2", "N3"} and b[2] - b[1] <= 60:
                events.append(_candidate(-1, b[1], b[2], "annotated_stage_reversal", b[2] - b[1],
                                         {"limit": 60, "unit": "s", "operator": "≤", "source": "annotated",
                                          "reference": "reference_stage_runs", "sequence": [a[0], b[0], c[0]]}))
    if n3:
        start, end = max(n3, key=lambda span: span[1] - span[0])
        events.append(_candidate(-1, start, end, "longest_n3", end - start,
                                 {"limit": None, "unit": "s", "source": "annotated",
                                  "reference": "reference_stage_runs", "n3_runs": len(n3)}, "informational"))
    return events


def ensure_observations(registry: Registry, recording: dict) -> str:
    night = approved_night(recording)
    if recording["dataset"] == "sleep_edf" and night is None:
        raise ValueError("outside_development")
    identifier = recording["id"]
    path = approved_path(registry, recording) if night else registry.raw_path(identifier)
    edf = open_edf(path)
    if night:
        label = verified_annotations(registry, recording)
        epoch_source = {"reference_revision": label["id"], "annotation_sha256": label["digest"]}
        epochs = label["epochs"]
    else:
        label = recording_annotations(registry, identifier, edf=edf)
        epoch_source = label["provenance"]
        epochs = label["epochs"]
    end = min(30.0, recording["duration"])
    config = {"definitions": OBSERVATION_REVISION, "recording_sha256": recording["digest"],
              "reference": epoch_source, "reversal_limit_s": 60, "respiratory_sample_s": [0, end]}
    revision = uuid5(NAMESPACE_URL, identifier + json.dumps(config, sort_keys=True)).hex
    events = reference_events(epochs)
    for channel in recording["channels"]:
        if channel["kind"] not in RESPIRATORY_KINDS:
            continue
        reading = read_window(edf, channel, 0, end)
        valid = np.isfinite(reading.values)
        if channel["kind"] == "SpO2":
            if reading.unit != "%":
                continue
            valid &= (reading.values > 0) & (reading.values <= 100)
        measured = reading.values[valid]
        if measured.size:
            events.append(_candidate(channel["index"], 0, end, "respiratory_sample", float(np.median(measured)),
                                     {"limit": None, "unit": reading.unit or "EDF native",
                                      "reference": "respiratory_measurement_only", "valid_samples": int(valid.sum()),
                                      "sample_fraction": float(valid.mean()),
                                      "minimum": float(measured.min()), "maximum": float(measured.max())},
                                     "informational"))
    with registry.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT id FROM analyses WHERE id=?", (revision,)).fetchone():
            registry.insert_analysis(db, revision, identifier, "observations", config,
                                     {"event_count": len(events)}, events)
    return revision


def findings(registry: Registry, recording: dict, analysis_ids: dict | None = None, *,
             event_ids: tuple[str, ...] | None = None, include_config: bool = True) -> list[dict]:
    with registry.connect() as db:
        if analysis_ids is None:
            rows = db.execute("""SELECT id,kind,settings,created FROM (
                SELECT id,kind,settings,created,ROW_NUMBER() OVER (PARTITION BY kind ORDER BY created DESC,id) AS pos
                FROM analyses WHERE recording=? AND status='complete'
                AND kind IN ('quality','deviations','staging','observations')) WHERE pos=1""", (recording["id"],))
        else:
            ids = tuple(analysis_ids[k] for k in REVIEW_KINDS if k in analysis_ids)
            placeholders = ",".join("?" for _ in ids)
            rows = db.execute("SELECT id,kind,settings,created FROM analyses WHERE recording=? "
                              f"AND status='complete' AND id IN ({placeholders})", (recording["id"], *ids))
        analyses = [dict(row) for row in rows]
        for analysis in analyses:
            if analysis["kind"] == "staging":
                serialized = db.execute("SELECT json_extract(result,'$.input_channels') FROM analyses WHERE id=?",
                                        (analysis["id"],)).fetchone()[0]
                analysis["model_channels"] = ", ".join(json.loads(serialized)) if serialized else "stage_window"
    channels = {row["index"]: row["label"] for row in recording["channels"]}
    result = []
    for analysis in analyses:
        config = json.loads(analysis["settings"])
        for event in registry.events(analysis["id"], event_ids):
            category = _category(event["method"])
            detail = event["threshold"]
            reference = {
                "scope": config.get("coverage", {}).get("baseline_scope"),
                "stage": detail.get("stage"), "median": detail.get("median", detail.get("baseline")),
                "mad": detail.get("mad"), "rule": detail.get("reference"),
                "source": detail.get("source", "predicted" if category == "stage_uncertainty" else None),
            }
            if category == "stage_uncertainty":
                reference["rule"] = "confidence_queue_reference"
            elif reference["rule"] is None:
                if detail.get("median") is not None:
                    reference["rule"] = "eligible_window_median_and_mad"
                elif detail.get("baseline") is not None:
                    reference["rule"] = "window_variance_median"
                else:
                    reference["rule"] = "configured_threshold"
            priority = ("informational" if event["severity"] == "informational" else
                        "priority_high" if event["method"] in {"invalid", "flatline", "clipping"} else "review")
            row = event | {"participant": recording["participant"], "recording": recording["id"],
                "source": analysis["kind"], "category": category,
                "reference": {k: v for k, v in reference.items() if v is not None},
                "channel_index": event["channel"],
                "channel": channels.get(event["channel"], analysis.get("model_channels", "stage_window")),
                "unit": detail.get("measured_unit", detail.get("unit")),
                "score": event["value"], "value": detail.get("measured", event["value"]),
                "priority": priority, "limitations": "finding_limit_" + category}
            if include_config:
                row["analysis_config"] = config
            result.append(row)
    return sorted(result, key=lambda row: (row["start"], row["channel"], row["method"], row["id"]))


def explanation(row: dict, language: str) -> str:
    def t(key, **data):
        return translate(language, key, **data)

    detail = row["threshold"]
    value = f"{row['value']:.5g}" if row["value"] is not None else "—"
    text = t("finding_measurement", method=t(row["method"]), channel=t(row["channel"]),
             value=value, unit=t(row["unit"] or ""), start=f"{row['start']:.3f}", end=f"{row['end']:.3f}")
    if "sequence" in detail:
        text += " " + t("finding_transition_context", sequence=" → ".join(detail["sequence"]))
    if detail.get("limit") is not None:
        text += " " + t("finding_threshold", limit=f"{detail['limit']:.5g}", unit=t(detail.get("unit", "")))
    if detail.get("median") is not None:
        text += " " + t("finding_median", median=f"{detail['median']:.5g}", mad=f"{detail['mad']:.5g}",
                        unit=t(row["unit"] or ""), score=f"{row['score']:+.3g}")
    if detail.get("baseline") is not None:
        text += " " + t("finding_variance_reference", median=f"{detail['baseline']:.5g}")
    if detail.get("valid_samples") is not None:
        text += " " + t("finding_resp_context", minimum=f"{detail['minimum']:.5g}", maximum=f"{detail['maximum']:.5g}",
                        n=detail["valid_samples"], percent=f"{100*detail['sample_fraction']:.1f}")
    return text + " " + t(row["limitations"])


def group_findings(rows: list[dict]) -> list[dict]:
    signal_categories = set(CATEGORIES[:4])
    tracks = defaultdict(list)
    for row in rows:
        family = "signal" if row["category"] in signal_categories else row["category"]
        tracks[(row["recording"], row["channel_index"], family)].append(row)
    result = []
    for members in tracks.values():
        members.sort(key=lambda row: (row["start"], row["end"], row["id"]))
        current = None
        for row in members:
            if current is None or row["start"] >= current["end"]:
                current = {"recording": row["recording"], "channel_index": row["channel_index"],
                           "start": row["start"], "end": row["end"], "evidence": []}
                result.append(current)
            current["end"] = max(current["end"], row["end"])
            current["evidence"].append(row)
    for group in result:
        group["id"] = uuid5(NAMESPACE_URL, "finding-group:" +
                             ":".join(sorted(row["id"] for row in group["evidence"]))).hex
    return sorted(result, key=lambda row: (row["start"], row["end"], row["id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-development", required=True, action="store_true")
    args = parser.parse_args()
    registry = Registry(default_root())
    total, errors = Counter(), 0
    if args.all_development:
        for record in sorted((r for r in registry.recordings() if approved_night(r)),
                             key=lambda r: (r["participant"], r["night"])):
            try:
                ensure_observations(registry, record)
                total.update(row["category"] for row in findings(registry, record))
            except (OSError, ValueError) as error:
                print(record["participant"], record["night"], type(error).__name__, str(error))
                errors += 1
    print(json.dumps({"findings": {key: total[key] for key in CATEGORIES}, "errors": errors}))
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
