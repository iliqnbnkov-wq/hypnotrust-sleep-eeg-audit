"""Deterministic, local evidence-grounded exports."""

from __future__ import annotations

import csv
from html import escape
from io import StringIO
import json
from statistics import mean

from .i18n import translate
from .sleep import stage_summary, uncertainty_events

SCHEMA_VERSION = "hypnotrust-studio-report/1"
EVENT_FIELDS = ("recording", "analysis", "source", "method", "channel", "start",
                "end", "value", "threshold", "severity", "review_status", "review_notes")


def build_report(registry, recording: dict, annotated: dict | None = None) -> dict:
    analysis = registry.latest(recording["id"])
    by_channel = {c["index"]: c["label"] for c in recording["channels"]}
    findings = []
    for kind in ("quality", "deviations"):
        if kind in analysis:
            for event in registry.events(analysis[kind]["id"]):
                findings.append(event | {"recording": recording["id"], "source": kind,
                                        "channel": by_channel.get(event["channel"], "unknown_channel")})
    staging = analysis.get("staging")
    predictions = staging["result"] if staging else None
    if predictions:
        inputs = ", ".join(predictions.get("input_channels", [])) or "stage_window"
        events = registry.events(staging["id"]) or uncertainty_events(predictions)
        for event in events:
            findings.append({"review_status": "unreviewed", "review_notes": None, **event,
                             "recording": recording["id"], "analysis": staging["id"],
                             "source": "predicted", "channel": inputs})
    summaries = {}
    for value in (annotated, predictions):
        if value and value["epochs"]:
            durations, transitions = stage_summary(value["epochs"])
            summaries[value["source"]] = {"durations": durations, "transitions": transitions}
            if "provenance" in value:
                summaries[value["source"]]["provenance"] = value["provenance"]
    uncertainty = None
    if predictions and predictions["epochs"]:
        epoch_rows = predictions["epochs"]
        uncertainty = {
            "mean_confidence": mean(row["confidence"] for row in epoch_rows),
            "mean_entropy": mean(row["entropy"] for row in epoch_rows),
            "review_epochs": sum(bool(row["review"]) for row in epoch_rows),
        }
    evidence = {}
    for kind, entry in analysis.items():
        result = entry["result"]
        # Window-level quality feature arrays and epoch vectors have dedicated exports.
        exclude = {"features"} if kind == "quality" else {"epochs"} if kind == "staging" else set()
        evidence[kind] = {"id": entry["id"], "created": entry["created"], "settings": entry["settings"],
                          "result": {k: v for k, v in result.items() if k not in exclude}}
    missing = [k for k in ("spectral", "quality", "deviations") if k not in evidence]
    if not summaries:
        missing.append("sleep")
    if uncertainty is None:
        missing.append("uncertainty")
    provenance = {k: recording[k] for k in ("id", "participant", "cohort", "dataset", "duration",
                                               "channels", "digest", "created")}
    if recording.get("source_key"):
        provenance.update(source_key=recording["source_key"], night=recording["night"])
    return {
        "schema": SCHEMA_VERSION,
        "recording": provenance,
        "stages": summaries, "uncertainty": uncertainty, "analyses": evidence,
        "findings": sorted(findings, key=lambda row: (row["start"], row["channel"], row["method"])),
        "missing": missing,
    }


def json_report(report: dict, language: str) -> bytes:
    return json.dumps(report | {
        "language": language,
        "limitations": translate(language, "report_limits"),
        "review_actions": [translate(language, "inspect_flags"), translate(language, "finish_missing")],
    }, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _safe_csv_cell(value):
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + value
    return value


def findings_csv(report: dict, language: str) -> bytes:
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow([translate(language, k) for k in EVENT_FIELDS])
    for event in report["findings"]:
        row = dict(event)
        for key in ("source", "method", "severity", "review_status"):
            row[key] = translate(language, event[key])
        writer.writerow([_safe_csv_cell(row.get(k)) for k in EVENT_FIELDS])
    return stream.getvalue().encode("utf-8-sig")


def results_csv(rows: list[dict]) -> bytes:
    stream = StringIO()
    if rows:
        names = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({k: _safe_csv_cell(v) for k, v in row.items()} for row in rows)
    return stream.getvalue().encode("utf-8-sig")


def html_report(report: dict, language: str) -> bytes:
    def t(key, **data):
        return translate(language, key, **data)

    def shown(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return escape(f"{value:.5g}")
        if isinstance(value, (list, dict)):
            return escape(json.dumps(value, ensure_ascii=False, sort_keys=True))
        return escape(str(value))

    def table(headers, rows, translated=True):
        head = "".join(f"<th scope='col'>{shown(t(h) if translated else h)}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{shown(v)}</td>" for v in row) + "</tr>" for row in rows)
        return "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>"

    rec = report["recording"]
    body = [
        f"<h1>HypnoTrust Research Studio</h1><p>{shown(t('prototype'))}</p>",
        f"<h2>{shown(t('record_details'))}</h2>",
        table(("features", "value"), [
            (t("participant"), rec["participant"]), (t("recording"), rec["id"]),
            (t("dataset"), rec["dataset"]), (t("duration"), rec["duration"]),
            (t("digest"), rec["digest"]), (t("created"), rec["created"]),
            *(((t("night"), rec["night"]), (t("provenance"), rec["source_key"])) if "source_key" in rec else ()),
        ]),
        f"<p>{shown(t('synthetic_warning' if rec['dataset'] == 'synthetic' else 'research_data'))}</p>",
        f"<h2>{shown(t('channels'))}</h2>",
        table(("channel", "channel_kind", "fs", "unit"),
              [(c["label"], c["kind"], c["fs"], c["unit"]) for c in rec["channels"]]),
    ]
    for kind, evidence in report["analyses"].items():
        body.append(f"<h2>{shown(t(kind))}</h2>")
        if kind == "spectral":
            for value in evidence["result"].get("channels", []):
                body.append(f"<h3>{shown(value['label'])} · {shown(value['start'])}–{shown(value['end'])} s</h3>")
                body.append(table(("features", "value"), [(t(k), v) for k, v in value["measurements"].items()]))
        if kind == "quality":
            body.append(table(("features", "value"), [(t(k), v) for k, v in evidence["result"].items()]))
        if kind == "deviations":
            body.append(table(("features", "value"),
                              [(t(k), v) for k, v in evidence["result"].items() if k != "baselines"]))
        metadata = {k: v for k, v in evidence.items() if k != "result"}
        if kind == "staging":
            metadata["result"] = evidence["result"]
        body.append(f"<details><summary>{shown(t('provenance'))}</summary><pre>{shown(metadata)}</pre></details>")
    if report["stages"]:
        body.append(f"<h2>{shown(t('sleep'))}</h2><p>{shown(t('stage_pct_note'))}</p>")
        for source, value in report["stages"].items():
            body.append(f"<h3>{shown(t(source))}</h3>")
            if "provenance" in value:
                provenance = value["provenance"]
                body.append(f"<p>{shown(t(provenance['origin']))} "
                            f"{shown(provenance.get('sha256', ''))}</p>")
            body.append(table(("stage", "seconds", "percent"),
                              [(r["stage"], r["seconds"], r["percent"]) for r in value["durations"]]))
    if report["uncertainty"]:
        present = report["uncertainty"]
        body.append(f"<h2>{shown(t('uncertainty'))}</h2>")
        body.append(table(("confidence", "entropy", "review_queue"),
                          [(present["mean_confidence"], present["mean_entropy"], present["review_epochs"])]))
    review_count = sum(r["review_status"] in {"unreviewed", "expert"} for r in report["findings"])
    body.append(f"<h2>{shown(t('review_segments'))} · {review_count}</h2>")
    if report["findings"]:
        body.append(table(("event_type", "channel", "start", "end", "value", "threshold",
                           "severity", "review_status", "review_notes"),
                          [(t(e["method"]), t(e["channel"]), e["start"], e["end"], e["value"],
                            e["threshold"], t(e["severity"]), t(e["review_status"]), e["review_notes"])
                           for e in report["findings"]]))
    else:
        body.append(f"<p>{shown(t('no_events'))}</p>")
    body.extend([
        f"<h2>{shown(t('missing_information'))}</h2><p>{shown(', '.join(t(k) for k in report['missing']) or '—')}</p>",
        f"<h2>{shown(t('scientific_limits'))}</h2><p>{shown(t('report_limits'))}</p>",
        f"<h2>{shown(t('next_actions'))}</h2><ul><li>{shown(t('inspect_flags'))}</li><li>{shown(t('finish_missing'))}</li></ul>",
    ])
    style = """body{font:15px system-ui;color:#172d39;max-width:1050px;margin:40px auto;padding:0 20px}
h1,h2,h3{color:#164c45} h2{margin-top:32px} table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:8px;border:1px solid #d5e0e1;overflow-wrap:anywhere}
th{background:#e8f1f0} pre{white-space:pre-wrap} details{margin:12px 0}
"""
    lang = "bg" if language == "bg" else "en"
    return (
        f"<!doctype html><html lang='{lang}'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>HypnoTrust Research Studio</title><style>{style}</style></head>"
        f"<body>{''.join(body)}</body></html>"
    ).encode("utf-8")
