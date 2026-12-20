"""Deterministic, local evidence-grounded exports."""

from __future__ import annotations

import base64
from collections import Counter
import csv
from hashlib import file_digest
from html import escape
from io import StringIO
import json
from statistics import mean

from .scientific_integrity import analysis_coverage as _coverage, coverage_rows, fitting_membership
from .datasets import CHANNEL_KINDS
from .findings import REVIEW_KINDS, explanation, findings as collect_findings
from .i18n import translate
from .night_overview import METRIC_ROWS, UI_STAGES, night_report
from .report_figures import hypnogram, pdf_report, png, wave
from .report_integrity import PROVENANCE_SCHEMA, REPORT_SCHEMA, canonical_report_id, verify_report_integrity
from .review_capabilities import assess_capabilities
from .report_limits import report_limits_text
from .review_report import evidence_explanation, report_review, review_summary_fields, stage_label, stage_provenance_text
from .signal_io import open_edf, read_window
from .sleep import stage_summary
from .spectral import display_indices

SCHEMA_VERSION = REPORT_SCHEMA
EVENT_FIELDS = ("id", "participant", "recording", "analysis", "source", "category", "method", "channel", "start",
                "end", "value", "unit", "reference", "threshold", "priority", "review_status", "review_notes",
                "review_revision", "analysis_config", "explanation")
REPORT_METRIC_DEFINITIONS = {
    "analysis_coverage": "measured-channel-interval-union/2",
    "review_coverage": "recording-interval-union-30s-epochs/1",
    "stage_summary": "known-stage-denominator-contiguous-30s/1",
    "uncertainty_summary": "mean-confidence-entropy-and-flag-count/1",
}


def _stage_intervals(epochs: list[dict]) -> list[list]:
    intervals = []
    for row in epochs:
        start, stage = row["start"], row["stage"]
        if intervals and intervals[-1][1:] == [start, stage]:
            intervals[-1][1] = start + 30
        else:
            intervals.append([start, start + 30, stage])
    return intervals


def stage_corrections(predictions: dict | None, groups: list[dict]) -> tuple[dict | None, dict | None]:
    """Apply the latest expert stage per reviewed stage-uncertainty group to the predicted epochs.

    Returns a summary (one item per corrected group) and the expert-corrected stage series, or
    (None, None) when no group in the report scope carries a stage correction. The model's own
    prediction is never changed; the corrected series is a separate, labelled source.
    """
    if not predictions or not predictions.get("epochs"):
        return None, None
    model = {row["start"]: row["stage"] for row in predictions["epochs"]}
    current = dict(model)
    items = []
    for group in sorted(groups, key=lambda g: (g["start"], g["id"])):
        human = group.get("human_review") or {}
        stage = human.get("corrected_stage")
        if not stage:
            continue
        starts = sorted(s for s in model if s < group["end"] and s + 30 > group["start"])
        for start in starts:
            current[start] = stage
        items.append({"group": group["id"], "start": group["start"], "end": group["end"],
                      "model_stages": sorted({model[s] for s in starts}), "corrected_stage": stage,
                      "epochs": len(starts), "changed_epochs": sum(model[s] != stage for s in starts),
                      "decision": human.get("status"), "decision_revision": human.get("revision")})
    if not items:
        return None, None
    corrected_epochs = [{"start": start, "stage": current[start]} for start in sorted(current)]
    summary = {"definition": "latest expert stage per reviewed stage-uncertainty group, applied to every predicted "
                             "30 s epoch the group intersects; the model prediction itself is unchanged",
               "groups": len(items), "epochs": sum(i["epochs"] for i in items),
               "changed_epochs": sum(i["changed_epochs"] for i in items), "items": items}
    series = {"source": "corrected", "epochs": corrected_epochs,
              "provenance": {"origin": "expert_stage_corrections",
                             "revision": max(i["decision_revision"] or 0 for i in items),
                             "model_revision": predictions["provenance"]["revision"]}}
    return summary, series


def _selected_evidence(registry, recording, findings, order) -> tuple[list[dict], str | None]:
    candidates = sorted(findings, key=lambda row: (
        order.get(row.get("review_group"), len(order)),
        row["review_status"] not in {"unreviewed", "expert"}, row["start"], row["id"]))
    selected, categories = [], set()
    for row in candidates:
        if row["category"] not in categories:
            categories.add(row["category"])
            selected.append(row.copy())
        if len(selected) == 3:
            break
    if not selected:
        return selected, None
    try:
        source = registry.raw_path(recording["id"])
        with source.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != recording["digest"]:
                return selected, "report_source_changed"
        edf = open_edf(source)
    except (OSError, ValueError):
        return selected, "report_signal_evidence_unavailable"
    channels = {row["index"]: row for row in recording["channels"]}
    eeg = next((row for row in channels.values() if row["kind"] == "EEG"), None)
    for row in selected:
        channel = channels.get(row["channel_index"], eeg)
        if channel is None:
            continue
        start = max(0.0, row["start"] - 3)
        end = min(edf.duration, start + 24, row["end"] + 3)
        try:
            reading = read_window(edf, channel, start, end - start)
        except (OSError, ValueError):
            continue
        indices = display_indices(len(reading.values), 3000)
        row["trace"] = {"channel": channel["label"], "unit": reading.unit,
                        "time": reading.time[indices].tolist(),
                        "values": reading.values[indices].tolist()}
    unavailable = any("trace" not in row for row in selected)
    return selected, "report_signal_evidence_unavailable" if unavailable else None


def build_report(registry, recording: dict, annotated: dict | None = None, *, review_selection: dict | None = None,
                 reference_issue: str | None = None) -> dict:
    analysis = registry.latest(recording["id"], report_projection=True)
    revisions = {kind: item["id"] for kind, item in analysis.items() if kind in REVIEW_KINDS}
    review = report_review(registry, recording, revisions, review_selection)
    group_for_entry = {identifier: g["id"] for g in review["groups"] for identifier in g["evidence_ids"]}
    selected_ids = tuple(group_for_entry) if review_selection is not None else None
    findings = collect_findings(registry, recording, revisions, event_ids=selected_ids)
    for row in findings:
        row["review_group"] = group_for_entry.get(row["id"])
    staging = analysis.get("staging")
    predictions = staging["result"] if staging else None
    if predictions:
        provenance = predictions.get("provenance") or {}
        # Name the model and, for the Temporal V3 research model, its status and the staged window.
        model = {key: predictions[key] for key in ("model", "research_only", "v3_input") if key in predictions}
        predictions = predictions | {"provenance": provenance | model | {
            "origin": provenance.get("origin") or "saved_staging",
            "revision": staging["id"],
            "created": staging["created"],
        }}
    corrections, corrected = stage_corrections(predictions, review["groups"])
    summaries = {}
    for value in (annotated, predictions, corrected):
        if value and value["epochs"]:
            durations, transitions = stage_summary(value["epochs"])
            summaries[value["source"]] = {"durations": durations, "transitions": transitions,
                                          "hypnogram": _stage_intervals(value["epochs"])}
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
        exclude = {"features"} if kind == "quality" else {"epochs", "probabilities", "variants"} if kind == "staging" else set()
        evidence[kind] = {"id": entry["id"], "created": entry["created"], "settings": entry["settings"],
                          "result": {k: v for k, v in result.items() if k not in exclude}}
    missing = [k for k in ("spectral", "quality", "deviations") if k not in evidence]
    if not summaries:
        missing.append("sleep")
    if reference_issue:
        missing.append(reference_issue)
    if uncertainty is None:
        missing.append("uncertainty")
    order = {row["id"]: i for i, row in enumerate(review["groups"])}
    selected, waveform_issue = _selected_evidence(registry, recording, findings, order)
    if waveform_issue:
        missing.append(waveform_issue)
    provenance = {k: recording[k] for k in ("id", "participant", "cohort", "dataset", "duration",
                                               "channels", "digest", "created")}
    if recording.get("source_key"):
        provenance.update(source_key=recording["source_key"], night=recording["night"])
    return _stamp_report_provenance({
        "schema": SCHEMA_VERSION,
        "recording": provenance,
        "fitting_membership": fitting_membership(recording["digest"]),
        "stages": summaries, "stage_corrections": corrections, "uncertainty": uncertainty, "analyses": evidence,
        "night_overview": night_report(registry.history(recording["id"], 200),
                                       annotated["epochs"] if annotated else None),
        "coverage": _coverage(analysis, recording),
        "capabilities": assess_capabilities(registry, recording, revisions=revisions),
        "review": review,
        "findings": findings, "finding_counts": dict(sorted(Counter(row["category"] for row in findings).items())),
        "selected_evidence": selected,
        "unavailable_channels": [kind for kind in CHANNEL_KINDS if kind != "Other" and
                                 kind not in {channel["kind"] for channel in recording["channels"]}],
        "missing": missing,
    })


def _stamp_report_provenance(report: dict, *, captured_at: str | None = None) -> dict:
    review = report["review"]
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "mode": "immutable_snapshot" if captured_at is not None else "current_review",
        "recording": report["recording"]["id"],
        "recording_sha256": report["recording"]["digest"],
        "analysis_revisions": {kind: value["id"] for kind, value in report["analyses"].items()},
        "annotation_revision": report["stages"].get("annotated", {}).get("provenance", {}).get("revision"),
        "evidence_revisions": dict(review["source_revisions"]),
        "selected_group_ids": [group["id"] for group in review["groups"]],
        "decision_revision_cutoff": review["decision_revision_cutoff"],
        "decision_revisions": {
            group["id"]: (group["human_review"] or {}).get("revision") for group in review["groups"]
        },
        "event_decision_revisions": {
            event["id"]: event["review_revision"] for event in report["findings"] if event.get("review_revision") is not None
        },
        "metric_definitions": REPORT_METRIC_DEFINITIONS | {
            "grouping": review["grouping"]["revision"],
            "prioritization": review["prioritization"]["revision"],
        },
    }
    if captured_at is not None:
        provenance["captured_at"] = captured_at
    prepared = report | {"report_provenance": provenance}
    provenance["report_id"] = canonical_report_id(prepared)
    return prepared


def with_report_provenance(report: dict, *, captured_at: str) -> dict:
    """Freeze a verified prepared report in the capture workflow."""
    verify_report_integrity(report)
    return _stamp_report_provenance(report, captured_at=captured_at)


def json_report(report: dict, language: str, *, expected_report_id: str | None = None) -> bytes:
    verify_report_integrity(report, expected_report_id=expected_report_id)
    groups = {g["id"]: g for g in report["review"]["groups"]}
    return json.dumps(report | {
        "language": language,
        "findings": [row | {"explanation": evidence_explanation(row, groups, language) or explanation(row, language)}
                     for row in report["findings"]],
        "limitations": report_limits_text(report, language),
        "review_actions": [translate(language, "inspect_flags"), translate(language, "finish_missing")],
    }, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _safe_csv_cell(value):
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + value
    return value


def findings_csv(report: dict, language: str, *, expected_report_id: str | None = None) -> bytes:
    verify_report_integrity(report, expected_report_id=expected_report_id)
    def t(key):
        return translate(language, key)

    stream = StringIO()
    writer = csv.writer(stream)
    summary = review_summary_fields(report, language) | {
        "dataset": report["recording"]["dataset"],
        "digest": report["recording"]["digest"],
        "report_stage_provenance": {source: series["provenance"]
                                    for source, series in report["stages"].items() if "provenance" in series},
        "analysis_support": report["coverage"].get("details", []),
        "fitting_membership": report.get("fitting_membership", {}),
        "duration": report["recording"]["duration"], "analyzed_duration": report["coverage"]["analyzed_seconds"],
        "review_capabilities": {t("capability_" + key): {"status": t("capability_status_" + value["status"]),
                                "reasons": [t(reason) for reason in value["reasons"]]}
                                for key, value in report["capabilities"]["checks"].items()},
        "review_method_configuration": {key: report["review"][key]
                                       for key in ("grouping", "prioritization", "source_revisions", "filters")},
        "report_review_mode": t("report_" + report["report_provenance"]["mode"]),
        "report_export_provenance": report["report_provenance"],
        "missing_information": ", ".join(t(reason) for reason in report["missing"]),
        "scientific_limits": report_limits_text(report, language),
    }
    group_fields = ("review_group", "review_rank", "review_group_decision", "review_group_notes", "review_correction",
                    "review_corrected_stage")
    fields = ("review_row_type", *EVENT_FIELDS, *group_fields, *summary)
    writer.writerow([t(k) for k in fields])
    header = summary | {"review_row_type": t("review_summary_row"), "recording": report["recording"]["id"],
                        "participant": report["recording"]["participant"]}
    writer.writerow([_safe_csv_cell(header.get(k)) for k in fields])
    groups = {g["id"]: g for g in report["review"]["groups"]}
    for event in report["findings"]:
        row = dict(event)
        for key in ("source", "method", "category", "priority", "review_status"):
            row[key] = t(event[key])
        row["review_row_type"] = t("review_evidence_row")
        group = groups.get(event.get("review_group"))
        row["explanation"] = evidence_explanation(event, groups, language) or explanation(event, language)
        if group:
            human = group["human_review"] or {}
            row.update(review_rank=group["priority"]["value"], review_group_notes=human.get("notes"),
                       review_group_decision=t("review_state_" + group["review_status"]),
                       review_correction=human.get("correction"),
                       review_corrected_stage=t(human["corrected_stage"]) if human.get("corrected_stage") else None)
        writer.writerow([_safe_csv_cell(row.get(k)) for k in fields])
    return stream.getvalue().encode("utf-8-sig")


def results_csv(rows: list[dict]) -> bytes:
    stream = StringIO()
    if rows:
        names = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({k: _safe_csv_cell(v) for k, v in row.items()} for row in rows)
    return stream.getvalue().encode("utf-8-sig")


def html_report(report: dict, language: str, *, expected_report_id: str | None = None) -> bytes:
    verify_report_integrity(report, expected_report_id=expected_report_id)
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

    def figure(image, label):
        data = base64.b64encode(image).decode("ascii")
        return f"<figure><img alt='{shown(label)}' src='data:image/png;base64,{data}'></figure>"

    def offline_plot(label, draw, fallback=""):
        try:
            return figure(png(draw), label)
        except ImportError:
            return fallback

    rec = report["recording"]
    body = [
        f"<h1>HypnoTrust Research Studio</h1><p>{shown(t('prototype'))}</p>",
        f"<h2>{shown(t('record_details'))}</h2>",
        table(("features", "value"), [
            (t("participant"), rec["participant"]), (t("recording"), rec["id"]),
            (t("dataset"), rec["dataset"]), (t("duration"), rec["duration"]),
            (t("analyzed_duration"), f"{report['coverage']['analyzed_seconds']:.2f} s"),
            (t("recording_coverage"), f"{report['coverage']['coverage_percent']:.2f} %"),
            (t("digest"), rec["digest"]), (t("created"), rec["created"]),
            *(((t("night"), rec["night"]), (t("provenance"), rec["source_key"])) if "source_key" in rec else ()),
        ]),
        f"<p>{shown(t('synthetic_warning' if rec['dataset'] == 'synthetic' else 'research_data'))}</p>",
        f"<h2>{shown(t('channels'))}</h2>",
        table(("channel", "channel_kind", "fs", "unit"),
              [(c["label"], t(c["kind"]), c["fs"], c["unit"]) for c in rec["channels"]]),
        f"<p>{shown(t('missing_kinds'))} · "
        f"{shown(', '.join(t(v) for v in report['unavailable_channels']) or '—')}</p>",
        table(("kind", "analyzed_seconds"), [(t(k), v) for k, v in report["coverage"]["by_method_seconds"].items()]),
    ]
    if "details" in report["coverage"]:
        rows = list(coverage_rows(report["coverage"], t))
        body.append(table(rows[0].keys(), [r.values() for r in rows], translated=False))
    if "fitting_membership" in report:
        for purpose, item in report["fitting_membership"].items():
            body.append(f"<p>{shown(t(purpose + '_membership'))}: {shown(t(item['stratum']))}</p>")
        body.append(f"<p>{shown(t('in_sample_risk'))}</p>")
    review = report["review"]
    groups = {g["id"]: g for g in review["groups"]}
    provenance = report["report_provenance"]
    body.append(f"<h2>{shown(t('review_report_scope'))}</h2>")
    body.append(f"<p><strong>{shown(t('report_' + provenance['mode']))}</strong></p>")
    body.append(f"<details><summary>{shown(t('report_export_provenance'))}</summary>"
                f"<pre>{shown(provenance)}</pre></details>")
    body.append(table(("features", "value"), [(t(k), v) for k, v in review_summary_fields(report, language).items()]))
    if review["scope"] == "review_selected_only":
        body.append(f"<p>{shown(t('review_scope_selected_note'))}</p>")
    body.append(f"<h2>{shown(t('review_capabilities'))}</h2>" +
                table(("kind", "status", "review_reasons"),
                      [(t("capability_" + key), t("capability_status_" + item["status"]),
                        ", ".join(t(reason) for reason in item["reasons"]))
                       for key, item in report["capabilities"]["checks"].items()]))
    if groups:
        body.append("<details><summary>" + shown(t("review_selected_groups")) + "</summary>" +
                    table(("id", "start", "end", "review_lane", "review_rank", "review_group_decision", "review_group_notes",
                           "review_correction", "review_corrected_stage"),
                          [(g["id"], g["start"], g["end"], t("review_lane_" + g["lane"]), g["priority"]["value"],
                            t("review_state_" + g["review_status"]), (g["human_review"] or {}).get("notes"),
                            (g["human_review"] or {}).get("correction"),
                            t(stage) if (stage := (g["human_review"] or {}).get("corrected_stage")) else None)
                           for g in groups.values()]) + "</details>")
    body.append(f"<details><summary>{shown(t('review_method_configuration'))}</summary>"
                f"<pre>{shown({key: review[key] for key in ('grouping','prioritization','source_revisions','filters')})}</pre></details>")
    for kind, evidence in report["analyses"].items():
        body.append(f"<h2>{shown(t(kind))}</h2>")
        if kind == "spectral":
            for value in evidence["result"].get("channels", []):
                body.append(f"<h3>{shown(value['label'])} · {shown(value['start'])}–{shown(value['end'])} s</h3>")
                body.append(table(("features", "value"), [(t(k), v) for k, v in value["measurements"].items()]))
            if bands := evidence["result"].get("bands"):
                names = {ch["index"]: ch["label"] for ch in rec["channels"]}
                body.append(table(("channel", "band", "kind", "unit", "window_count", "median"),
                                  [(names.get(r["channel"], "—"), t(r["band"]), t(r["metric"]), r["unit"],
                                    r["windows"], r["median"]) for r in bands]))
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
            label = stage_label(source, value, language)
            body.append(f"<h3>{shown(label)}</h3>")
            body.append(offline_plot(label + " · " + t("hypnogram"),
                                     lambda axis: hypnogram(axis, value["hypnogram"], t("elapsed"), language),
                                     table(("start", "end", "stage"),
                                           [(a, b, t(stage)) for a, b, stage in value["hypnogram"]])))
            if "provenance" in value:
                body.append(f"<pre>{shown(stage_provenance_text(value['provenance'], language))}</pre>")
            body.append(table(("stage", "seconds", "percent"),
                              [(t(r["stage"]), r["seconds"], r["percent"]) for r in value["durations"]]))
    if corrections := report.get("stage_corrections"):
        body.append(f"<h2>{shown(t('report_stage_corrections'))}</h2><p>"
                    f"{shown(t('report_stage_corrections_note', groups=corrections['groups'], epochs=corrections['epochs'], changed=corrections['changed_epochs']))}</p>")
        body.append(table(("start", "end", "report_model_stage", "review_corrected_stage", "report_corrected_epochs",
                           "report_changed_epochs", "review_group_decision"),
                          [(i["start"], i["end"], ", ".join(t(s) for s in i["model_stages"]), t(i["corrected_stage"]),
                            i["epochs"], i["changed_epochs"],
                            t("review_state_" + i["decision"]) if i["decision"] else None)
                           for i in corrections["items"]]))
    if report["uncertainty"]:
        present = report["uncertainty"]
        body.append(f"<h2>{shown(t('uncertainty'))}</h2>")
        body.append(table(("confidence", "entropy", "review_queue"),
                          [(present["mean_confidence"], present["mean_entropy"], present["review_epochs"])]))
    if night := report.get("night_overview"):
        body.append(f"<h2>{shown(t('nag_title'))}</h2><p><strong>{shown(t('nag_research_label'))}</strong></p>")
        names = {"expert": t("nag_expert"), "v2": "Temporal V2", "v3b": "Temporal V2 + V3b", "t3": "Temporal V3"}
        if density := night.get("hypnodensity"):
            def draw(axis, density=density):
                hours = [(s - density["start"][0]) / 3600 for s in density["start"]]
                values = [[v if v is not None else 0.0 for v in density["p"][s]] for s in reversed(UI_STAGES)]
                axis.stackplot(hours, values, labels=list(reversed(UI_STAGES)), step="post")
                axis.set_ylim(0, 1)
                axis.set_xlabel("h")
                axis.legend(loc="upper right", fontsize=7, ncol=5)
            body.append(offline_plot(t("nag_hypnodensity") + " · " + names[density["source"]], draw))
            body.append(f"<p>{shown(t('nag_hypnodensity_help'))}"
                        + (f" {shown(t('nag_t3_note'))}" if density["source"] == "t3" else "") + "</p>")
        if night["metrics"]:
            columns = list(night["metrics"])

            def cell(metrics, key, pct):
                value, prob = metrics["labels"].get(key), (metrics.get("probabilities") or {}).get(key)
                text = "—" if value is None else f"{value:.1f}"
                if pct and metrics["labels"].get(pct) is not None:
                    text += f" ({metrics['labels'][pct]:.0f}%)"
                return text + (f" [{prob:.1f}]" if prob is not None else "")
            body.append(f"<h3>{shown(t('nag_metrics'))}</h3>")
            body.append(table([t("nag_metric")] + [names.get(k, k) for k in columns],
                              [[t(label)] + [cell(night["metrics"][k], key, pct) for k in columns]
                               for key, label, pct in METRIC_ROWS], translated=False))
            body.append(f"<p>{shown(t('nag_period_' + night['period']))} · {shown(t('nag_prob_value'))} [ ] · "
                        f"{shown(t('nag_rk_note'))} · {shown(t('nag_unknown_note'))}</p>")
        body.append(f"<details><summary>{shown(t('provenance'))}</summary><pre>"
                    f"{shown({'models': night['provenance'], 'spectrogram': night['spectrogram'], 'period': night['period'], 'period_s': night['period_s'], 'revision': night['revision']})}"
                    "</pre></details>")
    review_count = sum(r["review_status"] in {"unreviewed", "expert"} for r in report["findings"])
    body.append(f"<h2>{shown(t('review_segments'))} · {review_count}</h2>")
    if report["findings"]:
        body.append(table(("category", "count"), [(t(k), v) for k, v in report["finding_counts"].items()]))
        for item in report["selected_evidence"]:
            text = evidence_explanation(item, groups, language) or explanation(item, language)
            body.append(f"<h3>{shown(t(item['category']))}</h3><p>{shown(text)}</p>")
            if item.get("trace"):
                body.append(offline_plot(t("localized_evidence"), lambda axis: wave(axis, item, t("elapsed"))))
        body.append(f"<details><summary>{shown(t('findings'))} ({len(report['findings'])})</summary>" +
                    table(("event_type", "channel", "start", "end", "value", "unit", "threshold",
                           "priority", "review_status", "review_notes"),
                          [(t(e["method"]), t(e["channel"]), e["start"], e["end"], e["value"], t(e["unit"] or ""),
                            e["threshold"], t(e["priority"]), t(e["review_status"]), e["review_notes"])
                           for e in report["findings"]]) + "</details>")
    else:
        body.append(f"<p>{shown(t('no_events'))}</p>")
    body.extend([
        f"<h2>{shown(t('missing_information'))}</h2><p>{shown(', '.join(t(k) for k in report['missing']) or '—')}</p>",
        f"<h2>{shown(t('scientific_limits'))}</h2><p>{shown(report_limits_text(report, language))}</p>",
        f"<h2>{shown(t('next_actions'))}</h2><ul><li>{shown(t('inspect_flags'))}</li><li>{shown(t('finish_missing'))}</li></ul>",
    ])
    style = """body{font:15px system-ui;color:#172d39;max-width:1050px;margin:40px auto;padding:0 20px}
h1,h2,h3{color:#164c45} h2{margin-top:32px} table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:8px;border:1px solid #d5e0e1;overflow-wrap:anywhere}
th{background:#e8f1f0} pre{white-space:pre-wrap;overflow-wrap:anywhere} details{margin:12px 0}
figure{margin:16px 0;break-inside:avoid} img{max-width:100%;height:auto}
@media print{body{margin:0;padding:0} h2,h3{break-after:avoid}}
"""
    lang = "bg" if language == "bg" else "en"
    return (
        f"<!doctype html><html lang='{lang}'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>HypnoTrust Research Studio</title><style>{style}</style></head>"
        f"<body>{''.join(body)}</body></html>"
    ).encode("utf-8")


def render_report(report: dict, format: str, language: str, *, reproducible_pdf: bool = False,
                  expected_report_id: str | None = None) -> bytes:
    if language not in {"bg", "en"}:
        raise ValueError("review_invalid_export")
    if format == "pdf":
        return pdf_report(report, language, reproducible=reproducible_pdf, expected_report_id=expected_report_id)
    formats = {"html": html_report, "csv": findings_csv, "json": json_report}
    if format not in formats:
        raise ValueError("review_invalid_export")
    return formats[format](report, language, expected_report_id=expected_report_id)
