"""Offline figures shared by HTML and PDF reports."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json

from .report_integrity import verify_report_integrity

HYP_STAGES = ("Unknown", "N3", "N2", "N1", "REM", "Wake")
TEAL = "#17644f"
BLUE = "#234e73"


def hypnogram(axis, rows, elapsed: str, language: str = "en"):
    from .i18n import translate

    codes = {stage: index for index, stage in enumerate(HYP_STAGES)}
    if rows:
        start, end, stage = zip(*rows)
        axis.hlines([codes.get(name, 0) for name in stage], start, end, color=TEAL, linewidth=1.1)
        contiguous = [(right[0], codes.get(left[2], 0), codes.get(right[2], 0))
                      for left, right in zip(rows, rows[1:]) if left[1] == right[0]]
        if contiguous:
            axis.vlines(*zip(*contiguous), color=TEAL, linewidth=0.7)
    axis.set_yticks(range(len(HYP_STAGES)), [translate(language, name) for name in HYP_STAGES])
    axis.set_xlabel(elapsed)
    axis.margins(x=0.01)
    axis.grid(alpha=0.2)


def wave(axis, evidence, elapsed: str):
    signal = evidence["trace"]
    axis.plot(signal["time"], signal["values"], color=BLUE, linewidth=0.75)
    axis.axvspan(evidence["start"], min(evidence["end"], signal["time"][-1]),
                 color="#b25319", alpha=0.16)
    axis.set_xlim(signal["time"][0], signal["time"][-1])
    axis.set_title(signal["channel"], loc="left")
    axis.set_xlabel(elapsed)
    axis.set_ylabel(signal["unit"])
    axis.grid(alpha=0.2)


def png(draw, *, height=2.2):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    output = BytesIO()
    figure = Figure(figsize=(8.4, height), layout="constrained")
    FigureCanvasAgg(figure)
    draw(figure.subplots())
    figure.savefig(output, format="png", dpi=135)
    return output.getvalue()


def _wrap(value: str, width: int):
    from textwrap import wrap

    return [line for text in str(value).splitlines() for line in (wrap(text, width) or [""])]


def pdf_report(report: dict, language: str, *, reproducible: bool = False,
               expected_report_id: str | None = None) -> bytes:
    verify_report_integrity(report, expected_report_id=expected_report_id)

    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib import rc_context

    from .findings import explanation
    from .i18n import translate
    from .report_limits import report_limits_text
    from .review_report import evidence_explanation, review_summary_fields, stage_label, stage_provenance_text

    def t(key):
        return translate(language, key)

    def format_number(value):
        return f"{value:.5g}" if isinstance(value, float) else str(value) if value is not None else "—"

    recording = report["recording"]
    manifest = report["report_provenance"]
    mode = t("report_" + manifest["mode"])
    metadata = {
        "Title": "HypnoTrust Research Studio",
        "Subject": mode,
        "Creator": "HypnoTrust Research Studio",
        "Keywords": json.dumps(manifest | {
            "pdf_metadata": "reproducible/1" if reproducible else "generation-time-utc/1"
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        "CreationDate": None if reproducible else datetime.now(timezone.utc),
        "ModDate": None,
    }
    stream = BytesIO()
    with rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}), PdfPages(stream, metadata=metadata) as document:
        page_count = 0

        def page(title):
            nonlocal page_count
            page_count += 1
            figure = Figure(figsize=(8.27, 11.69))
            figure.text(0.08, 0.957, "HypnoTrust Research Studio", fontsize=10, color=TEAL, weight="bold")
            figure.text(0.08, 0.92, t(title), fontsize=18, color="#193542", weight="bold")
            figure.text(0.08, 0.042, f"{recording['participant']}  ·  {recording['id'][:12]}", fontsize=8, color="#4c6170")
            figure.text(0.9, 0.042, str(page_count), fontsize=8, ha="right")
            return figure

        def flow(figure, label, value, y, width=92):
            if label:
                figure.text(0.08, y, label, fontsize=11, weight="bold", color=TEAL, va="top")
                y -= 0.024
            for line in _wrap(value, width):
                figure.text(0.08, y, line, fontsize=9, va="top", parse_math=False)
                y -= 0.017
            return y - 0.014

        details = page("record_details")
        y = flow(details, t("report_review_mode"), mode, 0.87)
        lines = [
            (t("participant"), recording["participant"]), (t("recording"), recording["id"]),
            (t("dataset"), t("dataset_" + recording["dataset"])),
            (t("duration"), f"{recording['duration'] / 3600:.3f} h ({recording['duration']:.1f} s)"),
            (t("analyzed_duration"), f"{report['coverage']['analyzed_seconds'] / 3600:.3f} h · "
                                       f"{report['coverage']['coverage_percent']:.2f} %"),
            (t("channels"), "\n".join(f"{ch['label']} · {t(ch['kind'])} · {ch['fs']:g} Hz · {ch['unit']}"
                                        for ch in recording["channels"][:12]) or "—"),
            (t("missing_kinds"), ", ".join(t(k) for k in report["unavailable_channels"]) or "—"),
            (t("missing_information"), ", ".join(t(key) for key in report["missing"]) or "—"),
            (t("scientific_limits"), report_limits_text(report, language)),
        ]
        for label, value in lines:
            y = flow(details, label, value, y)
        document.savefig(details)

        review = report["review"]
        groups = {g["id"]: g for g in review["groups"]}
        overview = page("review_report_scope")
        y = 0.87
        summary = "\n".join(f"{t(key)}  {format_number(value)}"
                            for key, value in review_summary_fields(report, language).items())
        y = flow(overview, "", summary, y)
        if review["scope"] == "review_selected_only":
            y = flow(overview, "", t("review_scope_selected_note"), y)
        y = flow(overview, t("review_method_configuration"),
                 f"{review['grouping']['revision']} · {review['prioritization']['revision']}", y)
        if groups:
            statement = [t("review_pdf_excerpt") + "\n"]
            for group in list(groups.values())[:6]:
                statement.append(f"{group['start']:.3f}–{group['end']:.3f} s  "
                                 f"{t('review_lane_' + group['lane'])}  {group['priority']['value']:.2f}  "
                                 f"{t('review_state_' + group['review_status'])}")
            flow(overview, t("review_selected_groups"), "\n".join(statement), y)
        document.savefig(overview)
        cap = page("review_capabilities")
        y = 0.87
        for key, item in report["capabilities"]["checks"].items():
            y = flow(cap, t("capability_" + key),
                     " · ".join([t("capability_status_" + item["status"]), *(t(reason) for reason in item["reasons"])]), y)
        document.savefig(cap)

        if report["stages"]:
            stage_page = page("hypnogram")
            # Up to three series (reference, model, expert-corrected) share the page.
            step, height = (0.39, 0.175) if len(report["stages"]) <= 2 else (0.27, 0.13)
            for i, (source, data) in enumerate(report["stages"].items()):
                upper = 0.86 - step * i
                stage_page.text(0.08, upper, stage_label(source, data, language), fontsize=12,
                                color=TEAL, weight="bold", parse_math=False)
                hypnogram(stage_page.add_axes((0.16, upper - height - 0.025, 0.72, height)),
                         data["hypnogram"], t("elapsed"), language)
                line = "   |   ".join(f"{t(row['stage'])} {row['seconds'] / 60:.1f} {t('minutes_short')}"
                                     for row in data["durations"])
                flow(stage_page, t("sleep"), line, upper - height - 0.08)
            document.savefig(stage_page)

        analysis = page("quality")
        y = 0.875
        for kind in ("quality", "deviations", "staging", "spectral"):
            entry = report["analyses"].get(kind)
            if not entry:
                continue
            result = entry["result"]
            text = []
            if kind == "quality":
                for key in ("flag_count", "window_count", "analyzed_seconds", "scan_start", "scan_end"):
                    if key in result:
                        text.append(f"{t(key)}  {format_number(result[key])}")
            if kind == "deviations":
                text.append(f"{t('flag_count')}  {result.get('flag_count', 0)}")
            if kind == "staging" and report["uncertainty"]:
                for key, value in report["uncertainty"].items():
                    text.append(f"{t(key)}  {format_number(value)}")
            if kind == "spectral":
                absolute = [row for row in result.get("bands", []) if row["metric"] == "band_power"]
                for channel in recording["channels"]:
                    name = channel["label"]
                    values = [f"{t(row['band'])} {format_number(row['median'])} {row['unit']}"
                              for row in absolute if row["channel"] == channel["index"]]
                    if values:
                        text.append(f"{name} · " + " / ".join(values))
                for row in result.get("channels", [])[:4]:
                    values = " / ".join(f"{t(key)} {format_number(value)}" for key, value in row["measurements"].items())
                    text.append(f"{row['label']} · {values}")
                if absolute:
                    text.append(t("report_welch_method"))
            if text:
                y = flow(analysis, t("uncertainty" if kind == "staging" else kind), "\n".join(text[:8]), y)
        if corrections := report.get("stage_corrections"):
            y = flow(analysis, t("report_stage_corrections"),
                     translate(language, "report_stage_corrections_note", groups=corrections["groups"], epochs=corrections["epochs"],
                                                              changed=corrections["changed_epochs"]), y)
        y = flow(analysis, t("next_actions"), t("inspect_flags") + " " + t("finish_missing"), y)
        flow(analysis, t("findings"), " · ".join(f"{t(k)} {v}" for k, v in report["finding_counts"].items()), y)
        document.savefig(analysis)

        if report["selected_evidence"]:
            for item in report["selected_evidence"][:3]:
                subs = page("localized_evidence")
                text = evidence_explanation(item, groups, language) or explanation(item, language)
                y = flow(subs, t(item["category"]), text, 0.87, width=92)
                if group := groups.get(item.get("review_group")):
                    human = group["human_review"] or {}
                    y = flow(subs, t("review_group_decision"), t("review_state_" + group["review_status"]), y)
                    for field, key in (("notes", "review_group_notes"), ("correction", "review_correction")):
                        if human.get(field):
                            y = flow(subs, t(key), human[field][:250], y)
                    if human.get("corrected_stage"):
                        y = flow(subs, t("review_corrected_stage"), t(human["corrected_stage"]), y)
                if item.get("trace"):
                    wave(subs.add_axes((0.16, max(0.10, y - 0.28), 0.73, 0.23)), item, t("elapsed"))
                document.savefig(subs)

        provenance = page("provenance")
        y = flow(provenance, t("digest"), recording["digest"], 0.87)
        y = flow(provenance, t("report_identity"), manifest["report_id"], y)
        if captured_at := manifest.get("captured_at"):
            y = flow(provenance, t("report_captured_at"), captured_at, y)
        y = flow(provenance, t("created"), recording["created"], y)
        if "source_key" in recording:
            y = flow(provenance, t("source"), recording["source_key"], y)
        for key, value in report["stages"].items():
            if "provenance" in value:
                y = flow(provenance, stage_label(key, value, language),
                         stage_provenance_text(value["provenance"], language), y)
        for key, value in report["analyses"].items():
            description = value["settings"].get("method") or value["settings"].get("origin") or ""
            y = flow(provenance, t(key), f"{value['id']}  ·  {value['created']}\n{description}", y)
        flow(provenance, "", t("detailed_export_note"), y)
        document.savefig(provenance)
    return stream.getvalue()
