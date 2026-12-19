"""Scientific-limits text of a report, with the notes that apply to its staging model and expert corrections."""

from __future__ import annotations

from .i18n import translate


def report_limits_text(report: dict, language: str) -> str:
    """The scientific limits, plus the research-model and expert-correction notes that apply to this report."""
    parts = [translate(language, "report_limits")]
    predicted = report.get("stages", {}).get("predicted", {}).get("provenance", {})
    if predicted.get("research_only"):
        mode = (predicted.get("v3_input") or {}).get("mode", "whole_record")
        parts.append(translate(language, "report_limits_v3_" + mode))
    if report.get("stage_corrections"):
        parts.append(translate(language, "report_limits_corrections"))
    return " ".join(parts)
