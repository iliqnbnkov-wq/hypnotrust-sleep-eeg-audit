"""Report selection, provenance and common scientific values for all formats."""

from __future__ import annotations

from dataclasses import asdict
import math

from .i18n import translate
from .review_budget import ReviewBudget, duration_and_epochs, interval_union
from .review_engine import GroupPolicy
from .review_explanation import describe_evidence
from .review_priority import PriorityPolicy
from .review_store import build_groups, ranked_groups, saved_group_reviews


def stage_label(source: str, series: dict, language: str) -> str:
    if source != "predicted":
        return translate(language, source)
    label = translate(language, "report_predicted_stages")
    model = series.get("provenance", {}).get("model")
    return f"{label} · {model}" if model else label


def stage_provenance_text(provenance: dict, language: str) -> str:
    lines = [translate(language, provenance["origin"])]
    if revision := provenance.get("revision"):
        lines.append(f"{translate(language, 'report_stage_revision')} {revision}")
    if digest := provenance.get("sha256"):
        lines.append(f"SHA-256 {digest}")
    if provenance.get("research_only"):
        lines.append(translate(language, "report_research_model"))
    if v3_input := provenance.get("v3_input"):
        start, end = v3_input["window_s"]
        lines.append(translate(language, "report_v3_window_" + v3_input["mode"], start=f"{start:.0f}",
                               end=f"{end:.0f}", staged=v3_input["staged_epochs"]))
    return "\n".join(lines)


def report_review(registry, recording, revisions: dict[str, str], selection: dict | None = None) -> dict:
    grouping, priority = GroupPolicy(), PriorityPolicy()
    if selection is not None:
        if (selection.get("schema") != "ht-review-selection/1" or selection["recording"] != recording["id"]
                or selection["revisions"] != revisions):
            raise ValueError("review_selection_stale")
        grouping = GroupPolicy(**selection["grouping"])
        priority = PriorityPolicy(**selection["priority"])
    history = saved_group_reviews(registry, recording["id"])
    all_groups = ranked_groups(build_groups(registry, recording, grouping, revisions), history, priority)
    budget = ReviewBudget("all", 1)
    groups = all_groups
    filters = {}
    if selection is not None:
        by_id = {group["id"]: group for group in all_groups}
        ids = selection["selected_ids"]
        if len(set(ids)) != len(ids) or set(ids) - by_id.keys():
            raise ValueError("review_selection_stale")
        groups = [by_id[i] for i in ids]
        budget = ReviewBudget(**selection["budget"]["budget"])
        filters = selection["filters"]
    seconds, epochs, intersecting = duration_and_epochs(interval_union(groups))
    eligible = len(groups)
    if selection is not None:
        eligible = selection["budget"]["eligible_groups"]
        if budget.scope != "recording" or type(eligible) is not int or not len(groups) <= eligible <= len(all_groups):
            raise ValueError("review_selection_stale")
        expected = (min(eligible, int(budget.amount)) if budget.kind == "count" else
                    math.ceil(eligible * budget.amount / 100) if budget.kind == "percent" else eligible)
        if (budget.kind != "minutes" and len(groups) != expected
                or budget.kind == "minutes" and seconds > 60 * budget.amount + 1e-9):
            raise ValueError("review_selection_stale")
    return {"schema": "ht-review-report/1",
            "scope": "review_selected_only" if selection is not None else "review_full_evidence",
            "original_entries": sum(len(g["evidence_ids"]) for g in all_groups),
            "consolidated_groups": len(all_groups),
            "selected_groups": len(groups),
            "selected_entries": sum(len(g["evidence_ids"]) for g in groups),
            "unreviewed_total": sum(g["review_status"] == "unreviewed" for g in all_groups),
            "unreviewed_selected": sum(g["review_status"] == "unreviewed" for g in groups),
            "unique_seconds": seconds, "unique_full_epochs": epochs, "unique_intersecting_epochs": intersecting,
            "budget": asdict(budget), "eligible_groups": eligible,
            "unused_seconds": max(0.0, 60 * budget.amount - seconds) if budget.kind == "minutes" else None,
            "filters": filters, "source_revisions": revisions, "grouping": asdict(grouping),
            "prioritization": asdict(priority),
            "decision_revision_cutoff": max((row["revision"] for row in history.values()), default=None),
            "groups": [{k: v for k, v in g.items() if k != "evidence"} for g in groups]}


def review_summary_fields(report: dict, language: str) -> dict:
    def t(key, **data):
        return translate(language, key, **data)

    review = report["review"]
    budget = review["budget"]
    return {
        "review_report_scope": t(review["scope"]),
        "review_budget": t("review_" + budget["kind"], amount=budget["amount"]),
        "review_original_total": review["original_entries"],
        "review_groups_total": review["consolidated_groups"],
        "review_selected_groups": review["selected_groups"],
        "review_exported_entries": review["selected_entries"],
        "review_unique_s": review["unique_seconds"],
        "review_epochs_full": review["unique_full_epochs"],
        "review_epochs_intersecting": review["unique_intersecting_epochs"],
        "review_unreviewed_groups": review["unreviewed_total"],
        "review_unreviewed_selected": review["unreviewed_selected"],
        "review_unused_seconds": review["unused_seconds"],
    }


def evidence_explanation(event, groups_by_id, language):
    group = groups_by_id.get(event.get("review_group"))
    return describe_evidence(event, group, language) if group else ""
