"""Explicit frontend integration contracts for parallel Phase III modules (HT-P3-004 & HT-P3-005)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

ReviewStatus = Literal["unreviewed", "reviewed", "artifact", "variation", "expert"]
PriorityLevel = Literal["priority_high", "review", "informational"]
ReviewBudgetKey = Literal[
    "budget_top_10",
    "budget_top_25",
    "budget_top_50",
    "budget_top_100",
    "budget_pct_10",
    "budget_pct_25",
    "budget_all",
]

REVIEW_BUDGETS: tuple[ReviewBudgetKey, ...] = (
    "budget_top_10",
    "budget_top_25",
    "budget_top_50",
    "budget_top_100",
    "budget_pct_10",
    "budget_pct_25",
    "budget_all",
)

VALID_REVIEW_STATUSES: tuple[ReviewStatus, ...] = (
    "unreviewed",
    "reviewed",
    "artifact",
    "variation",
    "expert",
)

REQUIRED_FINDING_FIELDS: tuple[str, ...] = (
    "id",
    "recording",
    "participant",
    "analysis",
    "source",
    "category",
    "method",
    "channel_index",
    "channel",
    "start",
    "end",
    "value",
    "unit",
    "reference",
    "threshold",
    "priority",
    "review_status",
    "analysis_config",
    "limitations",
)


class FindingContract(TypedDict, total=False):
    id: str
    recording: str
    participant: str
    analysis: str
    source: str
    category: str
    method: str
    channel_index: int
    channel: str
    start: float
    end: float
    value: float | None
    score: float | None
    unit: str | None
    reference: dict[str, Any]
    threshold: dict[str, Any]
    priority: PriorityLevel
    review_status: ReviewStatus
    review_notes: str | None
    analysis_config: dict[str, Any]
    limitations: str
    is_synthetic: bool


class RespiratoryEventContract(TypedDict):
    id: str
    origin: Literal["expert_annotation", "experimental_detector"]
    event_type: str
    channel: str
    start: float
    end: float
    duration_s: float
    desaturation_pct: float | None
    confidence: float | None
    review_status: ReviewStatus
    limitations: str


@dataclass(frozen=True)
class FindingsQuery:
    categories: tuple[str, ...] = ()
    priorities: tuple[str, ...] = ()
    review_statuses: tuple[str, ...] = ()
    search_text: str = ""
    budget: ReviewBudgetKey = "budget_top_25"


def validate_finding_contract(item: dict[str, Any]) -> list[str]:
    """Return missing required field names for a Codex HT-P3-004 finding record."""
    missing = [field for field in REQUIRED_FINDING_FIELDS if field not in item]
    if "start" in item and "end" in item:
        try:
            if float(item["end"]) < float(item["start"]):
                missing.append("valid_interval(end>=start)")
        except (TypeError, ValueError):
            missing.append("valid_interval(numeric)")
    if item.get("review_status") not in VALID_REVIEW_STATUSES:
        missing.append("valid_review_status")
    return missing


def priority_rank(priority: str) -> int:
    return {"priority_high": 0, "review": 1, "informational": 2}.get(priority, 3)


def apply_review_budget(rows: list[dict[str, Any]], budget: ReviewBudgetKey) -> list[dict[str, Any]]:
    """Slice pre-ordered or priority-sorted findings according to an operational review budget."""
    if not rows or budget == "budget_all":
        return rows
    ordered = sorted(
        rows,
        key=lambda r: (
            priority_rank(str(r.get("priority", "informational"))),
            r.get("review_status") not in {"unreviewed", "expert"},
            -abs(float(r.get("score") or 0.0)),
            float(r.get("start", 0.0)),
            str(r.get("id", "")),
        ),
    )
    limits = {
        "budget_top_10": 10,
        "budget_top_25": 25,
        "budget_top_50": 50,
        "budget_top_100": 100,
    }
    if budget in limits:
        return ordered[: limits[budget]]
    if budget == "budget_pct_10":
        return ordered[: max(1, round(len(ordered) * 0.10))]
    if budget == "budget_pct_25":
        return ordered[: max(1, round(len(ordered) * 0.25))]
    return ordered


def filter_findings(rows: list[dict[str, Any]], query: FindingsQuery) -> list[dict[str, Any]]:
    """Filter findings by category, priority, review status, and search query, then apply budget."""
    q = query.search_text.strip().casefold()
    tokens = q.split() if q else []
    filtered = []
    for row in rows:
        if query.categories and row.get("category") not in query.categories:
            continue
        if query.priorities and row.get("priority") not in query.priorities:
            continue
        if query.review_statuses and row.get("review_status") not in query.review_statuses:
            continue
        if tokens:
            haystack = " ".join(
                str(row.get(k, "")).casefold()
                for k in ("id", "channel", "method", "category", "review_status", "source")
            )
            if not all(tok in haystack for tok in tokens):
                continue
        filtered.append(row)
    return apply_review_budget(filtered, query.budget)
