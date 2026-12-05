"""Review budgets measured on the union of per-recording half-open intervals."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ReviewBudget:
    kind: str = "count"
    amount: float = 25
    scope: str = "recording"

    def __post_init__(self):
        if (self.kind not in {"count", "percent", "minutes", "all"}
                or self.scope not in {"recording", "participant", "cohort"}
                or not math.isfinite(self.amount) or self.amount <= 0
                or self.kind == "count" and self.amount != int(self.amount)
                or self.kind == "percent" and self.amount > 100):
            raise ValueError("review_invalid_budget")


def _key(row: dict) -> tuple[str, str]:
    return row["participant"], row["recording"]


def interval_union(groups: list[dict]) -> dict[tuple[str, str], list[tuple[float, float]]]:
    merged = {}
    for row in sorted(groups, key=lambda r: (*_key(r), r["start"], r["end"])):
        spans = merged.setdefault(_key(row), [])
        start, end = row["start"], row["end"]
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return merged


def duration_and_epochs(union: dict) -> tuple[float, int, int]:
    seconds = math.fsum(end - start for spans in union.values() for start, end in spans)
    complete = sum(max(0, math.floor(end / 30) - math.ceil(start / 30))
                   for spans in union.values() for start, end in spans)
    intersecting = 0
    for spans in union.values():
        previous_stop = 0
        for start, end in spans:
            left, right = math.floor(start / 30), math.ceil(end / 30)
            intersecting += max(0, right - max(previous_stop, left))
            previous_stop = right
    return seconds, complete, intersecting


def _insert(spans: list[tuple[float, float]], start: float, end: float):
    left = bisect_left(spans, (start,))
    if left and spans[left - 1][1] >= start:
        left -= 1
    right = left
    removed = 0.0
    while right < len(spans) and spans[right][0] <= end:
        old_start, old_end = spans[right]
        start, end = min(start, old_start), max(end, old_end)
        removed += old_end - old_start
        right += 1
    return left, right, (start, end), end - start - removed


def select_budget(ranked: list[dict], budget: ReviewBudget) -> tuple[list[dict], dict]:
    """Choose whole groups in supplied rank order, skipping groups that do not fit."""
    identities = {_key(row) for row in ranked}
    if (budget.scope == "recording" and len(identities) > 1
            or budget.scope == "participant" and len({key[0] for key in identities}) > 1):
        raise ValueError("review_invalid_scope")
    target = None
    if budget.kind == "count":
        selected = ranked[:int(budget.amount)]
    elif budget.kind == "percent":
        selected = ranked[:math.ceil(len(ranked) * budget.amount / 100)]
    elif budget.kind == "all":
        selected = list(ranked)
    else:
        selected, coverage = [], {}
        target, spent = 60 * budget.amount, 0.0
        for group in ranked:
            intervals = coverage.setdefault(_key(group), [])
            left, right, span, added = _insert(intervals, group["start"], group["end"])
            if spent + added <= target + 1e-9:
                intervals[left:right] = [span]
                spent += added
                selected.append(group)
    seconds, complete, intersecting = duration_and_epochs(interval_union(selected))
    return selected, {"budget": asdict(budget), "eligible_groups": len(ranked), "selected_groups": len(selected),
                      "original_entries": len({i for g in ranked for i in g.get("evidence_ids", ())}),
                      "selected_entries": len({i for g in selected for i in g.get("evidence_ids", ())}),
                      "unique_seconds": seconds, "unique_full_epochs": complete,
                      "unique_intersecting_epochs": intersecting, "target_seconds": target,
                      "unused_seconds": max(0.0, target - seconds) if target is not None else None}
