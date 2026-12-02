"""Deterministic, bounded consolidation of immutable research evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from uuid import NAMESPACE_URL, uuid5


LANES = {
    "signal_quality": "technical", "technical_artifact": "technical",
    "spectral_deviation": "deviation", "temporal_deviation": "deviation",
    "stage_uncertainty": "uncertainty", "unusual_transition": "reference",
    "sleep_architecture": "reference", "respiratory_observation": "respiratory",
}
REVIEW_STATES = ("unreviewed", "artifact", "expected_variation", "interesting", "further", "unresolved")


@dataclass(frozen=True)
class GroupPolicy:
    gap_s: float = 2.0
    max_duration_s: float = 90.0
    cross_eeg: bool = True
    related_categories: bool = True
    stage_context: bool = True
    revision: str = "ht-group/1"

    def __post_init__(self):
        if (self.revision != "ht-group/1" or not math.isfinite(self.gap_s)
                or not math.isfinite(self.max_duration_s)
                or not 0 <= self.gap_s <= self.max_duration_s or self.max_duration_s <= 0):
            raise ValueError("review_invalid_policy")
        object.__setattr__(self, "gap_s", float(self.gap_s))
        object.__setattr__(self, "max_duration_s", float(self.max_duration_s))


def _stage(row: dict) -> str:
    if row.get("stage_context"):
        return row["stage_context"]
    reference = row.get("reference") or {}
    stage = reference.get("stage")
    if stage and stage != "all":
        return f"{reference.get('source') or 'model'}:{stage}"
    threshold = row.get("threshold") or {}
    if threshold.get("sequence"):
        return "reference:" + "→".join(threshold["sequence"])
    return "stage_unavailable"


def group_namespace(definition: dict):
    return uuid5(NAMESPACE_URL, json.dumps(definition, sort_keys=True))


def group_identifier(namespace, participant: str, recording: str, ids: tuple[str, ...]) -> str:
    return uuid5(namespace, json.dumps([participant, recording, *ids], separators=(",", ":"))).hex


def consolidate(evidence: list[dict], policy: GroupPolicy = GroupPolicy(),
                channel_kinds: dict[tuple[str, int], str] | None = None) -> list[dict]:
    """Group once per original ID with a bounded chronological sweep.

    An indivisible observation longer than the cap remains an explicitly marked
    singleton. Bounding the merged span prevents transitive chains.
    """
    channel_kinds = channel_kinds or {}
    definition = asdict(policy)
    namespace = group_namespace(definition)
    tracks = defaultdict(list)
    seen = set()
    for row in evidence:
        start, end = row["start"], row["end"]
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError("review_invalid_interval")
        if row["id"] in seen:
            raise ValueError("review_duplicate_evidence")
        seen.add(row["id"])
        lane = LANES[row["category"]]
        identity = row["participant"], row["recording"]
        index = row["channel_index"]
        channel = "EEG" if policy.cross_eeg and channel_kinds.get((identity[1], index)) == "EEG" else index
        family = lane if policy.related_categories and lane in {"technical", "deviation"} else row["category"]
        stage = _stage(row) if policy.stage_context else "stage_unrestricted"
        tracks[(*identity, lane, family, channel, stage)].append(row)

    groups = []
    for (participant, recording, lane, _, _, stage), members in tracks.items():
        members.sort(key=lambda row: (row["start"], row["end"], row["id"]))
        current = None
        channel_ends = {}
        support_ids = set()
        for row in members:
            start, end, index = row["start"], row["end"], row["channel_index"]
            support = set(row.get("support_ids") or ())
            compatible = (index in channel_ends and start <= channel_ends[index] + policy.gap_s
                          or any(stop > start for stop in channel_ends.values())
                          or bool(support & support_ids))
            if (current is None or start > current["end"] + policy.gap_s or not compatible
                    or max(end, current["end"]) - current["start"] > policy.max_duration_s):
                current = {"recording": recording, "participant": participant, "lane": lane,
                           "start": start, "end": end, "stage_context": stage, "evidence": [],
                           "oversized": end - start > policy.max_duration_s}
                groups.append(current)
                channel_ends = {}
                support_ids = set()
            current["evidence"].append(row)
            current["end"] = max(current["end"], end)
            channel_ends[index] = max(channel_ends.get(index, 0), end)
            support_ids.update(support)

    for group in groups:
        rows = group["evidence"]
        ids = tuple(sorted(row["id"] for row in rows))
        channels = {row["channel_index"]: row["channel"] for row in rows}
        group.update(id=group_identifier(namespace, group["participant"], group["recording"], ids),
                     channel_indices=tuple(sorted(channels)),
                     channels=tuple(channels[i] for i in sorted(channels)),
                     categories=tuple(sorted({row["category"] for row in rows})),
                     evidence_ids=ids, source_revisions=tuple(sorted({row["analysis"] for row in rows})),
                     grouping=definition, review_status="unreviewed")
    return sorted(groups, key=lambda group: (group["participant"], group["recording"], group["start"],
                                              group["end"], group["id"]))
