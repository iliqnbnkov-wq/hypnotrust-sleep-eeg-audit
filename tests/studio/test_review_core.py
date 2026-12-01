from dataclasses import replace
from itertools import permutations

import pytest

from hypnotrust.studio.cohort_analysis import QualityMask
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.review_budget import ReviewBudget, duration_and_epochs, interval_union, select_budget
from hypnotrust.studio.review_engine import GroupPolicy, consolidate
from hypnotrust.studio.review_priority import PriorityPolicy, detector_magnitude, epoch_priority, prioritize_group, ranking_key
from hypnotrust.studio.review_store import (
    _interval_quality, build_groups, check_review_recording, evidence_detail, group_history, ranked_groups, review_mapping,
    save_group_review, saved_group_reviews,
)
from hypnotrust.studio.signal_io import synthetic_edf


def evidence(identifier, start, end, *, channel=0, category="spectral_deviation", recording="r", participant="p",
             stage=None, support=()):
    return {"id": identifier, "start": start, "end": end, "channel_index": channel, "channel": f"EEG {channel}",
            "recording": recording, "participant": participant, "category": category, "analysis": "rev",
            "method": "deviation_relative_delta", "value": 0.7, "score": 8, "unit": "fraction",
            "threshold": {"limit": 4, "unit": "robust z", "measured": 0.7},
            "reference": {"median": 0.2}, "stage_context": stage, "support_ids": support}


def test_grouping_is_bounded_even_for_transitive_chains_and_preserves_every_id():
    entries = [evidence(str(i), i * 5, i * 5 + 9) for i in range(13)]
    groups = consolidate(entries, GroupPolicy(gap_s=0, max_duration_s=23))
    assert [(g["start"], g["end"]) for g in groups] == [(0, 19), (15, 34), (30, 49), (45, 64), (60, 69)]
    assert sorted(i for g in groups for i in g["evidence_ids"]) == sorted(r["id"] for r in entries)
    assert all(g["end"] - g["start"] <= 23 for g in groups)
    assert [g["id"] for g in groups] == [g["id"] for g in consolidate(entries[::-1], GroupPolicy(0, 23))]
    assert consolidate([evidence("long", 0, 300)])[0]["oversized"]
    with pytest.raises(ValueError, match="review_duplicate_evidence"):
        consolidate([entries[0], entries[0]])


def test_grouping_compatibility_and_independent_identities():
    a = evidence("a", 0, 10, stage="N2")
    b = evidence("b", 9, 12, channel=1, category="temporal_deviation", stage="N2")
    compatible = {("r", 0): "EEG", ("r", 1): "EEG"}
    expected = consolidate([a, b], channel_kinds=compatible)[0]
    assert expected["evidence_ids"] == ("a", "b") and expected["channel_indices"] == (0, 1)
    assert len(consolidate([a, b], GroupPolicy(cross_eeg=False), compatible)) == 2
    assert len(consolidate([a, b], GroupPolicy(related_categories=False), compatible)) == 2
    assert len(consolidate([a, b | {"stage_context": "N3"}], channel_kinds=compatible)) == 2
    assert len(consolidate([a, b | {"category": "technical_artifact"}], channel_kinds=compatible)) == 2
    assert len(consolidate([a, b | {"recording": "other"}], channel_kinds=compatible)) == 2
    assert len(consolidate([a, b | {"participant": "other"}], channel_kinds=compatible)) == 2
    disjoint = b | {"start": 10.5, "end": 13, "support_ids": ["anchor"]}
    assert len(consolidate([a, disjoint], channel_kinds=compatible)) == 2
    assert len(consolidate([a | {"support_ids": ["anchor"]}, disjoint], channel_kinds=compatible)) == 1
    assert all(consolidate(list(order), channel_kinds=compatible)[0]["id"] == expected["id"]
               for order in permutations([a, b]))


def test_normalized_priority_distinguishes_quality_review_and_missing_values():
    a = evidence("a", 0, 30)
    assert detector_magnitude(a) == 0.5
    assert detector_magnitude(a | {"threshold": {"limit": 20, "unit": "µV"}, "score": 40}) == 0.5
    assert detector_magnitude(a | {"score": None}) is None
    group = consolidate([a])[0]
    clear = prioritize_group(group | {"quality": "clear"})
    assert clear["priority"]["value"] == pytest.approx((0.42 * 0.5 + 0.12 * 0.5) / 0.64 * 100)
    assert prioritize_group(group | {"quality": "flagged"})["priority"]["value"] == pytest.approx(
        clear["priority"]["value"] / 4)
    assert prioritize_group(group | {"quality": "clear", "review_status": "artifact"})["priority"]["value"] == pytest.approx(
        clear["priority"]["value"] / 4)
    technical = consolidate([a | {"category": "technical_artifact"}])[0]
    assert prioritize_group(technical | {"quality": "flagged"})["priority"]["factors"]["quality"] == 1
    assert 0 <= epoch_priority({"confidence": 0.5, "entropy": None, "margin": 0.12}) <= 100
    assert epoch_priority({}) == 0
    assert epoch_priority({"confidence": 0.55, "stage": "N1"}) == epoch_priority({"confidence": 0.55, "stage": "N3"})
    missing = prioritize_group(consolidate([a | {"score": None}])[0])
    assert missing["priority"]["components"]["magnitude"] is None
    assert sorted([clear, missing], key=ranking_key) == sorted([missing, clear], key=ranking_key)
    with pytest.raises(ValueError, match="review_invalid_priority"):
        replace(PriorityPolicy(), weights=(1,))


def test_review_budgets_measure_union_and_count_only_covered_epochs():
    rows = [evidence("a", 0, 35), evidence("b", 6, 25), evidence("c", 30, 60),
            evidence("d", 0, 31, recording="x")]
    for row in rows:
        row["evidence_ids"] = (row["id"],)
    selected, summary = select_budget(rows, ReviewBudget("minutes", 1, "cohort"))
    assert [row["id"] for row in selected] == ["a", "b", "c"]
    assert summary["unique_seconds"] == 60 and summary["unique_full_epochs"] == 2
    assert summary["unused_seconds"] == 0 and summary["selected_entries"] == 3
    _, top = select_budget(rows, ReviewBudget("percent", 20, "participant"))
    assert top["selected_groups"] == 1
    assert duration_and_epochs(interval_union(rows)) == (91, 3, 4)
    split = [evidence("a", 10, 12), evidence("b", 14, 17)]
    assert duration_and_epochs(interval_union(split)) == (5, 0, 1)
    with pytest.raises(ValueError, match="review_invalid_scope"):
        select_budget(rows, ReviewBudget())


def _fixture(tmp_path):
    registry = Registry(tmp_path / "p34")
    who = registry.register("SIM-004", "Synthetic")
    identifier = registry.import_recording(who, "example.edf", synthetic_edf(), "synthetic")
    rec = registry.recordings()[0]
    ev = {"channel": 0, "method": "flatline", "value": 0, "threshold": {"limit": 0.4, "unit": "µV"},
          "severity": "review"}
    registry.save_analysis(identifier, "quality", {"channel_ids": [0]},
                           {"scan_start": 0, "scan_end": 90},
                           [ev | {"start": 0, "end": 5}, ev | {"start": 6, "end": 12}])
    return registry, rec


def test_reviews_persist_separately_and_regrouping_flags_ambiguity(tmp_path):
    registry, rec = _fixture(tmp_path)
    sources = build_groups(registry, rec)
    assert len(sources) == 1
    group = sources[0]
    original = evidence_detail(registry, rec, group)
    save_group_review(registry, group, "artifact", "first", "human correction")
    save_group_review(registry, group, "interesting", "second")
    reopened = Registry(registry.root)
    assert [r["notes"] for r in group_history(reopened, group["id"])] == ["second", "first"]
    assert original == evidence_detail(reopened, rec, group)
    history = saved_group_reviews(reopened, rec["id"])
    split = build_groups(reopened, rec, GroupPolicy(gap_s=0))
    assert len(split) == 2
    assert all(entries[0]["mapping"] == "review_ambiguous" for entries in review_mapping(split, history).values())
    assert all(row["review_status"] == "unreviewed" for row in ranked_groups(split, history))
    same = build_groups(reopened, rec, GroupPolicy(gap_s=3))
    assert review_mapping(same, history)[same[0]["id"]][0]["mapping"] == "review_exact_membership"
    with pytest.raises(ValueError, match="review_invalid_snapshot"):
        save_group_review(registry, group | {"start": 2}, "unresolved")


def test_review_scope_and_large_synthetic_collection():
    for code in ("SC409", "SC419", "SUBJECT-9"):
        with pytest.raises(ValueError):
            check_review_recording({"participant": code, "dataset": "sleep_edf"})
    entries = [evidence(str(i), i * 5, i * 5 + 5, recording=str(i % 18)) for i in range(50_865)]
    groups = consolidate(entries, GroupPolicy(gap_s=0))
    assert sum(len(g["evidence_ids"]) for g in groups) == 50_865
    assert len({g["id"] for g in groups}) == len(groups)


def test_quality_at_the_boundary_preserves_a_known_flag():
    mask = QualityMask({"start": 10, "end": 60, "channels": [1]},
                       [{"channel": 1, "start": 10, "end": 13}])
    assert _interval_quality(mask, 1, 0, 15) == "flagged"
    assert _interval_quality(mask, 1, 55, 65) == "unassessed"
    assert _interval_quality(mask, 1, 14, 50) == "clear"
