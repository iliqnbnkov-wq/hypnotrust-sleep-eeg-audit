"""Unit and contract tests for HT-P3-006 UX contracts, fixtures, tokens, and i18n."""

from __future__ import annotations

import time

import numpy as np

from hypnotrust.studio.ux.contracts import (
    REVIEW_BUDGETS,
    FindingsQuery,
    apply_review_budget,
    filter_findings,
    validate_finding_contract,
)
from hypnotrust.studio.ux.fixtures import (
    synthetic_biomarker_cohort_fixture,
    synthetic_findings_fixture,
    synthetic_respiratory_fixture,
)
from hypnotrust.studio.ux.i18n import UX_MESSAGES, ux_translate
from hypnotrust.studio.ux.tokens import DARK_TOKENS, LIGHT_TOKENS


def test_finding_contract_validation_and_fixture():
    rows = synthetic_findings_fixture("rec-001", "P-01")
    assert len(rows) == 45
    for row in rows:
        assert validate_finding_contract(row) == []
        assert row["is_synthetic"] is True

    broken = dict(rows[0])
    del broken["channel"]
    broken["end"] = broken["start"] - 1.0
    broken["review_status"] = "invalid_state"
    missing = validate_finding_contract(broken)
    assert "channel" in missing
    assert "valid_interval(end>=start)" in missing
    assert "valid_review_status" in missing


def test_review_budgets_and_large_synthetic_findings_performance():
    base = synthetic_findings_fixture()
    large = []
    for i in range(250):  # 250 * 45 = 11,250 findings
        for item in base:
            copy = dict(item)
            copy["id"] = f"{item['id']}-{i}"
            large.append(copy)
    assert len(large) == 11250

    t0 = time.perf_counter()
    for budget, expected in [
        ("budget_top_10", 10),
        ("budget_top_25", 25),
        ("budget_top_50", 50),
        ("budget_top_100", 100),
        ("budget_pct_10", 1125),
        ("budget_pct_25", 2812),
        ("budget_all", 11250),
    ]:
        sliced = apply_review_budget(large, budget)
        assert len(sliced) == expected
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5  # Fast bounded slicing on 11,250 rows

    filtered = filter_findings(
        base,
        FindingsQuery(
            categories=("signal_quality",),
            priorities=("priority_high",),
            search_text="fpz",
            budget="budget_top_10",
        ),
    )
    assert filtered and all(r["category"] == "signal_quality" for r in filtered)
    assert set(REVIEW_BUDGETS) == {
        "budget_top_10", "budget_top_25", "budget_top_50", "budget_top_100",
        "budget_pct_10", "budget_pct_25", "budget_all",
    }


def test_respiratory_and_biomarker_synthetic_fixtures():
    resp = synthetic_respiratory_fixture(0.0, 120.0)
    assert resp["is_synthetic"] is True
    assert len(resp["signals"]) == 7
    airflow = next(s for s in resp["signals"] if s["kind"] == "Airflow")
    assert np.isnan(airflow["values"]).any()  # Intentional missing-signal interval
    assert len(resp["expert_events"]) >= 1
    assert len(resp["candidate_events"]) >= 1
    assert all(e["origin"] == "expert_annotation" for e in resp["expert_events"])
    assert all(e["origin"] == "experimental_detector" for e in resp["candidate_events"])

    bio = synthetic_biomarker_cohort_fixture()
    assert len(bio) >= 4
    assert all("provenance" in row for row in bio)


def test_bilingual_vocabulary_and_theme_tokens():
    for key, (en, bg) in UX_MESSAGES.items():
        assert en.strip() and bg.strip(), f"Empty translation for {key}"
        assert ux_translate("en", key) == en
        assert ux_translate("bg", key) == bg
    assert LIGHT_TOKENS.mode == "light" and DARK_TOKENS.mode == "dark"
    assert LIGHT_TOKENS.bg_app != DARK_TOKENS.bg_app
    assert LIGHT_TOKENS.ink != DARK_TOKENS.ink
