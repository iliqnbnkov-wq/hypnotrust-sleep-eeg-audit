"""Bilingual deterministic evidence and priority narratives."""

from __future__ import annotations

import math

from .i18n import translate


def _number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def describe_priority(group: dict, language: str) -> str:
    def t(key, **params):
        return translate(language, key, **params)

    score = group["priority"]
    terms = [f"{t('review_term_' + key)} {value:.2f} × {score['weights'][key]:.2f}"
             for key, value in score["components"].items() if value is not None]
    gaps = [t("review_term_" + key) for key, value in score["components"].items() if value is None]
    factors = " · ".join(f"{t('review_factor_' + key)} × {value:.2f}" for key, value in score["factors"].items())
    return t("review_rank_explanation", score=f"{score['value']:.2f}", components=" · ".join(terms) or "—",
             factors=factors, missing=", ".join(gaps) or "—")


def describe_evidence(row: dict, group: dict, language: str) -> str:
    def t(key, **params):
        return translate(language, key, **params)

    threshold = row.get("threshold") or {}
    reference = row.get("reference") or {}
    value, statistic = row.get("value"), row.get("score")
    unit = row.get("unit")
    limit, median = threshold.get("limit"), threshold.get("median")
    missing = []
    for absent, key in ((not _number(value), "review_measurement"), (not unit, "unit"),
                        (not reference, "reference"), (not _number(limit), "review_limit"),
                        (group["quality"] == "unassessed", "quality_state")):
        if absent:
            missing.append(t(key))
    parts = [t("review_measured", method=t(row["method"]), channel=t(row["channel"]),
               start=f"{row['start']:.3f}", end=f"{row['end']:.3f}",
               value=f"{value:.5g}" if _number(value) else "—", unit=t(unit) if unit else "—")]
    if reference.get("rule"):
        parts.append(t("review_reference", reference=t(reference["rule"])))
    if _number(median) and "measured" in threshold and _number(value):
        parts.append(t("review_delta_reference", reference=f"{median:.5g}", difference=f"{value - median:+.5g}",
                       unit=t(unit) if unit else "—"))
    if _number(limit) and _number(statistic):
        test = abs(statistic) if threshold.get("unit") == "robust z" else statistic
        comparison = threshold.get("operator", "≤" if row["method"] in {"flatline", "uncertain_prediction"} else ">")
        parts.append(t("review_detector", statistic=f"{statistic:.5g}", limit=f"{limit:.5g}",
                       comparison=comparison, tested=f"{test:.5g}", difference=f"{test - limit:+.5g}",
                       unit=t(threshold.get("unit") or "—")))
        if row["method"] == "uncertain_prediction":
            parts.append(t("review_queue_membership"))
    else:
        parts.append(t("review_detector_unavailable"))
    if threshold.get("sequence"):
        parts.append(t("finding_transition_context", sequence=" → ".join(threshold["sequence"])))
    if "sample_fraction" in threshold:
        parts.append(t("finding_resp_context", minimum=f"{threshold['minimum']:.5g}",
                       maximum=f"{threshold['maximum']:.5g}", n=threshold["valid_samples"],
                       percent=f"{100*threshold['sample_fraction']:.1f}"))
    parts.extend([t("review_qa_" + group["quality"]), describe_priority(group, language),
                  t("review_missing", fields=", ".join(missing) or "—"), t("review_inspect_" + group["lane"])])
    return " ".join(parts)
