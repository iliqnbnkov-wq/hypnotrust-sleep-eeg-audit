"""Versioned, dimensionless priorities for research review."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


COMPONENTS = ("magnitude", "duration", "recurrence", "agreement", "uncertainty")


@dataclass(frozen=True)
class PriorityPolicy:
    revision: str = "ht-priority/1"
    weights: tuple[float, ...] = (0.42, 0.12, 0.10, 0.10, 0.26)
    duration_s: float = 60.0
    recurrence_windows: int = 3
    flagged_deviation: float = 0.25
    unverified_deviation: float = 0.60
    disagreement: float = 0.80
    reviewed: float = 0.25

    def __post_init__(self):
        if (self.revision != "ht-priority/1" or len(self.weights) != len(COMPONENTS)
                or any(not math.isfinite(w) or w < 0 for w in self.weights) or sum(self.weights) <= 0
                or not math.isfinite(self.duration_s) or self.duration_s <= 0
                or self.recurrence_windows < 2
                or any(not 0 <= x <= 1 for x in (self.flagged_deviation, self.unverified_deviation,
                                                 self.disagreement, self.reviewed))):
            raise ValueError("review_invalid_priority")
        object.__setattr__(self, "weights", tuple(self.weights))


def _number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def detector_magnitude(row: dict) -> float | None:
    """Map a detector's native statistic and limit to a dimensionless excess."""
    if row["category"] not in {"signal_quality", "technical_artifact", "spectral_deviation", "temporal_deviation"}:
        return None
    detail = row.get("threshold") or {}
    limit, value = detail.get("limit"), row.get("score")
    if not (_number(limit) and _number(value) and limit >= 0):
        return None
    if detail.get("unit") == "robust z":
        value = abs(value)
    if row.get("method") == "flatline":
        return _clamp((limit - value) / limit) if limit else float(value == 0)
    if limit == 0:
        return _clamp(value) if detail.get("unit") == "fraction" else None
    excess = max(0.0, value - limit)
    return excess / (excess + limit)


def epoch_uncertainty(confidence, entropy=None, margin=None) -> float | None:
    # Entropy from staging is normalized by log(number of classes).
    inputs = ((confidence, 0.55, True), (entropy, 0.30, False), (margin, 0.15, True))
    values = [(1 - value if invert else value, weight)
              for value, weight, invert in inputs if _number(value) and 0 <= value <= 1]
    return sum(value * weight for value, weight in values) / sum(w for _, w in values) if values else None


def _score(terms: dict, lane: str, quality: str, conflicting: bool, state: str, policy: PriorityPolicy) -> dict:
    components = dict(zip(COMPONENTS, policy.weights))
    available = {name: value for name, value in terms.items() if value is not None and components[name] > 0}
    weight = sum(components[k] for k in available)
    base = sum(components[k] * v for k, v in available.items()) / weight if weight else 0.0
    quality_factor = 1.0
    if lane == "deviation":
        quality_factor = (policy.flagged_deviation if quality == "flagged" else
                          1.0 if quality == "clear" else policy.unverified_deviation)
    factors = {"quality": quality_factor, "conflict": policy.disagreement if conflicting else 1.0,
               "review": policy.reviewed if state in {"artifact", "expected_variation", "interesting"} else 1.0}
    value = 100 * base * math.prod(factors.values())
    level = "high" if value >= 67 else "medium" if value >= 34 else "low"
    return {"value": value, "level": level, "components": terms, "weights": components, "factors": factors,
            "quality": quality, "conflicting": conflicting, "policy": asdict(policy)}


def prioritize_group(group: dict, policy: PriorityPolicy = PriorityPolicy()) -> dict:
    rows = group["evidence"]
    magnitudes = [v for row in rows if (v := detector_magnitude(row)) is not None]
    uncertainty = [v for row in rows
                   if row["category"] == "stage_uncertainty"
                   and (v := epoch_uncertainty(row.get("score"), row.get("entropy"), row.get("margin"))) is not None]
    timestamps = {(row["start"], row["end"]) for row in rows}
    electrodes = [index for index in group["channel_indices"] if index >= 0]
    directions = {}
    for row in rows:
        value = row.get("score")
        if (row.get("threshold") or {}).get("unit") == "robust z" and _number(value) and value != 0:
            directions.setdefault(row["method"], set()).add(value > 0)
    factors = {"magnitude": max(magnitudes, default=None),
               "duration": _clamp((group["end"] - group["start"]) / policy.duration_s),
               "recurrence": _clamp((len(timestamps) - 1) / (policy.recurrence_windows - 1)),
               "agreement": float(len(electrodes) > 1) if group.get("eeg_comparable", False) else None,
               "uncertainty": max(uncertainty, default=None)}
    score = _score(factors, group["lane"], group.get("quality", "unavailable"),
                   any(len(signs) > 1 for signs in directions.values()),
                   group.get("review_status", "unreviewed"), policy)
    return group | {"priority": score}


def epoch_priority(row: dict, policy: PriorityPolicy = PriorityPolicy()) -> float:
    # All candidates have the same 30 s duration. Neither labels nor the
    # historical review selection are used as score inputs.
    uncertainty = epoch_uncertainty(row.get("confidence"), row.get("entropy"), row.get("margin"))
    if uncertainty is None:
        return 0.0
    score = _score({"duration": _clamp(30 / policy.duration_s), "magnitude": None, "recurrence": None,
                    "agreement": None, "uncertainty": uncertainty},
                   "uncertainty", "unavailable", False, "unreviewed", policy)
    return score["value"]


def ranking_key(group: dict):
    return (-group["priority"]["value"], group["participant"], group["recording"], group["start"],
            group["end"], group["id"])
