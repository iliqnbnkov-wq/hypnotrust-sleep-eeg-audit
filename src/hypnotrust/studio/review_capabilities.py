"""Capability decisions grounded in verified channel metadata and bounded probes."""

from __future__ import annotations

import math

import numpy as np

from hypnotrust.constants import STAGE_ORDER
from .cap import respiratory_endpoint_requirements
from .cohort_analysis import verified_annotations
from .findings import RESPIRATORY_KINDS
from .quality import DEFAULT_QUALITY, MIN_BASELINE
from .review_contracts import CapabilityAssessment, RespiratoryEvidence
from .review_signals import verified_review_source
from .review_store import evidence_revisions
from .signal_io import open_edf, read_interval
from .sleep import _required_labels, inputs_supported, model_status, recording_annotations
from .sleep_edf import approved_night


CAPABILITIES = ("eeg_visualization", "spectral_analysis", "sleep_inference", "reference_architecture",
                "signal_quality", "statistical_deviations", "stage_uncertainty",
                "respiratory_visualization", "oxygen_analysis", "respiratory_event_evaluation", "eeg_biomarkers")


def _probes(edf, recording):
    length = min(8.0, recording["duration"])
    starts = sorted({0.0, (recording["duration"] - length) / 2, recording["duration"] - length})
    result = {}
    for channel in recording["channels"]:
        entry = {"unit": channel.get("unit"), "fs_hz": channel.get("fs"), "probes": [],
                 "usable": False, "nonconstant": False, "complete": True, "oxygen_valid": False}
        for start in starts:
            try:
                trace = read_interval(edf, channel, start, start + length)
            except (ValueError, IndexError, OSError):
                entry["complete"] = False
                continue
            usable = np.isfinite(trace.values)
            fraction = float(np.mean(usable))
            finite = trace.values[usable]
            entry["probes"].append({"start": start, "end": start + length, "finite_fraction": fraction,
                                    "samples": len(usable)})
            entry["unit"] = trace.unit
            entry["complete"] &= fraction == 1
            entry["usable"] |= bool(finite.size)
            entry["nonconstant"] |= bool(finite.size > 1 and np.ptp(finite) > 0)
            entry["oxygen_valid"] |= trace.unit == "%" and bool(np.any((finite >= 0) & (finite <= 100)))
        result[channel["index"]] = entry
    return result


def assess_capabilities(registry, recording: dict, respiratory: RespiratoryEvidence | None = None,
                        *, revisions: dict[str, str] | None = None) -> CapabilityAssessment:
    result: CapabilityAssessment = {"schema": "ht-capabilities/1", "recording": recording["id"], "checks": {}}
    checks = result["checks"]

    def put(key, state, reasons, channels=(), **evidence):
        checks[key] = {"status": state, "reasons": list(reasons), "channels": list(channels), "evidence": evidence}

    try:
        path = verified_review_source(registry, recording)
        edf = open_edf(path)
    except (ValueError, OSError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "review_source_unverified"
        for key in CAPABILITIES:
            put(key, "unavailable", [reason])
        return result

    signals = _probes(edf, recording)
    duration = recording["duration"]
    channels = recording["channels"]
    eeg = [ch["index"] for ch in channels if ch["kind"] == "EEG"]
    readable = [i for i in eeg if signals[i]["usable"]]
    spectral = [i for i in readable if duration >= 2 and signals[i]["unit"] == "µV"
                and signals[i]["fs_hz"] > 8 and signals[i]["nonconstant"]
                and any(p["samples"] >= 8 and p["finite_fraction"] == 1 for p in signals[i]["probes"])]

    def channel_decision(key, present, eligible, missing_reason):
        if not eligible:
            put(key, "unavailable", [missing_reason], (), probes={i: signals[i] for i in present})
        else:
            complete = set(present) == set(eligible) and all(signals[i]["complete"] for i in eligible)
            put(key, "supported" if complete else "partial",
                ["capability_probe_verified" if complete else "capability_channel_subset"],
                eligible, probes={i: signals[i] for i in present})

    channel_decision("eeg_visualization", eeg, readable,
                     "capability_eeg_missing" if not eeg else "capability_signal_invalid")
    channel_decision("spectral_analysis", eeg, spectral,
                     "capability_spectral_prerequisites" if eeg else "capability_eeg_missing")
    qa_channels = [i for i in readable if signals[i]["unit"] == "µV" and duration >= DEFAULT_QUALITY["window"]]
    channel_decision("signal_quality", eeg, qa_channels, "capability_quality_prerequisites")

    revision = evidence_revisions(registry, recording["id"]) if revisions is None else revisions
    model_reasons = []
    state = model_status()
    if state != "model_available":
        model_reasons.append(state)
    if duration < 30:
        model_reasons.append("short_window")
    required_indices = []
    if not inputs_supported(channels):
        model_reasons.append("incompatible_model_channels")
    else:
        labels = set(_required_labels(channels))
        required_indices = [ch["index"] for ch in channels if ch["label"] in labels]
        if sum(math.ceil(duration * signals[i]["fs_hz"]) for i in required_indices) > 30_000_000:
            model_reasons.append("staging_size")
        if not all(signals[i]["usable"] and signals[i]["nonconstant"] for i in required_indices):
            model_reasons.append("capability_signal_invalid")
    partial = not model_reasons and any(not signals[i]["complete"] for i in required_indices)
    put("sleep_inference", "unavailable" if model_reasons else "partial" if partial else "supported",
        model_reasons or ["capability_channel_subset" if partial else "capability_frozen_model_ready"],
        required_indices, saved_revision=revision.get("staging"))

    try:
        if approved_night(recording):
            annotation = verified_annotations(registry, recording)
            epochs, ref = annotation["epochs"], annotation["id"]
        else:
            annotation = recording_annotations(registry, recording["id"], edf=edf)
            epochs, ref = annotation["epochs"], annotation["provenance"]
        total = int(duration // 30)
        known = sum(row["stage"] in STAGE_ORDER and 0 <= row["start"] <= duration - 30 and row["start"] % 30 == 0
                    for row in epochs)
        refs = ["capability_reference_complete" if known == total and known else
                "capability_reference_partial" if known else "capability_reference_missing"]
        put("reference_architecture", "supported" if known == total and known else "partial" if known else "unavailable",
            refs, known_epochs=known, total_epochs=total, reference=ref)
    except (ValueError, OSError) as exc:
        put("reference_architecture", "unavailable", [str(exc) if isinstance(exc, ValueError) else
                                                       "capability_reference_missing"])

    with registry.connect() as db:
        deviation = db.execute("""
            SELECT COUNT(*) AS n, SUM(CASE WHEN json_extract(value,'$.status')='ok' THEN 1 ELSE 0 END) AS usable
            FROM analyses,json_each(result,'$.baselines') WHERE analyses.id=?
        """, (revision.get("deviations"),)).fetchone()
        probabilities = db.execute("""
            SELECT COUNT(*) AS n FROM analyses,json_each(result,'$.epochs')
            WHERE analyses.id=? AND json_type(value,'$.confidence') IN ('real','integer')
        """, (revision.get("staging"),)).fetchone()[0]
    if not qa_channels or duration < MIN_BASELINE * DEFAULT_QUALITY["window"]:
        put("statistical_deviations", "unavailable", ["capability_baseline_duration"], qa_channels)
    elif deviation["usable"]:
        state = "supported" if deviation["usable"] == deviation["n"] else "partial"
        put("statistical_deviations", state, ["capability_baseline_saved"], qa_channels,
            usable_baselines=deviation["usable"], all_baselines=deviation["n"],
            source_revision=revision.get("deviations"))
    else:
        cause = "capability_baseline_unavailable" if revision.get("deviations") else "capability_baseline_pending"
        put("statistical_deviations", "partial", [cause], qa_channels, minimum_windows=MIN_BASELINE)

    total = int(duration // 30)
    if probabilities:
        put("stage_uncertainty", "supported" if probabilities >= total > 0 else "partial",
            ["capability_uncertainty_saved"], required_indices, scored_epochs=probabilities, total_epochs=total,
            source_revision=revision["staging"])
    else:
        put("stage_uncertainty", "unavailable" if model_reasons else "partial",
            ["capability_uncertainty_pending", *model_reasons], required_indices)

    resp = [ch["index"] for ch in channels if ch["kind"] in RESPIRATORY_KINDS]
    resp_good = [i for i in resp if signals[i]["usable"]]
    channel_decision("respiratory_visualization", resp, resp_good, "capability_resp_missing")
    oxygen = [ch["index"] for ch in channels if ch["kind"] == "SpO2"]
    ox_good = [i for i in oxygen if signals[i]["oxygen_valid"] and signals[i]["fs_hz"] >= 1]
    channel_decision("oxygen_analysis", oxygen, ox_good,
                     "capability_spo2_prerequisites" if oxygen else "capability_spo2_missing")
    reference = None
    if (respiratory and respiratory.get("schema") == "ht-respiratory-evidence/1"
            and respiratory.get("recording") == recording["id"]
            and respiratory.get("recording_sha256") == recording["digest"]
            and respiratory.get("time_base") == "elapsed_seconds" and respiratory.get("alignment_verified")
            and respiratory.get("alignment_provenance") and respiratory.get("reference_revision")
            and all(ev.get("recording") == recording["id"] and ev.get("source") == "expert_reference"
                    and ev.get("source_revision") == respiratory["reference_revision"]
                    and 0 <= ev.get("start", -1) < ev.get("end", -1) <= duration
                    for ev in respiratory.get("expert_events", ()) )):
        reference = respiratory["reference_revision"]
    requirements = respiratory_endpoint_requirements(
        [ch for ch in channels if ch["index"] in resp_good and (ch["kind"] != "SpO2" or ch["index"] in ox_good)],
        aligned_expert_event_revision=reference)
    put("respiratory_event_evaluation", "not_implemented" if requirements["requirements_met"] else "unavailable",
        ["capability_resp_evaluation_future"] if requirements["requirements_met"] else requirements["missing"],
        resp_good, reference_revision=reference)
    put("eeg_biomarkers", "partial" if spectral and duration >= 30 else "unavailable",
        ["capability_biomarker_future"] if spectral and duration >= 30 else ["capability_biomarker_prerequisites"],
        spectral)
    return result
