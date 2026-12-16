"""Evidence for frozen model evaluation and elapsed signal support."""

from collections import defaultdict
from math import isfinite

METHODS = ("spectral", "quality", "staging")


def fitting_membership(digest, evidence=None):
    """Use only auditor-verified recording digest attestations for this release.

    An attestation explicitly identifies both recording and participant membership.
    No historical attestations are available in this revision.
    """
    result = {}
    for purpose in ("training", "calibration"):
        item = (evidence or {}).get(purpose, {}).get(digest, {})
        recording, person = item.get("recording_member"), item.get("participant_member")
        stratum = "membership_unknown"
        if item.get("source"):
            if recording is True and person is not False:
                stratum = "fitted_recording"
            elif recording is False and person is True:
                stratum = "unseen_known_participant"
            elif person is False and recording is not True:
                stratum = "independent_participant"
        result[purpose] = {"stratum": stratum, "evidence": item.get("source")}
    return result


def evaluation_group(membership, variant):
    """Calibration exposure applies only to the calibrated variant."""
    return (membership["training"]["stratum"],
            membership["calibration"]["stratum"] if variant == "v3b" else "calibration_unused")


def interval_union(intervals, duration):
    bounded = []
    for start, end in intervals:
        if all(isinstance(v, (float, int)) and isfinite(v) for v in (start, end)):
            start, end = max(0., start), min(duration, end)
            if end > start:
                bounded.append((start, end))
    merged = []
    for start, end in sorted(bounded):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def measured_channels(rows, duration):
    channels = defaultdict(list)
    for row in rows:
        sample = row.get("sample_support", {})
        channels[str(row["channel"])].append((sample.get("sample_start_s", row.get("start")),
                                             sample.get("sample_end_s", row.get("end"))))
    return {channel: interval_union(spans, duration) for channel, spans in channels.items()}


def analysis_coverage(analysis, recording):
    duration = recording["duration"]
    details, methods, combined = [], {}, []
    for kind in METHODS:
        entry = analysis.get(kind, {})
        result, settings = entry.get("result", {}), entry.get("settings", {})
        saved = result.get("coverage", result)
        requested = [saved.get("requested_start", settings.get("start")),
                     saved.get("requested_end", settings.get("end"))]
        channels = dict(result.get("measured_intervals_by_channel", {}))
        if kind == "staging":
            channels = {None: [(r["start"], r["start"] + 30) for r in result.get("epochs", [])]}
        elif kind == "spectral" and not channels:
            channels = measured_channels(result.get("channels", []), duration)
        elif kind == "quality" and not channels:
            channels = measured_channels(result.get("features", []), duration)
        if not channels and saved.get("scan_start") is not None and kind == "quality":
            channels[None] = [(saved["scan_start"], saved.get("scan_end"))]
        for channel in settings.get("channel_ids", []) if kind != "staging" else ():
            channels.setdefault(str(channel), [])
        method = []
        for channel, spans in (channels or {None: []}).items():
            measured = interval_union(spans, duration) if entry.get("status", "complete") == "complete" else []
            seconds = sum(b - a for a, b in measured)
            fraction = seconds / duration if duration > 0 else None
            status = ("pending" if not entry else "unavailable" if not measured else
                      "complete" if measured == [[0, duration]] else "partial")
            details.append(dict(kind=kind, channel=channel, duration=duration, requested=requested,
                                measured=measured, analyzed_seconds=seconds, coverage_fraction=fraction, status=status))
            method.extend(measured)
        merged = interval_union(method, duration)
        methods[kind] = sum(b - a for a, b in merged)
        combined.extend(merged)
    intervals = interval_union(combined, duration)
    seconds = sum(b - a for a, b in intervals)
    return dict(analyzed_seconds=seconds, coverage_percent=100 * seconds / duration if duration > 0 else 0.,
                intervals=intervals, by_method_seconds=methods, details=details)


def coverage_rows(coverage, translate):
    for row in coverage["details"]:
        yield {translate("kind"): translate(row["kind"]), translate("channel"): row["channel"] or "—",
               translate("duration"): row["duration"], translate("requested_seconds"): row["requested"],
               translate("measured_seconds"): row["measured"], translate("analyzed_seconds"): row["analyzed_seconds"],
               translate("recording_coverage"): f"{100 * row['coverage_fraction']:.2f}%" if row["duration"] else "—",
               translate("analysis_state"): translate(row["status"])}
