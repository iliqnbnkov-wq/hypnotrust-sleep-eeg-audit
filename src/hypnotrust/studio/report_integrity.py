"""Canonical content identifiers and verification of archived Studio reports."""

from __future__ import annotations

from hashlib import sha256
from hmac import compare_digest
import json
import re


REPORT_SCHEMA = "hypnotrust-studio-report/2"
PROVENANCE_SCHEMA = "ht-report-provenance/1"
EXPORT_FIELDS = ("language", "limitations", "review_actions")
REPORT_ID_PATTERN = re.compile(r"[0-9a-f]{64}")


class ReportIntegrityError(ValueError):
    """A report could not be verified using its declared content identity."""


def canonical_report_id(report: dict) -> str:
    """Hash the prepared report and exclude only its own provenance identifier."""
    manifest = report["report_provenance"].copy()
    manifest.pop("report_id", None)
    canonical = report | {"report_provenance": manifest}
    try:
        encoded = json.dumps(canonical, ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as error:
        raise ReportIntegrityError("report_archive_invalid") from error
    return sha256(encoded).hexdigest()


def verify_report_integrity(report: dict, *, expected_report_id: str | None = None) -> str:
    """Verify canonical content, optionally against a separately trusted identifier.

    An embedded identifier establishes self-consistency. This check provides no
    signature, author identity or independent validation of scientific claims.
    """
    if not isinstance(report, dict):
        raise ReportIntegrityError("report_archive_invalid")
    manifest = report.get("report_provenance")
    if manifest is not None and not isinstance(manifest, dict):
        raise ReportIntegrityError("report_archive_invalid")
    if (report.get("schema") != REPORT_SCHEMA or manifest is None
            or manifest.get("schema") != PROVENANCE_SCHEMA or "report_id" not in manifest):
        raise ReportIntegrityError("report_archive_unverifiable")

    declared = manifest["report_id"]
    if not isinstance(declared, str) or REPORT_ID_PATTERN.fullmatch(declared) is None:
        raise ReportIntegrityError("report_integrity_invalid_id")
    actual = canonical_report_id(report)
    if not compare_digest(declared, actual):
        raise ReportIntegrityError("report_integrity_mismatch")
    if expected_report_id is not None:
        if (not isinstance(expected_report_id, str)
                or not expected_report_id.isascii()
                or REPORT_ID_PATTERN.fullmatch(expected_report_id.lower()) is None):
            raise ReportIntegrityError("report_integrity_invalid_expected_id")
        if not compare_digest(actual, expected_report_id.lower()):
            raise ReportIntegrityError("report_integrity_expected_mismatch")
    return actual


def _unique_json_object(items: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON member")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def load_report_archive(export: str | bytes, *, expected_report_id: str | None = None) -> dict:
    """Restore and verify a prepared report from the UTF-8 JSON export."""
    try:
        if isinstance(export, bytes):
            export = export.decode("utf-8-sig")
        report = json.loads(export, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReportIntegrityError("report_archive_invalid") from error
    if not isinstance(report, dict):
        raise ReportIntegrityError("report_archive_invalid")
    for field in EXPORT_FIELDS:
        report.pop(field, None)
    findings = report.get("findings")
    if not isinstance(findings, list) or any(not isinstance(finding, dict) for finding in findings):
        raise ReportIntegrityError("report_archive_invalid")
    for finding in findings:
        finding.pop("explanation", None)

    verify_report_integrity(report, expected_report_id=expected_report_id)
    return report
