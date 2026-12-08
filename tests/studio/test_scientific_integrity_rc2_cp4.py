"""Synthetic snapshot and export; isolate optional data, plots and signal readers."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from hypnotrust.studio import report_integrity as integrity
from hypnotrust.studio.i18n import translate
from hypnotrust.studio.scientific_integrity import analysis_coverage, coverage_rows


def isolated_exporter():
    modules = {}
    def unused(*args, **kwargs):
        raise AssertionError("Unexpected data or figure dependency")
    dependencies = {"findings": "REVIEW_KINDS explanation findings", "report_figures": "hypnogram pdf_report png wave",
                    "review_capabilities": "assess_capabilities",
                    "review_report": "evidence_explanation report_review review_summary_fields stage_label stage_provenance_text",
                    "signal_io": "open_edf read_window", "sleep": "stage_summary", "spectral": "display_indices"}
    for name, symbols in dependencies.items():
        module = ModuleType("hypnotrust.studio." + name)
        for symbol in symbols.split():
            setattr(module, symbol, unused)
        modules[module.__name__] = module
    spec = spec_from_file_location("hypnotrust.studio._synthetic_export", Path(integrity.__file__).with_name("report.py"))
    exporter = module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(exporter)
    return exporter


class SnapshotTests(unittest.TestCase):
    def test_bilingual_export_and_tamper_detection(self):
        exporter = isolated_exporter()
        recording = {"id": "synthetic", "digest": "synthetic", "duration": 28800}
        coverage = analysis_coverage({"quality": {"result": {"features": [
            {"channel": 0, "start": 0, "end": 300}]}, "settings": {"start": 0, "end": 305}}}, recording)
        report = {"schema": integrity.REPORT_SCHEMA, "recording": recording, "coverage": coverage,
                  "findings": [], "stages": {}, "analyses": {}, "review": {"source_revisions": {}, "groups": [],
                  "decision_revision_cutoff": None, "grouping": {"revision": "test"}, "prioritization": {"revision": "test"}}}
        live = exporter._stamp_report_provenance(report)
        snapshot = exporter.with_report_provenance(live, captured_at="2026-01-01T00:00:00Z")
        expected = snapshot["report_provenance"]["report_id"]
        self.assertNotEqual(live["report_provenance"]["report_id"], expected)
        labels = []
        for lang in ("en", "bg"):
            tr = lambda key: translate(lang, key)
            rows = list(coverage_rows(coverage, tr))
            self.assertIn("1.04%", [row[tr("recording_coverage")] for row in rows])
            archive = exporter.json_report(snapshot, lang, expected_report_id=expected)
            content = json.loads(archive)
            labels.append(content["limitations"])
            self.assertEqual(content["language"], lang)
            self.assertEqual(integrity.load_report_archive(archive, expected_report_id=expected), snapshot)
            content["recording"]["duration"] = 1
            with self.assertRaises(integrity.ReportIntegrityError):
                integrity.load_report_archive(json.dumps(content), expected_report_id=expected)
        self.assertNotEqual(*labels)


if __name__ == "__main__":
    unittest.main()
