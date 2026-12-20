"""Thesis tables and figures are built only from stored results and repeat them exactly."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "thesis" / "make_thesis_outputs.py"


def _module():
    spec = importlib.util.spec_from_file_location("make_thesis_outputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_tables_repeat_the_stored_locked_test_result(tmp_path):
    manifest = _module().build(tmp_path, figures=False)
    report = json.loads((REPO / "experiments/v3_expanded_sleep_edf/results_locked_test/locked_test_report.json")
                        .read_text(encoding="utf-8"))["sets"]["locked_test"]
    summary = _rows(tmp_path / "table1_summary.csv")
    v3 = next(r for r in summary if r["Оценка"].startswith("Заключен") and "V3" in r["Модел"])
    v2 = next(r for r in summary if r["Оценка"].startswith("Заключен") and "V2" in r["Модел"])
    assert v3["Точност, %"] == f"{100 * report['temporal_v3']['accuracy']:.2f}" == "75.93"
    assert v3["Cohen's kappa"] == "0.675" and v3["Macro-F1"] == "0.717"
    assert int(v3["Участници"]) == 12 and int(v3["Епохи"]) == 27221
    assert v2["Точност, %"] == "59.33"
    stages = _rows(tmp_path / "table2_locked_test_per_stage.csv")
    assert sum(int(r["Епохи"]) for r in stages) == 27221
    assert manifest["locked_test_reevaluated"] is False
    assert len(manifest["inputs_sha256"]) == 4


def test_candidate_table_matches_the_stop_rule(tmp_path):
    _module().build(tmp_path, figures=False)
    rows = _rows(tmp_path / "table3_candidates.csv")
    assert [r["Кандидат"] for r in rows] == ["rf", "hgb", "hgb+hmm", "cnn+hmm"]
    assert all(r["Достига 80%"] == "не" for r in rows)
    assert [r["Кандидат"] for r in rows if r["Замразен"] == "да"] == ["hgb+hmm"]


def test_figures_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    manifest = _module().build(tmp_path)
    for name in manifest["outputs"]:
        assert (tmp_path / name).stat().st_size > 0
    assert sum(name.endswith(".pdf") for name in manifest["outputs"]) == 4
