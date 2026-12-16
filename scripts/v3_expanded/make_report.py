"""Render the Temporal V3 report (Bulgarian, Markdown) from the JSON outputs.

Every number in the report is read from cv_report.json or locked_test_report.json,
and each section names the commit, feature-table SHA-256, split SHA-256 and seed.

Usage: python -P -E make_report.py <cv_dir> <final_dir or -> <out.md>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

STAGES = ("Wake", "N1", "N2", "N3", "REM")
NOTE = ("Изследователски резултат върху публични данни (Sleep-EDF Expanded, sleep-cassette). "
        "Не е клинична валидация и не е предназначен за диагностика.")


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"  # two decimals so 0.7998 is not shown as 80.0%


def ci(v: list[float], as_pct: bool = True) -> str:
    return f"[{pct(v[0])}, {pct(v[1])}]" if as_pct else f"[{v[0]:.3f}, {v[1]:.3f}]"


def stage_table(m: dict) -> list[str]:
    rows = ["| Стадий | Precision | Recall | F1 | Епохи |", "|---|---|---|---|---|"]
    for s in STAGES:
        p = m["per_stage"][s]
        rows.append(f"| {s} | {p['precision']:.3f} | {p['recall']:.3f} | **{p['f1']:.3f}** | {p['support']} |" if s == "N1"
                    else f"| {s} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | {p['support']} |")
    return rows


def summary_row(label: str, m: dict) -> str:
    return (f"| {label} | {pct(m['accuracy'])} {ci(m['accuracy_ci95_participant_bootstrap'])} | "
            f"{m['kappa']:.3f} {ci(m['kappa_ci95_participant_bootstrap'], False)} | {m['macro_f1']:.3f} | "
            f"{m['per_stage']['N1']['f1']:.3f} | {m.get('ece', float('nan')):.3f} | {m['participants']} / {m['epochs']} |")


HEADER = ["| Модел | Точност [95% CI] | Kappa [95% CI] | Macro-F1 | N1 F1 | ECE | Участници / епохи |",
          "|---|---|---|---|---|---|---|"]


def main(cv_dir: Path, final_dir: Path | None, out: Path) -> int:
    cv = json.loads((cv_dir / "cv_report.json").read_text(encoding="utf-8"))
    lines = ["# HypnoTrust Temporal V3: резултати", "", f"> {NOTE}", ""]
    if cv.get("dry_run"):
        lines += ["> **ПРОБНО ПУСКАНЕ** върху част от данните за разработка. Не се използва за избор на модел.", ""]
    lines += ["## Крос-валидация по участници (само множеството за разработка)", "",
              f"- Участници: {cv['n_participants']}; {cv['cv']}",
              f"- Commit: `{cv['git_commit']}` (незаписани промени: {cv['worktree_dirty']})",
              f"- SHA-256 на таблицата с признаци: `{cv['features_sha256']}`",
              f"- SHA-256 на заключеното разделяне: `{cv['locked_split_sha256']}`",
              f"- Версии: {cv['versions']}",
              f"- Избран кандидат (първият с точност ≥ {pct(cv['target_accuracy'])}): **{cv['selected']}**", ""]
    lines += HEADER + [summary_row(name, m) for name, m in cv["candidates"].items()] + [""]
    for name, m in cv["candidates"].items():
        lines += [f"### {name}: резултати по стадии (out-of-fold)", ""] + stage_table(m) + [""]
    if final_dir is not None:
        rep = json.loads((final_dir / "locked_test_report.json").read_text(encoding="utf-8"))
        fz = rep["frozen_model"]
        lines += ["## Еднократна оценка върху заключения тестов набор", "",
                  f"- Замразен модел: {fz['model']}, SHA-256 `{fz['model_sha256']}`, замразен {fz['frozen_at_utc']}",
                  f"- Commit при замразяване: `{fz['git_commit']}`; при оценка: `{rep['git_commit']}`",
                  f"- Temporal V2 (замразен, непроменен): SHA-256 `{rep['v2_model_sha256']}`", ""]
        titles = {"locked_test": "Заключен тест (основна крайна точка)",
                  "secondary_external": "Вторично външно множество SC410–SC419 (само за сведение)"}
        for role, r in rep["sets"].items():
            lines += [f"### {titles[role]}", "", f"Участници: {', '.join(r['participants'])}",
                      f"SHA-256 на признаците: `{r['features_sha256']}`", ""]
            lines += HEADER + [summary_row("Temporal V3", r["temporal_v3"]), summary_row("Temporal V2 (база)", r["temporal_v2_frozen"])] + [""]
            lines += ["Temporal V3 по стадии:", ""] + stage_table(r["temporal_v3"]) + [""]
            lines += ["Temporal V2 по стадии:", ""] + stage_table(r["temporal_v2_frozen"]) + [""]
        m = rep["sets"]["locked_test"]["temporal_v3"]
        verdict = "достигнат" if m["accuracy"] >= 0.80 else "НЕ е достигнат"
        lines += [f"**Критерий на протокола (точност ≥ 80% като точкова оценка): {verdict}** "
                  f"({pct(m['accuracy'])}, 95% CI {ci(m['accuracy_ci95_participant_bootstrap'])}, kappa {m['kappa']:.3f}).", ""]
    lines += ["Bootstrap интервалите са по участници (2000 повторения, seed 20261216).", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    final = None if sys.argv[2] == "-" else Path(sys.argv[2])
    sys.exit(main(Path(sys.argv[1]), final, Path(sys.argv[3])))
