"""Figures and tables for the bachelor thesis, built only from results already stored in the repository.

Reads (never writes) the frozen Temporal V3 result files:

- experiments/v3_expanded_sleep_edf/results_locked_test/locked_test_report.json
  (locked test, opened once on 2026-12-17, and the secondary held-out set SC410-SC419)
- experiments/v3_expanded_sleep_edf/results_locked_test/selection.json  (candidate selection by CV)
- experiments/v3_expanded_sleep_edf/results_locked_test/cv_report_cnn.json  (candidate 4, CV)
- experiments/v3_expanded_sleep_edf/CV_LIGHTS_9H.json  (development CV: hypnogram crop vs lights-off + 9 h)

Nothing is re-run: no model is loaded, no features are read and the locked test is not evaluated again.
Every number comes from those files; the manifest records their SHA-256 so a figure can be traced back.

Usage:  python scripts/thesis/make_thesis_outputs.py [output_dir]   (default: docs/thesis)
Research result on public data (Sleep-EDF Expanded); not a clinical validation.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "v3_expanded_sleep_edf"
INPUTS = {
    "locked_test_report": EXP / "results_locked_test" / "locked_test_report.json",
    "selection": EXP / "results_locked_test" / "selection.json",
    "cv_report_cnn": EXP / "results_locked_test" / "cv_report_cnn.json",
    "cv_lights_9h": EXP / "CV_LIGHTS_9H.json",
}
STAGES = ("Wake", "N1", "N2", "N3", "REM")
STAGE_BG = {"Wake": "Будност", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "REM"}
NOTE_BG = "Изследователски резултат върху публични данни (Sleep-EDF Expanded); не е клинична валидация."


def load_inputs() -> dict:
    return {key: json.loads(path.read_text(encoding="utf-8")) for key, path in INPUTS.items()}


def _pct(value: float) -> str:
    return f"{100 * value:.2f}"


def _ci_pct(ci) -> str:
    return f"[{100 * ci[0]:.1f}; {100 * ci[1]:.1f}]" if ci else ""


def _ci(ci) -> str:
    return f"[{ci[0]:.3f}; {ci[1]:.3f}]" if ci else ""


def summary_rows(data: dict) -> list[dict]:
    """Table 1: every stored evaluation, one row each, in the order of the protocol."""
    locked = data["locked_test_report"]["sets"]
    cv = data["cv_lights_9h"]["windows"]
    entries = [
        ("Крос-валидация по участници (разработка)", "Temporal V3 (hgb+hmm)", "изрязване по хипнограма", cv["experiment"]),
        ("Крос-валидация по участници (разработка)", "Temporal V3 рецепта", "lights-off + 9 h, без хипнограма", cv["lights"]),
        ("Заключен тест (отворен веднъж)", "Temporal V3 (hgb+hmm)", "изрязване по хипнограма", locked["locked_test"]["temporal_v3"]),
        ("Заключен тест (отворен веднъж)", "Temporal V2 (замразен)", "изрязване по хипнограма", locked["locked_test"]["temporal_v2_frozen"]),
        ("Вторичен задържан набор SC410–SC419", "Temporal V3 (hgb+hmm)", "изрязване по хипнограма", locked["secondary_external"]["temporal_v3"]),
        ("Вторичен задържан набор SC410–SC419", "Temporal V2 (замразен)", "изрязване по хипнограма", locked["secondary_external"]["temporal_v2_frozen"]),
    ]
    rows = []
    for evaluation, model, window, m in entries:
        rows.append({
            "Оценка": evaluation, "Модел": model, "Прозорец": window,
            "Участници": m["participants"], "Епохи": m["epochs"],
            "Точност, %": _pct(m["accuracy"]), "95% CI, %": _ci_pct(m.get("accuracy_ci95_participant_bootstrap")),
            "Cohen's kappa": f"{m['kappa']:.3f}", "95% CI kappa": _ci(m.get("kappa_ci95_participant_bootstrap")),
            "Macro-F1": f"{m['macro_f1']:.3f}", "F1 N1": f"{m['per_stage']['N1']['f1']:.3f}",
            "ECE": f"{m['ece']:.3f}" if "ece" in m else "",
            "Точност при 80% покритие, %": _pct(m["selective_accuracy_80pct_coverage"])
            if "selective_accuracy_80pct_coverage" in m else "",
        })
    return rows


def per_stage_rows(data: dict) -> list[dict]:
    """Table 2: per-stage precision, recall and F1 on the locked test, V3 and frozen V2."""
    locked = data["locked_test_report"]["sets"]["locked_test"]
    rows = []
    for stage in STAGES:
        v3, v2 = locked["temporal_v3"]["per_stage"][stage], locked["temporal_v2_frozen"]["per_stage"][stage]
        rows.append({
            "Стадий": STAGE_BG[stage], "Епохи": v3["support"],
            "V3 precision": f"{v3['precision']:.3f}", "V3 recall": f"{v3['recall']:.3f}", "V3 F1": f"{v3['f1']:.3f}",
            "V2 precision": f"{v2['precision']:.3f}", "V2 recall": f"{v2['recall']:.3f}", "V2 F1": f"{v2['f1']:.3f}",
        })
    return rows


def candidate_rows(data: dict) -> list[dict]:
    """Table 3: the four pre-declared candidates by out-of-fold accuracy (selection.json)."""
    selection = data["selection"]
    rows = []
    for name in selection["order"]:
        rows.append({
            "Кандидат": name, "Точност OOF, %": _pct(selection["accuracy"][name]),
            "Достига 80%": "да" if selection["accuracy"][name] >= selection["target"] else "не",
            "Замразен": "да" if name == selection["frozen_candidate"] else "",
        })
    return rows


def _write_table(rows: list[dict], stem: Path, title: str) -> None:
    with stem.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = list(rows[0])
    lines = [f"# {title}", "", f"_{NOTE_BG}_", "", "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(row[key]) for key in header) + " |" for row in rows]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    return plt


def _save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", metadata={"CreationDate": None})


def figure_confusion(plt, data: dict, stem: Path) -> None:
    import numpy as np

    locked = data["locked_test_report"]["sets"]["locked_test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    labels = [STAGE_BG[s] for s in STAGES]
    for ax, key, title in [(axes[0], "temporal_v2_frozen", "Temporal V2 (замразен)"),
                           (axes[1], "temporal_v3", "Temporal V3 (hgb+hmm)")]:
        counts = np.array(locked[key]["confusion_matrix_rows_true"], dtype=float)
        share = counts / counts.sum(1, keepdims=True)
        image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{100 * share[i, j]:.0f}%\n({int(counts[i, j])})", ha="center", va="center",
                        fontsize=8, color="white" if share[i, j] > 0.55 else "black")
        ax.set_xticks(range(5), labels)
        ax.set_yticks(range(5), labels)
        ax.set_xlabel("Предсказан стадий")
        ax.set_ylabel("Експертен стадий")
        ax.set_title(f"{title}\nточност {_pct(locked[key]['accuracy'])}%, kappa {locked[key]['kappa']:.3f}")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Дял от епохите на реда")
    fig.suptitle("Заключен тест: 12 участници, 27 221 епохи (нормирано по редове)")
    _save(fig, stem)
    plt.close(fig)


def figure_stage_f1(plt, data: dict, stem: Path) -> None:
    import numpy as np

    locked = data["locked_test_report"]["sets"]["locked_test"]
    cv = data["cv_lights_9h"]["windows"]["experiment"]
    series = [("Temporal V2, заключен тест", locked["temporal_v2_frozen"], "#b8c4d6"),
              ("Temporal V3, крос-валидация", cv, "#6b8fc2"),
              ("Temporal V3, заключен тест", locked["temporal_v3"], "#1f4e8c")]
    x = np.arange(5)
    width = 0.27
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (name, metrics, color) in enumerate(series):
        values = [metrics["per_stage"][s]["f1"] for s in STAGES]
        bars = ax.bar(x + (k - 1) * width, values, width, label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, [STAGE_BG[s] for s in STAGES])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("F1 по стадии")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    _save(fig, stem)
    plt.close(fig)


def figure_participants(plt, data: dict, stem: Path) -> None:
    locked = data["locked_test_report"]["sets"]["locked_test"]
    v3 = locked["temporal_v3"]["per_participant_accuracy"]
    v2 = locked["temporal_v2_frozen"]["per_participant_accuracy"]
    order = sorted(v3, key=v3.get)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, code in enumerate(order):
        ax.plot([100 * v2[code], 100 * v3[code]], [i, i], color="#cccccc", zorder=1)
    ax.scatter([100 * v2[c] for c in order], range(len(order)), color="#b8c4d6", label="Temporal V2 (замразен)", zorder=2)
    ax.scatter([100 * v3[c] for c in order], range(len(order)), color="#1f4e8c", label="Temporal V3", zorder=3)
    ax.axvline(80, color="#999999", linestyle="--", linewidth=1)
    ax.text(80.5, len(order) - 0.6, "цел 80%", fontsize=8, color="#666666")
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Точност, %")
    ax.set_title("Заключен тест: точност по участник")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _save(fig, stem)
    plt.close(fig)


def figure_windows(plt, data: dict, stem: Path) -> None:
    cv = data["cv_lights_9h"]["windows"]
    names = [("experiment", "Изрязване по\nхипнограма"), ("lights", "lights-off + 9 h\n(без хипнограма)")]
    values = [[100 * v for v in cv[key]["per_participant_accuracy"].values()] for key, _ in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(values, showfliers=True, widths=0.45, medianprops={"color": "#1f4e8c"})
    ax.set_xticks([1, 2], [f"{label}\n{_pct(cv[key]['accuracy'])}%, kappa {cv[key]['kappa']:.3f}"
                           for key, label in names])
    ax.set_ylabel("Точност по участник, %")
    ax.set_title(f"Крос-валидация, {cv['experiment']['participants']} участници: прозорец на нощта")
    _save(fig, stem)
    plt.close(fig)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build(out_dir: Path, *, figures: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    tables = {
        "table1_summary": (summary_rows(data), "Таблица 1. Обобщени резултати"),
        "table2_locked_test_per_stage": (per_stage_rows(data), "Таблица 2. Заключен тест по стадии"),
        "table3_candidates": (candidate_rows(data), "Таблица 3. Кандидати при крос-валидация"),
    }
    for name, (rows, title) in tables.items():
        _write_table(rows, out_dir / name, title)
    made = [f"{name}.{ext}" for name in tables for ext in ("csv", "md")]
    if figures:
        plt = _style()
        for name, draw in [("figure1_confusion_locked_test", figure_confusion),
                           ("figure2_f1_per_stage", figure_stage_f1),
                           ("figure3_participants_locked_test", figure_participants),
                           ("figure4_night_window_cv", figure_windows)]:
            draw(plt, data, out_dir / name)
            made += [f"{name}.png", f"{name}.pdf"]
    manifest = {
        "note": NOTE_BG,
        "built_from_commit": git_commit(),
        "inputs_sha256": {str(path.relative_to(REPO).as_posix()): sha256(path.read_bytes()).hexdigest()
                          for path in INPUTS.values()},
        "outputs": sorted(made),
        "locked_test_reevaluated": False,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "docs" / "thesis"
    result = build(target)
    print(f"{len(result['outputs'])} files in {target}")
