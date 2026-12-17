# HypnoTrust Temporal V3: резултати

> Изследователски резултат върху публични данни (Sleep-EDF Expanded, sleep-cassette). Не е клинична валидация и не е предназначен за диагностика.

## Крос-валидация по участници (само множеството за разработка)

- Участници: 56; StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
- Commit: `2770582a4a7a0263b8291e4ff57ec0f7a9f23c13` (незаписани промени: False)
- SHA-256 на таблицата с признаци: `cc048d8bac6bc258569c02aab95a10542a3fc1d4f8102df7eaf8a1125b987c2e`
- SHA-256 на заключеното разделяне: `00cf05a076e4f4999d1445ce55a0a20a0dc71346106216b423de6ee2d0590c7a`
- Версии: {'python': '3.12.10', 'sklearn': '1.8.0', 'numpy': '2.5.0', 'pandas': '3.0.3'}
- Избран кандидат (първият с точност ≥ 80.00%): **None**

| Модел | Точност [95% CI] | Kappa [95% CI] | Macro-F1 | N1 F1 | ECE | Участници / епохи |
|---|---|---|---|---|---|---|
| rf | 76.77% [74.37%, 79.12%] | 0.684 [0.652, 0.715] | 0.707 | 0.436 | 0.074 | 56 / 146980 |
| hgb | 78.44% [76.29%, 80.38%] | 0.706 [0.679, 0.731] | 0.725 | 0.469 | 0.044 | 56 / 146980 |
| hgb+hmm | 79.83% [77.72%, 81.75%] | 0.722 [0.695, 0.748] | 0.731 | 0.454 | 0.044 | 56 / 146980 |

### rf: резултати по стадии (out-of-fold)

| Стадий | Precision | Recall | F1 | Епохи |
|---|---|---|---|---|
| Wake | 0.926 | 0.874 | 0.899 | 53605 |
| N1 | 0.384 | 0.503 | **0.436** | 16495 |
| N2 | 0.846 | 0.740 | 0.789 | 49816 |
| N3 | 0.599 | 0.786 | 0.680 | 8704 |
| REM | 0.707 | 0.761 | 0.733 | 18360 |

### hgb: резултати по стадии (out-of-fold)

| Стадий | Precision | Recall | F1 | Епохи |
|---|---|---|---|---|
| Wake | 0.930 | 0.889 | 0.909 | 53605 |
| N1 | 0.407 | 0.552 | **0.469** | 16495 |
| N2 | 0.856 | 0.759 | 0.805 | 49816 |
| N3 | 0.612 | 0.758 | 0.677 | 8704 |
| REM | 0.767 | 0.768 | 0.768 | 18360 |

### hgb+hmm: резултати по стадии (out-of-fold)

| Стадий | Precision | Recall | F1 | Епохи |
|---|---|---|---|---|
| Wake | 0.927 | 0.901 | 0.914 | 53605 |
| N1 | 0.436 | 0.473 | **0.454** | 16495 |
| N2 | 0.834 | 0.805 | 0.819 | 49816 |
| N3 | 0.644 | 0.711 | 0.676 | 8704 |
| REM | 0.776 | 0.814 | 0.794 | 18360 |

Bootstrap интервалите са по участници (2000 повторения, seed 20261216).

## Amendment 1: candidate 4 (raw-signal CNN), run 2026-12-17

Code commit fcac317 (scripts 8da0261), PyTorch 2.6.0+cu124 on the GPU, seed 42, same five folds.
Output: `cv_v3/cv_report_cnn.json`, `cv_v3/selection.json`.

| Candidate | Accuracy [95% CI] | Kappa | Macro F1 | N1 F1 |
|---|---|---|---|---|
| cnn (information only) | 78.06% [75.3, 80.4] | 0.707 | 0.734 | 0.503 |
| cnn+hmm | 79.02% [76.3, 81.3] | 0.717 | 0.737 | 0.488 |

Fold accuracies (cnn): 81.3, 71.1, 76.8, 81.4, 79.9%.

**Stop rule over candidates 1-4:** none reached 80%. The best of the four by out-of-fold accuracy is
hgb+hmm (79.83%), which was already frozen (sha256 a8a57def…) and is not refitted. The locked test is
opened once with it, as declared in PROTOCOL_AMENDMENT_1.md.