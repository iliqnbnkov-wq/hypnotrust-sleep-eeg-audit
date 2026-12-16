"""Shared model, sequence-decoding and metric code for Temporal V3."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

STAGES = ("Wake", "N1", "N2", "N3", "REM")
SEED = 42


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "__" in c]


# Candidates in protocol order (fixed hyper-parameters, no search).
def make_model(name: str):
    if name == "rf":  # Temporal V2 recipe from configs/baseline_v1.yaml
        return RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_leaf=3,
                                      class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, class_weight="balanced",
                                              early_stopping=False, random_state=SEED)
    raise ValueError(name)


def transition_model(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Stage prior and first-order transition matrix from training labels (Laplace smoothed)."""
    idx = {s: i for i, s in enumerate(STAGES)}
    trans = np.ones((5, 5))
    for _, g in df.sort_values(["Subject", "Recording", "Epoch"]).groupby(["Subject", "Recording"], sort=False):
        y = g["Stage"].map(idx).to_numpy()
        np.add.at(trans, (y[:-1], y[1:]), 1)
    trans /= trans.sum(1, keepdims=True)
    prior = df["Stage"].map(idx).value_counts().reindex(range(5), fill_value=0).to_numpy() + 1.0
    return prior / prior.sum(), trans


def viterbi_decode(proba: np.ndarray, prior: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Hybrid HMM decoding: emissions are p(stage|x) / p_train(stage).

    The base models are fitted with balanced class weights, so the class prior they
    learned is uniform and p(stage|x) is already proportional to p(x|stage). Dividing
    by the empirical prior again (the first CV run did this) double-corrects and pushes
    predictions towards N1 and N3. ``prior`` is used only for the initial state.
    """
    log_e = np.log(np.clip(proba, 1e-9, None))
    log_t = np.log(trans)
    n = len(proba)
    score = np.log(prior) + log_e[0]
    back = np.zeros((n, 5), dtype=np.int64)
    for t in range(1, n):
        cand = score[:, None] + log_t
        back[t] = cand.argmax(0)
        score = cand.max(0) + log_e[t]
    path = np.empty(n, dtype=np.int64)
    path[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def decode_frame(meta: pd.DataFrame, proba: np.ndarray, prior: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Viterbi per recording; meta rows aligned with proba."""
    out = np.empty(len(meta), dtype=np.int64)
    keys = meta[["Subject", "Recording", "Epoch"]].reset_index(drop=True)
    for _, g in keys.groupby(["Subject", "Recording"], sort=False):
        order = g.sort_values("Epoch").index.to_numpy()
        out[order] = viterbi_decode(proba[order], prior, trans)
    return out


def ece(proba: np.ndarray, y_idx: np.ndarray, bins: int = 15) -> float:
    conf, pred = proba.max(1), proba.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y_idx[m]).mean() - conf[m].mean())
    return float(total)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, subjects: np.ndarray, proba: np.ndarray | None = None,
            n_boot: int = 2000, seed: int = 20261216) -> dict:
    labels = list(range(5))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "epochs": int(len(y_true)), "participants": int(len(np.unique(subjects))),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "per_stage": {STAGES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i in labels},
        "confusion_matrix_rows_true": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    per_subj = pd.DataFrame({"s": subjects, "ok": y_true == y_pred}).groupby("s")["ok"].mean()
    out["per_participant_accuracy"] = {str(k): float(v) for k, v in per_subj.items()}
    rng = np.random.default_rng(seed)
    uniq = np.unique(subjects)
    pos = {u: np.flatnonzero(subjects == u) for u in uniq}
    accs, kaps = [], []
    for _ in range(n_boot):
        idx = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        kaps.append(cohen_kappa_score(y_true[idx], y_pred[idx]))
    out["accuracy_ci95_participant_bootstrap"] = [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]
    out["kappa_ci95_participant_bootstrap"] = [float(np.percentile(kaps, 2.5)), float(np.percentile(kaps, 97.5))]
    if proba is not None:
        out["ece"] = ece(proba, y_true)
        conf = proba.max(1)
        keep = conf >= np.quantile(conf, 0.2)
        out["selective_accuracy_80pct_coverage"] = float((y_true[keep] == y_pred[keep]).mean())
    return out


def fit_temperature(proba: np.ndarray, y_idx: np.ndarray) -> float:
    logp = np.log(np.clip(proba, 1e-9, None))
    best_t, best_nll = 1.0, np.inf
    for t in np.linspace(0.3, 3.0, 271):
        z = logp / t
        z -= z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        nll = -lp[np.arange(len(y_idx)), y_idx].mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(proba, 1e-9, None)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
