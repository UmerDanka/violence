"""Evaluation metrics, group-cluster bootstrap 95% CIs, exact McNemar test, and thresholds."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


def fpr_at_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = 0.95) -> float:
    """False positive rate at the lowest threshold achieving >= target_recall."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.min() == y_true.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.flatnonzero(tpr >= target_recall)
    return float(fpr[idx[0]]) if len(idx) > 0 else 1.0


def compute_binary_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    pred = (p >= threshold).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    both = len(np.unique(y)) == 2
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if both else 0.0,
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "fpr_at_95_recall": fpr_at_recall(y, p, 0.95) if both else float("nan"),
    }


def find_validation_thresholds(
    y_val: np.ndarray | list[int],
    p_val: np.ndarray | list[float],
) -> dict[str, float]:
    """Derive operating thresholds strictly from validation fold predictions."""
    y = np.asarray(y_val, dtype=int)
    p = np.asarray(p_val, dtype=np.float64)
    thresholds: dict[str, float] = {"default_0.5": 0.5}
    if len(np.unique(y)) < 2:
        return thresholds
    fpr, tpr, thr = roc_curve(y, p)
    # Youden's J statistic
    j = tpr - fpr
    j_idx = int(np.argmax(j))
    thresholds["youden_j"] = float(np.clip(thr[j_idx], 0.0, 1.0))
    for spec_target in (0.90, 0.95, 0.99):
        fpr_limit = 1.0 - spec_target
        ok = np.flatnonzero(fpr <= fpr_limit + 1e-12)
        key = f"fixed_spec_{int(spec_target * 100)}"
        thresholds[key] = float(np.clip(thr[ok[-1]], 0.0, 1.0)) if len(ok) > 0 else 1.0
    return thresholds


def exact_mcnemar_test(
    y_true: np.ndarray | list[int],
    pred_a: np.ndarray | list[int],
    pred_b: np.ndarray | list[int],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on discordant predictions."""
    y = np.asarray(y_true, dtype=int)
    ca = np.asarray(pred_a, dtype=int) == y
    cb = np.asarray(pred_b, dtype=int) == y
    b = int((ca & ~cb).sum())  # A right, B wrong
    c = int((~ca & cb).sum())  # A wrong, B right
    n = b + c
    p_val = 1.0 if n == 0 else float(binomtest(b, n, 0.5, alternative="two-sided").pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "discordant": n, "p_value": p_val}


def cluster_bootstrap_ci(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    cluster_ids: np.ndarray | list[str],
    threshold: float = 0.5,
    n_resamples: int = 10000,
    n_auc_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Group-cluster bootstrap 95% confidence intervals over independent cluster_ids."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    uniq, inv = np.unique(cids, return_inverse=True)
    n_clusters = len(uniq)
    rng = np.random.default_rng(seed)

    # Pre-aggregate per-cluster confusion counts for fast vectorized 10k bootstrap.
    pred = (p >= threshold).astype(int)
    tp_c = np.bincount(inv, weights=(pred == 1) & (y == 1), minlength=n_clusters)
    tn_c = np.bincount(inv, weights=(pred == 0) & (y == 0), minlength=n_clusters)
    fp_c = np.bincount(inv, weights=(pred == 1) & (y == 0), minlength=n_clusters)
    fn_c = np.bincount(inv, weights=(pred == 0) & (y == 1), minlength=n_clusters)

    accs, f1s, mccs, senss, specs = [], [], [], [], []
    chunk = 1000
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n_clusters, size=(m, n_clusters))
        # Use multinomial weights via bincount equivalent matrix product? Faster: sum indexed!
        tp = tp_c[idx].sum(axis=1)
        tn = tn_c[idx].sum(axis=1)
        fp = fp_c[idx].sum(axis=1)
        fn = fn_c[idx].sum(axis=1)
        tot = np.maximum(1.0, tp + tn + fp + fn)
        accs.append((tp + tn) / tot)
        f1_pos = 2 * tp / np.maximum(1.0, 2 * tp + fp + fn)
        f1_neg = 2 * tn / np.maximum(1.0, 2 * tn + fp + fn)
        f1s.append(0.5 * (f1_pos + f1_neg))
        senss.append(tp / np.maximum(1.0, tp + fn))
        specs.append(tn / np.maximum(1.0, tn + fp))
        denom = np.sqrt(np.maximum(1.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mccs.append((tp * tn - fp * fn) / denom)

    def _ci(arr: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"mean": float(arr.mean()), "ci95_low": float(lo), "ci95_high": float(hi)}

    result = {
        "accuracy": _ci(np.concatenate(accs)),
        "macro_f1": _ci(np.concatenate(f1s)),
        "mcc": _ci(np.concatenate(mccs)),
        "sensitivity": _ci(np.concatenate(senss)),
        "specificity": _ci(np.concatenate(specs)),
    }

    # ROC-AUC and PR-AUC bootstrap (2,000 resamples by default).
    cluster_indices = [np.flatnonzero(inv == k) for k in range(n_clusters)]
    aucs, pr_aucs = [], []
    for _ in range(n_auc_resamples):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        sel = np.concatenate([cluster_indices[k] for k in picked])
        ys = y[sel]
        if ys.min() == ys.max():
            continue
        ps = p[sel]
        aucs.append(roc_auc_score(ys, ps))
        pr_aucs.append(average_precision_score(ys, ps))
    if aucs:
        result["roc_auc"] = _ci(np.array(aucs))
        result["pr_auc"] = _ci(np.array(pr_aucs))
    return result
