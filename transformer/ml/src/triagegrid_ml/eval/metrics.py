"""ML evaluation metrics: PR-AUC, precision/recall/lift at top-k, Brier score (Sec 9.8)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def precision_recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k_frac: float) -> dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {"precision": 0.0, "recall": 0.0, "lift": 0.0, "capture": 0.0}
    k = max(1, int(np.ceil(k_frac * n)))
    order = np.argsort(-y_score, kind="mergesort")
    top_idx = order[:k]
    hits = float(np.sum(y_true[top_idx]))
    total_pos = float(np.sum(y_true))
    base_rate = total_pos / n
    precision = hits / k
    recall = (hits / total_pos) if total_pos > 0 else 0.0
    lift = (precision / base_rate) if base_rate > 0 else 0.0
    return {"precision": precision, "recall": recall, "lift": lift, "capture": recall}


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos = int(np.sum(y_true))
    pr_auc = float(average_precision_score(y_true, y_prob)) if pos > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true, y_prob))
        if 0 < pos < len(y_true)
        else 0.5
    )
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    return {
        "n_samples": len(y_true),
        "n_positives": pos,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "top_5_pct": precision_recall_at_k(y_true, y_prob, 0.05),
        "top_10_pct": precision_recall_at_k(y_true, y_prob, 0.10),
        "top_20_pct": precision_recall_at_k(y_true, y_prob, 0.20),
    }
