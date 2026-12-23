"""Metrics suited to rare-event detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def threshold_metrics(y_true, prob, threshold: float, amounts=None, review_cost: float = 5.0) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "alert_rate": float(pred.mean()),
    }
    if amounts is not None:
        amounts = np.asarray(amounts, dtype=float)
        fraud = y_true == 1
        caught = float(amounts[fraud & (pred == 1)].sum())
        missed = float(amounts[fraud & (pred == 0)].sum())
        out.update(
            fraud_amount_caught=caught,
            fraud_amount_missed=missed,
            review_cost=float(review_cost * pred.sum()),
            net_savings=float(caught - review_cost * pred.sum()),
        )
    return out


def ranking_metrics(y_true, prob) -> dict:
    y_true = np.asarray(y_true).astype(int)
    if y_true.min() == y_true.max():
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "base_rate": float(y_true.mean())}
    return {
        "pr_auc": float(average_precision_score(y_true, prob)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "base_rate": float(y_true.mean()),
    }


def recall_at_precision(y_true, prob, min_precision: float = 0.9) -> float:
    precision, recall, _ = precision_recall_curve(y_true, prob)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def pr_curve_points(y_true, prob):
    """Corner points of the precision-recall step curve (one per change in recall)."""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    keep = np.r_[True, np.diff(recall[:-1]) != 0][: len(thresholds)]
    keep[-1] = True
    return {"precision": precision[:-1][keep].tolist(), "recall": recall[:-1][keep].tolist(), "threshold": thresholds[keep].tolist()}
