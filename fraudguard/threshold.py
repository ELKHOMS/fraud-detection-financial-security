"""Pick the alert threshold on the validation split, never on the test split."""

from __future__ import annotations

import numpy as np


def candidate_thresholds(prob) -> np.ndarray:
    prob = np.asarray(prob, dtype=float)
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(prob, np.linspace(0.9, 0.99999, 200))]))
    return grid[(grid > 0) & (grid < 1)]


def choose_threshold(y_true, prob, amounts=None, review_cost: float = 5.0, method: str = "savings") -> float:
    """Return the threshold that maximises net savings (fraud amount caught minus
    review cost of every alert) or F1.

    Net savings assumes a caught fraud saves its full amount and every alert
    costs one analyst review. Both are simplifications, stated in the README.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    if y.sum() == 0:
        raise ValueError("Validation data has no fraud cases; cannot tune a threshold.")
    best_t, best_v = 0.5, -np.inf
    for t in candidate_thresholds(p):
        pred = p >= t
        if method == "savings":
            if amounts is None:
                raise ValueError("method='savings' needs transaction amounts")
            a = np.asarray(amounts, dtype=float)
            value = a[(y == 1) & pred].sum() - review_cost * pred.sum()
        elif method == "f1":
            tp = np.sum(pred & (y == 1))
            fp = np.sum(pred & (y == 0))
            fn = np.sum(~pred & (y == 1))
            value = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        else:
            raise ValueError("method must be 'savings' or 'f1'")
        if value > best_v:
            best_t, best_v = float(t), float(value)
    return best_t
