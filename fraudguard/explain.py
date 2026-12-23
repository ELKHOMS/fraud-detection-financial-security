"""Per-transaction explanations: which features pushed the score up or down."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RAW_FEATURES
from .features import FEATURE_NAMES

READABLE = {
    "log_amount": "Transaction amount (log)",
    "hour_sin": "Time of day (cycle, sine)",
    "hour_cos": "Time of day (cycle, cosine)",
}


def _transform(pipe, X):  # noqa: N803
    """Apply every step except resampling and the final classifier."""
    out = X
    for name, step in pipe.steps[:-1]:
        if name == "smote":
            continue
        out = step.transform(out)
    return np.asarray(out, dtype=float)


def contributions(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """One row per transaction, one column per feature: contribution to the score
    on the model's internal scale (log-odds). Positive = towards fraud."""
    pipe = bundle["model"]
    clf = pipe.steps[-1][1]
    Z = _transform(pipe, X[RAW_FEATURES])
    name = bundle["model_name"]
    if name.startswith("logreg"):
        values = Z * clf.coef_[0]
    else:
        import shap

        explainer = shap.TreeExplainer(clf)
        values = explainer.shap_values(Z)
        if isinstance(values, list):  # older shap for sklearn forests
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
    return pd.DataFrame(values, columns=FEATURE_NAMES, index=X.index)


def top_reasons(bundle: dict, row: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Top k features for one transaction, sorted by absolute effect."""
    if len(row) != 1:
        raise ValueError("Pass exactly one transaction")
    contrib = contributions(bundle, row).iloc[0]
    feats = bundle["model"].steps[0][1].transform(row[RAW_FEATURES]).iloc[0]
    order = contrib.abs().sort_values(ascending=False).index[:k]
    return pd.DataFrame(
        {
            "feature": [READABLE.get(f, f"{f} (anonymised PCA component)") for f in order],
            "value": [round(float(feats[f]), 3) for f in order],
            "effect": [round(float(contrib[f]), 3) for f in order],
            "direction": ["towards fraud" if contrib[f] > 0 else "towards genuine" for f in order],
        }
    )


def global_importance(bundle: dict, X: pd.DataFrame) -> pd.Series:
    contrib = contributions(bundle, X[RAW_FEATURES])
    return contrib.abs().mean().sort_values(ascending=False)
