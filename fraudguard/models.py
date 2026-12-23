"""Candidate models. Every resampling or scaling step lives inside a pipeline,
so it is fitted on training rows only."""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import FeatureBuilder

MODEL_NAMES = ["logreg_balanced", "logreg_smote", "random_forest", "xgboost"]


def _logreg(**kw) -> LogisticRegression:
    """L2 logistic regression with strength 10 (C=0.1). scikit-learn 1.10 renamed C to alpha."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=10.0, max_iter=3000, **kw)
    return LogisticRegression(C=0.1, max_iter=3000, **kw)


def build_model(name: str, y_train: np.ndarray, seed: int = 42, fast: bool = False):
    """Return an unfitted pipeline. `y_train` is used only for the class ratio."""
    pos = max(int(np.sum(y_train)), 1)
    neg = max(len(y_train) - pos, 1)
    n_trees = 120 if fast else 300
    if name == "logreg_balanced":
        clf = _logreg(class_weight="balanced")
        return Pipeline([("features", FeatureBuilder()), ("scale", StandardScaler()), ("clf", clf)])
    if name == "logreg_smote":
        k = min(5, pos - 1) if pos > 1 else 1
        return ImbPipeline(
            [
                ("features", FeatureBuilder()),
                ("scale", StandardScaler()),
                ("smote", SMOTE(sampling_strategy=0.1 if neg * 0.1 > pos else "auto", k_neighbors=k, random_state=seed)),
                ("clf", _logreg()),
            ]
        )
    if name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=n_trees, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed,
        )
        return Pipeline([("features", FeatureBuilder()), ("clf", clf)])
    if name == "xgboost":
        clf = XGBClassifier(
            n_estimators=n_trees, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=3, scale_pos_weight=neg / pos,
            eval_metric="aucpr", tree_method="hist", n_jobs=4, random_state=seed,
        )
        return Pipeline([("features", FeatureBuilder()), ("clf", clf)])
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}.")


class AnomalyDetector:
    """Isolation Forest trained without labels. Its score is turned into a
    percentile against the training rows: 0.999 means more unusual than 99.9%
    of the transactions it learned from."""

    def __init__(self, seed: int = 42, n_estimators: int = 200):
        self.pipe = Pipeline(
            [
                ("features", FeatureBuilder()),
                ("iso", IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=seed, n_jobs=-1)),
            ]
        )
        self.reference_: np.ndarray | None = None

    def fit(self, X):  # noqa: N803
        self.pipe.fit(X)
        self.reference_ = np.sort(-self.pipe.score_samples(X))
        return self

    def raw_score(self, X) -> np.ndarray:  # noqa: N803
        return -self.pipe.score_samples(X)  # higher = more unusual

    def percentile(self, X) -> np.ndarray:  # noqa: N803
        if self.reference_ is None:
            raise RuntimeError("AnomalyDetector is not fitted")
        return np.searchsorted(self.reference_, self.raw_score(X), side="right") / len(self.reference_)
