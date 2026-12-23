"""Stateless feature engineering, safe to use inside a scikit-learn pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import PCA_FEATURES


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Turn raw columns into model features.

    - `Time` is seconds since the first transaction of a two-day recording, so the
      absolute value is not reused (it would not generalise to new days). It becomes an
      hour-of-cycle value encoded as sine/cosine.
    - `Amount` is log-transformed because it is heavily skewed.
    No statistics are learned from the data, so there is nothing to leak.
    """

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        X = pd.DataFrame(X)
        hour = (X["Time"].to_numpy(dtype=float) / 3600.0) % 24
        out = X[PCA_FEATURES].astype(float).copy()
        out["log_amount"] = np.log1p(X["Amount"].to_numpy(dtype=float))
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array([*PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"])


FEATURE_NAMES = list(FeatureBuilder().get_feature_names_out())


def hour_of_cycle(time_seconds) -> np.ndarray:
    return ((np.asarray(time_seconds, dtype=float) / 3600.0) % 24).astype(int)
