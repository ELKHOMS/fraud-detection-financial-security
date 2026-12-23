"""Time-ordered train / validation / test split (no shuffling, no look-ahead)."""

from __future__ import annotations

import pandas as pd


def time_split(df: pd.DataFrame, train: float = 0.6, valid: float = 0.2):
    """Split by `Time`: the model learns on the past and is judged on the future.

    A random split would let the model see transactions from the same minutes
    (often the same fraud burst) on both sides, which inflates the scores.
    """
    if not 0 < train < 1 or not 0 < valid < 1 or train + valid >= 1:
        raise ValueError("train and valid must be fractions that add up to less than 1")
    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    i, j = int(n * train), int(n * (train + valid))
    parts = ordered.iloc[:i], ordered.iloc[i:j], ordered.iloc[j:]
    if min(len(p) for p in parts) == 0:
        raise ValueError("Not enough rows to make three non-empty splits")
    return tuple(p.reset_index(drop=True) for p in parts)
