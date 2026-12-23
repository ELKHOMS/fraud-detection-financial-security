"""Turn model output into risk scores, bands, alert flags and reasons."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RAW_FEATURES
from .data import validate
from .features import hour_of_cycle

BANDS = ["low", "medium", "high", "critical"]
EXTREME_ANOMALY = 0.9995  # more unusual than 99.95% of training transactions


def risk_band(score: float, anomaly_pct: float, threshold: float) -> str:
    if score >= threshold and (score >= 0.9 or anomaly_pct >= EXTREME_ANOMALY):
        return "critical"
    if score >= threshold:
        return "high"
    if score >= threshold / 3 or anomaly_pct >= 0.99:
        return "medium"
    return "low"


def alert_reasons(score: float, anomaly_pct: float, amount: float, threshold: float, amount_p99: float) -> list[str]:
    reasons = []
    if score >= threshold:
        reasons.append(f"Model score {score:.2f} is above the alert threshold {threshold:.2f}")
    if anomaly_pct >= EXTREME_ANOMALY:
        reasons.append("Extreme outlier: more unusual than 99.95% of past transactions")
    if amount > amount_p99 and (score >= threshold / 3 or anomaly_pct >= 0.99):
        reasons.append(f"Amount {amount:,.2f} is above the 99th percentile of past amounts ({amount_p99:,.2f})")
    return reasons


def score_transactions(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Score a DataFrame of transactions. Input is validated first."""
    clean = validate(df)
    X = clean[RAW_FEATURES]
    score = bundle["model"].predict_proba(X)[:, 1]
    anomaly = bundle["anomaly"].percentile(X)
    t = float(bundle["threshold"])
    p99 = float(bundle["amount_p99"])
    out = clean[["tx_id", "Time", "Amount"] + (["Class"] if "Class" in clean.columns else [])].copy()
    out["hour"] = hour_of_cycle(clean["Time"])
    out["model_score"] = np.round(score, 5)
    out["anomaly_pct"] = np.round(anomaly, 5)
    out["risk_score"] = np.round(100 * (0.9 * score + 0.1 * anomaly), 1)
    out["risk_band"] = [risk_band(s, a, t) for s, a in zip(score, anomaly, strict=True)]
    reasons = [alert_reasons(s, a, m, t, p99) for s, a, m in zip(score, anomaly, clean["Amount"], strict=True)]
    out["is_alert"] = [(s >= t) or (a >= EXTREME_ANOMALY) for s, a in zip(score, anomaly, strict=True)]
    out["reasons"] = ["; ".join(r) for r in reasons]
    return out
