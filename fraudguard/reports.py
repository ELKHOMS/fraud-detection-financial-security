"""Fraud trends and exports (CSV and Excel)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

AMOUNT_BINS = [0, 10, 50, 100, 250, 500, 1000, np.inf]
AMOUNT_LABELS = ["0-10", "10-50", "50-100", "100-250", "250-500", "500-1000", "1000+"]


def summary(scored: pd.DataFrame) -> dict:
    out = {
        "transactions": int(len(scored)),
        "alerts": int(scored["is_alert"].sum()),
        "alert_rate": float(scored["is_alert"].mean()) if len(scored) else 0.0,
        "amount_total": float(scored["Amount"].sum()),
        "amount_flagged": float(scored.loc[scored["is_alert"], "Amount"].sum()),
        "by_band": scored["risk_band"].value_counts().reindex(["low", "medium", "high", "critical"], fill_value=0).to_dict(),
    }
    if "Class" in scored.columns:
        fraud = scored["Class"] == 1
        caught = fraud & scored["is_alert"]
        out.update(
            known_frauds=int(fraud.sum()),
            frauds_caught=int(caught.sum()),
            precision=float(caught.sum() / scored["is_alert"].sum()) if scored["is_alert"].sum() else None,
            recall=float(caught.sum() / fraud.sum()) if fraud.sum() else None,
        )
    return out


def trend_by_hour(scored: pd.DataFrame) -> pd.DataFrame:
    g = scored.groupby("hour")
    out = pd.DataFrame({"transactions": g.size(), "alerts": g["is_alert"].sum(), "avg_risk": g["risk_score"].mean()})
    if "Class" in scored.columns:
        out["frauds"] = g["Class"].sum()
        out["fraud_rate_pct"] = 100 * out["frauds"] / out["transactions"]
    out["alert_rate_pct"] = 100 * out["alerts"] / out["transactions"]
    return out.reindex(range(24), fill_value=0).reset_index()


def trend_by_amount(scored: pd.DataFrame) -> pd.DataFrame:
    band = pd.cut(scored["Amount"], AMOUNT_BINS, labels=AMOUNT_LABELS, right=False, include_lowest=True)
    g = scored.groupby(band, observed=False)
    out = pd.DataFrame({"transactions": g.size(), "alerts": g["is_alert"].sum(), "amount": g["Amount"].sum()})
    if "Class" in scored.columns:
        out["frauds"] = g["Class"].sum()
        out["fraud_rate_pct"] = (100 * out["frauds"] / out["transactions"].replace(0, np.nan)).fillna(0)
    return out.rename_axis("amount_band").reset_index()


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
    return buf.getvalue()


def report_sheets(scored: pd.DataFrame, metrics: dict | None = None) -> dict[str, pd.DataFrame]:
    s = summary(scored)
    flat = {k: v for k, v in s.items() if k != "by_band"}
    flat.update({f"band_{k}": v for k, v in s["by_band"].items()})
    sheets = {
        "Summary": pd.DataFrame({"metric": list(flat), "value": list(flat.values())}),
        "Alerts": scored[scored["is_alert"]].sort_values("risk_score", ascending=False),
        "By hour": trend_by_hour(scored),
        "By amount": trend_by_amount(scored),
        "All scored": scored,
    }
    if metrics:
        t = metrics.get("test", {})
        sheets["Model"] = pd.DataFrame(
            {"metric": ["model", "threshold", *t.keys()], "value": [metrics.get("model_name"), metrics.get("threshold"), *t.values()]}
        )
    return sheets
