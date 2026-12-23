"""REST API: score transactions and work the alert queue.

Run: uvicorn fraudguard.api:app --reload
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, create_model

from . import __version__
from .config import DB_URL, MODEL_PATH, PCA_FEATURES
from .data import DataValidationError
from .db import ALERT_STATUSES, alert_summary, list_alerts, make_session_factory, save_scored, update_alert
from .scoring import score_transactions
from .training import load_bundle

_pca_fields = {name: (float, Field(..., ge=-100, le=100)) for name in PCA_FEATURES}
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
    tx_id=(str | None, Field(None, max_length=64)),
    Time=(float, Field(..., ge=0, description="Seconds since the start of the recording")),
    Amount=(float, Field(..., ge=0, le=1_000_000)),
    **_pca_fields,
)


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=10_000)  # type: ignore[valid-type]
    store: bool = False
    source: str = "api"


class AlertUpdate(BaseModel):
    status: str
    note: str = Field("", max_length=2000)


app = FastAPI(title="FraudGuard API", version=__version__)


@lru_cache(maxsize=1)
def get_bundle():
    try:
        return load_bundle(MODEL_PATH)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@lru_cache(maxsize=1)
def get_sessions():
    return make_session_factory(DB_URL)


def _frame(items) -> pd.DataFrame:
    df = pd.DataFrame([t.model_dump() for t in items])
    if df["tx_id"].isna().any():
        df["tx_id"] = [t or f"API{i:06d}" for i, t in enumerate(df["tx_id"])]
    return df


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/model")
def model_info(bundle=Depends(get_bundle)):
    m = bundle["metrics"]
    return {"model": m["model_name"], "threshold": m["threshold"], "test": m["test"], "data": m["data"], "trained_at": m["trained_at"]}


@app.post("/score")
def score_one(tx: Transaction, bundle=Depends(get_bundle)):  # type: ignore[valid-type]
    row = score_transactions(bundle, _frame([tx])).iloc[0]
    return {
        "tx_id": row["tx_id"], "risk_score": float(row["risk_score"]), "risk_band": row["risk_band"],
        "is_alert": bool(row["is_alert"]), "model_score": float(row["model_score"]),
        "anomaly_percentile": float(row["anomaly_pct"]), "reasons": [r for r in row["reasons"].split("; ") if r],
    }


@app.post("/score/batch")
def score_batch(req: BatchRequest, bundle=Depends(get_bundle)):
    try:
        scored = score_transactions(bundle, _frame(req.transactions))
    except DataValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    batch_id = None
    if req.store:
        with get_sessions()() as s:
            batch_id = save_scored(s, scored, req.source, bundle["model_name"], bundle["threshold"]).id
    return {
        "batch_id": batch_id,
        "n": len(scored),
        "alerts": int(scored["is_alert"].sum()),
        "results": scored[["tx_id", "risk_score", "risk_band", "is_alert"]].to_dict(orient="records"),
    }


@app.get("/alerts")
def get_alerts(status: str | None = Query(None), limit: int = Query(100, ge=1, le=1000)):
    if status and status not in ALERT_STATUSES:
        raise HTTPException(422, f"status must be one of {ALERT_STATUSES}")
    with get_sessions()() as s:
        df = list_alerts(s, status, limit)
        return {"summary": alert_summary(s), "alerts": df.astype({"updated_at": str}).to_dict(orient="records")}


@app.patch("/alerts/{alert_id}")
def patch_alert(alert_id: int, body: AlertUpdate):
    with get_sessions()() as s:
        try:
            a = update_alert(s, alert_id, body.status, body.note)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"alert_id": a.id, "status": a.status, "note": a.analyst_note}
