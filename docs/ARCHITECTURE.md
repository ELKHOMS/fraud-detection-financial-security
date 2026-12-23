# Architecture

## Components

```mermaid
flowchart LR
    A[CSV / Excel upload<br/>or API JSON] --> B[data.validate]
    B --> C[FeatureBuilder<br/>log amount, cyclic hour]
    C --> D[Supervised model<br/>XGBoost / RF / LR]
    C --> E[Isolation Forest<br/>no labels]
    D --> F[scoring<br/>risk 0-100, band, reasons]
    E --> F
    F --> G[(SQL database<br/>batches, transactions, alerts)]
    F --> H[reports<br/>trends, CSV, Excel]
    F --> I[explain<br/>SHAP / linear]
    G --> J[Alert queue<br/>dashboard + API]
```

## Training pipeline

1. **Load and validate** (`data.py`). Every row must have `Time`, `V1`-`V28`, `Amount`, and `Class` for training.
2. **Split by time** (`split.py`): 60% train, 20% validation, 20% test, ordered by `Time`. A random split
   would put transactions from the same minutes, often the same fraud burst, on both sides.
3. **Fit candidates on train only** (`models.py`). Scaling and SMOTE are pipeline steps, so they learn
   from training rows only. Class imbalance is handled by class weights, or by SMOTE for comparison.
4. **Select on validation** by PR-AUC (`training.py`). ROC-AUC is reported but not used to choose,
   because it barely separates models when 99.8% of rows are negative.
5. **Tune the threshold on validation** (`threshold.py`) to maximise net savings:
   fraud amount caught minus a review cost per alert.
6. **Test once**: metrics on the last 20% of the timeline go to `reports/metrics.json`.
7. **Save one bundle** (`joblib`): model pipeline, threshold, anomaly detector, training 99th-percentile
   amount, metrics, comparison table and test predictions (for the threshold explorer).

## Scoring

```
risk_score = 100 × (0.9 × model_score + 0.1 × anomaly_percentile)
is_alert   = model_score ≥ threshold  OR  anomaly_percentile ≥ 99.95%
band       = critical | high | medium | low  (see scoring.risk_band)
```

Each alert carries reasons in words: above the threshold, extreme outlier, unusually large amount.

## Database

SQLAlchemy 2 models (`db.py`). SQLite by default; any SQLAlchemy URL works through `FRAUDGUARD_DB`.

| Table | Purpose |
|---|---|
| `scoring_batches` | one row per scored file or API batch: source, model, threshold, counts |
| `scored_transactions` | every scored row: amount, scores, band, alert flag, true label if known |
| `alerts` | one per flagged transaction: reasons, status, analyst note, timestamps |

Alert status moves are restricted: `open → escalated / confirmed_fraud / false_positive`,
`escalated → confirmed_fraud / false_positive`, `false_positive → open` (reopen). Confirmed fraud is final.

## Interfaces

- **CLI** (`python -m fraudguard`): `download`, `make-sample`, `train`, `score`.
- **API** (FastAPI): request bodies are validated by Pydantic (all 30 fields required, ranges checked,
  extra fields rejected, batches up to 10,000 rows).
- **Dashboard** (Streamlit): overview, model evaluation with threshold explorer, scoring with exports,
  alert queue, per-transaction explanation, trends.
