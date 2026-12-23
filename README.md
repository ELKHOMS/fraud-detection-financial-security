# FraudGuard: Fraud Detection & Financial Security

![tests](https://github.com/ELKHOMS/fraud-detection-financial-security/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

A working fraud-detection platform for card transactions: it compares machine-learning models on
**real, heavily imbalanced data**, picks an alert threshold by money saved, scores new transactions
with a 0-100 risk score, explains every score, and gives analysts an alert queue to work through.
It ships as a Python package with a CLI, a REST API (FastAPI) and an interactive dashboard (Streamlit).

**Live demo:** https://elkhoms-fraud-detection.streamlit.app

![Overview](docs/screenshots/01_overview.png)

## Results on held-out data

Trained on the full public dataset (284,807 transactions, 492 fraud = **0.17%**).
The data is split **by time**: the first 60% of the timeline to train, the next 20% to choose the
model and the threshold, the last 20% (hours 40-48) to test, looked at once.

| Model (test period, 56,962 transactions, 75 fraud) | PR-AUC | ROC-AUC |
|---|---|---|
| **XGBoost, class-weighted (chosen on validation)** | **0.791** | 0.974 |
| Random forest, class-weighted | 0.818 | 0.960 |
| Logistic regression, class-weighted | 0.747 | 0.982 |
| Logistic regression + SMOTE | 0.740 | 0.978 |
| Isolation Forest (no labels, anomaly baseline) | 0.043 | 0.954 |
| Random guessing | 0.001 | 0.500 |

At the chosen threshold (0.95) the XGBoost model on the test period:

- raised **65 alerts**: **57 real fraud**, 8 false alarms (**precision 88%**)
- caught **57 of 75 frauds (recall 76%)** and missed 18
- caught **€5,091** of fraud for **€325** of review cost (€5 per alert, an assumption), net **€4,766**

Honest notes:
- XGBoost was chosen because it had the best PR-AUC **on validation**. On test the random forest
  scored a little higher. Switching after seeing the test would be test-set leakage, so the choice stands.
- With only 75 test frauds, these numbers move by several points with a different split. Treat them as
  "good, with wide error bars", not as exact figures.
- ROC-AUC looks great for every model, even the unsupervised one, because 99.8% of rows are genuine.
  PR-AUC is the metric that tells the models apart, which is why selection uses it.

Reproduce: `python -m fraudguard download && python -m fraudguard train` (about 1 minute on 4 CPUs).
Output: `reports/metrics.json`, `reports/model_comparison.csv`.

## Features

| Area | What it does |
|---|---|
| Ingestion | CSV or Excel upload, schema and value validation with clear messages (which column, which rows) |
| Preprocessing | Stateless features (log amount, cyclic hour), scaling inside the model pipeline |
| Class imbalance | Class weights (LR, RF, XGBoost `scale_pos_weight`) and SMOTE, compared side by side. SMOTE runs only inside training folds |
| Leakage control | Time-ordered split, threshold tuned on validation, absolute `Time` not used as a feature, test looked at once |
| Fraud models | Logistic regression, random forest, XGBoost |
| Anomaly detection | Isolation Forest trained without labels; its score becomes a percentile vs. past transactions |
| Risk scoring | 0-100 score (90% model, 10% anomaly), bands low / medium / high / critical, alert reasons in words |
| Alerts | Alerts saved to a database with a review workflow: open, escalated, confirmed fraud, false positive |
| Explainability | SHAP values per transaction (tree models) or linear contributions (logistic regression) |
| Evaluation | PR curve, confusion matrix, threshold explorer with cost in euros |
| Reports | Fraud and alert trends by hour and by amount band; CSV and multi-sheet Excel export |
| API | `/score`, `/score/batch`, `/alerts`, `/alerts/{id}`, `/model`, `/health` |

## Screenshots

| Model evaluation | Score transactions |
|---|---|
| ![](docs/screenshots/02_model_evaluation.png) | ![](docs/screenshots/03_score_transactions.png) |
| **Alert queue** | **Explain a transaction** |
| ![](docs/screenshots/04_alert_queue.png) | ![](docs/screenshots/05_explain_a_transaction.png) |

![Trends](docs/screenshots/06_trends.png)

Screenshots are of the real app, taken with headless Chrome.

## Installation

```bash
git clone https://github.com/ELKHOMS/fraud-detection-financial-security.git
cd fraud-detection-financial-security
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Python 3.11 or newer. No API keys or secrets are needed. Settings are optional, see `.env.example`.

## Usage

```bash
# 1. Full dataset (150 MB, checksum verified) and full model
python -m fraudguard download
python -m fraudguard train                 # compares 4 models + isolation forest, saves models/fraudguard.joblib

#    or, offline, the 10k-row demo sample that ships with the repo:
python -m fraudguard train --data data/sample/creditcard_sample.csv --fast

# 2. Score a file, export, and push alerts to the review queue
python -m fraudguard score data/sample/creditcard_sample.csv --output scored.xlsx --store

# 3. Dashboard
streamlit run app.py

# 4. API
uvicorn fraudguard.api:app --reload
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d @examples/transaction.json
```

The dashboard uses, in order: your own trained model (`models/fraudguard.joblib`), the full-data model shipped in
`models/pretrained/` (5.7 MB, trained on all 284,807 transactions; scikit-learn and XGBoost are pinned so it loads),
or a quick model it trains on the sample.

Example API response for `examples/transaction.json` (a real fraud row from the sample):

```json
{"tx_id": "example-1", "risk_score": 99.8, "risk_band": "critical", "is_alert": true,
 "model_score": 0.99944, "anomaly_percentile": 0.98934,
 "reasons": ["Model score 1.00 is above the alert threshold 0.95"]}
```

## Testing

```bash
pytest -q        # 30 tests, about 5 seconds
ruff check .
```

Tests use a small **synthetic** dataset (generated in code, clearly separate from the real data) so they
run fast and offline. They cover validation errors, the time split (no look-ahead, no overlap), SMOTE staying
inside fit, every model learning the planted signal, threshold selection, risk bands, explanations,
reports and Excel export, the alert workflow and its allowed status changes, the API (scoring, validation
errors, 404/422) and the CLI. CI runs them on every push and also trains on the real demo sample.

## Dataset

**Credit Card Fraud Detection**, Machine Learning Group, Université Libre de Bruxelles (ULB), with Worldline.
Transactions made by European cardholders over two days in September 2013. `V1`-`V28` are PCA components
(the original features are confidential), `Time` is seconds since the first transaction, `Amount` is in euros,
`Class` is 1 for fraud.

- Downloaded from the public copy used by TensorFlow's "Classification on imbalanced data" tutorial:
  `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
  (SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`, checked on download).
- Licence: Database Contents License (DbCL) v1.0, as published on Kaggle (`mlg-ulb/creditcardfraud`).
- Cite: Dal Pozzolo, Caelen, Johnson, Bontempi. *Calibrating Probability with Undersampling for Unbalanced
  Classification.* IEEE SSCI, 2015.

The repo ships `data/sample/creditcard_sample.csv`: real rows (all 492 frauds + 10,000 random genuine rows),
see `data/sample/README.md`. Unit tests use synthetic data generated by `fraudguard.data.synthetic_transactions`.
No synthetic row is ever presented as real.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
fraudguard/
  data.py        load, validate, download (checksum), demo sample, synthetic test data
  features.py    stateless feature builder (log amount, cyclic hour)
  split.py       time-ordered train/valid/test split
  models.py      candidate pipelines + Isolation Forest wrapper
  threshold.py   cost-based threshold search (validation only)
  evaluate.py    PR-AUC, ROC-AUC, confusion, savings
  training.py    end-to-end training, model selection, saved bundle and reports
  scoring.py     risk score, bands, alert flag and reasons
  explain.py     SHAP / linear contributions
  db.py          SQLAlchemy models: batches, scored transactions, alerts
  reports.py     trends, summary, Excel export
  api.py         FastAPI app
  cli.py         command line
app.py           Streamlit dashboard
```

## Technology stack

Python · pandas · scikit-learn · imbalanced-learn · XGBoost · SHAP · SQLAlchemy 2 (SQLite by default,
PostgreSQL by URL) · FastAPI · Streamlit · Plotly · openpyxl · pytest · ruff · GitHub Actions

## Limitations

- The features are anonymised PCA components, so explanations say "V14 unusually low", not "new device".
  On a real bank's data the same code would explain with business features.
- "Hour" is hours since the recording started, modulo 24. The dataset does not give the clock time.
- Two days of data from 2013: fraud patterns drift, so a real system would retrain and re-tune often.
- The model score is a ranking score, not a calibrated probability (class weighting shifts it).
- Savings use a simple cost model (full amount saved per caught fraud, €5 per review).

## Roadmap

- Probability calibration (isotonic) on the validation period
- Drift monitoring (population stability index) and scheduled retraining
- Rules engine next to the model (velocity, country mismatch) for datasets that have those fields
- Analyst feedback from the alert queue fed back into training
- Docker image and a hosted demo

## Author

Anas Elkhamisy · [GitHub @ELKHOMS](https://github.com/ELKHOMS)
