"""Paths and constants shared by the package."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "creditcard.csv"
SAMPLE_PATH = DATA_DIR / "sample" / "creditcard_sample.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = Path(os.environ.get("FRAUDGUARD_MODEL", MODELS_DIR / "fraudguard.joblib"))
# Model trained on the full 284,807-row dataset, shipped so the hosted demo shows real-data results.
PRETRAINED_PATH = MODELS_DIR / "pretrained" / "fraudguard_full.joblib"
DB_URL = os.environ.get("FRAUDGUARD_DB", f"sqlite:///{(DATA_DIR / 'fraudguard.db').as_posix()}")

# Public copy of the ULB "Credit Card Fraud Detection" dataset that TensorFlow uses
# in its "Classification on imbalanced data" tutorial.
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DATA_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *PCA_FEATURES, "Amount"]
TARGET = "Class"

# Cost assumptions used to pick the alert threshold (documented in the README).
DEFAULT_REVIEW_COST = 5.0  # cost of one analyst review of an alert, in EUR
