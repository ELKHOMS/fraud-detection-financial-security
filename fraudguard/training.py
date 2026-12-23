"""End-to-end training: split, compare models, tune threshold, test once, save."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_REVIEW_COST, RAW_FEATURES, TARGET
from .data import load_transactions, sha256_of
from .evaluate import pr_curve_points, ranking_metrics, recall_at_precision, threshold_metrics
from .models import MODEL_NAMES, AnomalyDetector, build_model
from .split import time_split
from .threshold import choose_threshold


def _score(model, X):  # noqa: N803
    return model.predict_proba(X)[:, 1]


def train(
    data_path: Path,
    out_path: Path,
    reports_dir: Path | None = None,
    models: list[str] | None = None,
    review_cost: float = DEFAULT_REVIEW_COST,
    fast: bool = False,
    seed: int = 42,
    log=print,
) -> dict:
    df = load_transactions(data_path, require_label=True)
    train_df, valid_df, test_df = time_split(df)
    for name, part in (("train", train_df), ("valid", valid_df), ("test", test_df)):
        if part[TARGET].sum() == 0:
            raise ValueError(f"The {name} split has no fraud cases; use a larger dataset.")
    log(
        f"Rows: train {len(train_df):,} ({int(train_df[TARGET].sum())} fraud) | "
        f"valid {len(valid_df):,} ({int(valid_df[TARGET].sum())}) | test {len(test_df):,} ({int(test_df[TARGET].sum())})"
    )
    X_tr, y_tr = train_df[RAW_FEATURES], train_df[TARGET].to_numpy()
    X_va, y_va = valid_df[RAW_FEATURES], valid_df[TARGET].to_numpy()
    X_te, y_te = test_df[RAW_FEATURES], test_df[TARGET].to_numpy()

    rows, fitted = [], {}
    for name in models or MODEL_NAMES:
        t0 = time.perf_counter()
        model = build_model(name, y_tr, seed=seed, fast=fast).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        p_va, p_te = _score(model, X_va), _score(model, X_te)
        va, te = ranking_metrics(y_va, p_va), ranking_metrics(y_te, p_te)
        rows.append(
            {
                "model": name,
                "valid_pr_auc": va["pr_auc"], "valid_roc_auc": va["roc_auc"],
                "valid_recall_at_90_precision": recall_at_precision(y_va, p_va, 0.9),
                "test_pr_auc": te["pr_auc"], "test_roc_auc": te["roc_auc"],
                "fit_seconds": round(fit_s, 2),
            }
        )
        fitted[name] = model
        log(f"  {name:<16} valid PR-AUC {va['pr_auc']:.3f}  ROC-AUC {va['roc_auc']:.3f}  ({fit_s:.1f}s)")

    anomaly = AnomalyDetector(seed=seed, n_estimators=100 if fast else 200).fit(X_tr)
    an_te = ranking_metrics(y_te, anomaly.raw_score(X_te))
    an_va = ranking_metrics(y_va, anomaly.raw_score(X_va))
    rows.append(
        {
            "model": "isolation_forest (no labels)",
            "valid_pr_auc": an_va["pr_auc"], "valid_roc_auc": an_va["roc_auc"],
            "valid_recall_at_90_precision": recall_at_precision(y_va, anomaly.raw_score(X_va), 0.9),
            "test_pr_auc": an_te["pr_auc"], "test_roc_auc": an_te["roc_auc"], "fit_seconds": None,
        }
    )
    comparison = pd.DataFrame(rows)

    # Model and threshold are chosen on validation only; test is looked at once.
    supervised = comparison[comparison["model"].isin(fitted)]
    best_name = supervised.sort_values("valid_pr_auc", ascending=False).iloc[0]["model"]
    best = fitted[best_name]
    p_va = _score(best, X_va)
    threshold = choose_threshold(y_va, p_va, valid_df["Amount"], review_cost=review_cost)
    p_te = _score(best, X_te)
    test_at_t = threshold_metrics(y_te, p_te, threshold, test_df["Amount"], review_cost)
    valid_at_t = threshold_metrics(y_va, p_va, threshold, valid_df["Amount"], review_cost)
    log(
        f"Chosen: {best_name}, threshold {threshold:.3f} -> test precision {test_at_t['precision']:.2f}, "
        f"recall {test_at_t['recall']:.2f}"
    )

    metrics = {
        "model_name": best_name,
        "threshold": threshold,
        "review_cost_eur": review_cost,
        "test": {**ranking_metrics(y_te, p_te), **test_at_t, "recall_at_90_precision": recall_at_precision(y_te, p_te, 0.9)},
        "valid": {**ranking_metrics(y_va, p_va), **valid_at_t},
        "pr_curve_test": pr_curve_points(y_te, p_te),
        "data": {
            "file": Path(data_path).name,
            "sha256": sha256_of(Path(data_path)),
            "rows": int(len(df)),
            "frauds": int(df[TARGET].sum()),
            "split": "time-ordered 60/20/20",
            "test_time_range_hours": [float(test_df["Time"].min() / 3600), float(test_df["Time"].max() / 3600)],
        },
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "fast_mode": fast,
    }
    bundle = {
        "model": best,
        "model_name": best_name,
        "threshold": threshold,
        "anomaly": anomaly,
        "amount_p99": float(np.quantile(train_df["Amount"], 0.99)),
        "metrics": metrics,
        "comparison": comparison,
        "background": train_df[RAW_FEATURES].sample(min(300, len(train_df)), random_state=seed),
        # Kept so the dashboard can show how precision/recall move with the threshold.
        "test_predictions": pd.DataFrame({"y": y_te, "score": p_te, "amount": test_df["Amount"].to_numpy()}),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    if reports_dir is not None:
        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        comparison.round(4).to_csv(reports_dir / "model_comparison.csv", index=False)
        slim = {k: v for k, v in metrics.items() if k != "pr_curve_test"}
        (reports_dir / "metrics.json").write_text(json.dumps(slim, indent=2))
    return bundle


def load_bundle(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run: python -m fraudguard train")
    return joblib.load(path)
