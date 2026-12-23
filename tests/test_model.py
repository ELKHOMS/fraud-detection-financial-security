import numpy as np
import pytest

from fraudguard.config import RAW_FEATURES
from fraudguard.features import FEATURE_NAMES, FeatureBuilder
from fraudguard.models import AnomalyDetector, build_model
from fraudguard.split import time_split
from fraudguard.threshold import choose_threshold


def test_time_split_has_no_lookahead(synth):
    tr, va, te = time_split(synth)
    assert tr["Time"].max() <= va["Time"].min()
    assert va["Time"].max() <= te["Time"].min()
    assert len(tr) + len(va) + len(te) == len(synth)
    assert not set(tr["tx_id"]) & set(te["tx_id"])


def test_time_split_rejects_bad_fractions(synth):
    with pytest.raises(ValueError):
        time_split(synth, 0.8, 0.3)


def test_feature_builder_is_stateless_and_drops_absolute_time(synth):
    fb = FeatureBuilder()
    a = fb.fit(synth.head(100)).transform(synth[RAW_FEATURES].tail(5))
    b = FeatureBuilder().transform(synth[RAW_FEATURES].tail(5))
    assert (a.values == b.values).all()
    assert "Time" not in a.columns and list(a.columns) == FEATURE_NAMES


def test_smote_runs_only_inside_fit(synth):
    """SMOTE adds rows while fitting but scoring returns one row per input."""
    X, y = synth[RAW_FEATURES], synth["Class"].to_numpy()
    pipe = build_model("logreg_smote", y).fit(X, y)
    assert pipe.predict_proba(X.head(37)).shape == (37, 2)


@pytest.mark.parametrize("name", ["logreg_balanced", "random_forest", "xgboost"])
def test_models_learn_the_signal(synth, name):
    tr, _, te = time_split(synth)
    model = build_model(name, tr["Class"].to_numpy(), fast=True).fit(tr[RAW_FEATURES], tr["Class"])
    p = model.predict_proba(te[RAW_FEATURES])[:, 1]
    assert p[te["Class"] == 1].mean() > p[te["Class"] == 0].mean() + 0.3


def test_unknown_model_name():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("magic", np.array([0, 1]))


def test_anomaly_percentile_range(synth):
    det = AnomalyDetector(n_estimators=50).fit(synth[RAW_FEATURES])
    pct = det.percentile(synth[RAW_FEATURES].head(200))
    assert pct.min() >= 0 and pct.max() <= 1
    frauds = synth[synth["Class"] == 1][RAW_FEATURES]
    assert det.percentile(frauds).mean() > 0.6  # frauds look unusual


def test_threshold_maximises_savings():
    y = np.array([0, 0, 0, 1, 1, 0])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.85])
    amounts = np.array([10, 10, 10, 100, 100, 10])
    t = choose_threshold(y, p, amounts, review_cost=5)
    pred = p >= t
    assert pred[3] and pred[4] and not pred[0]


def test_threshold_f1_and_errors():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.7, 0.6])
    assert 0.6 < choose_threshold(y, p, method="f1") <= 0.7
    with pytest.raises(ValueError):
        choose_threshold(np.zeros(4), p, method="f1")


def test_training_bundle_and_reports(bundle, tmp_path_factory):
    m = bundle["metrics"]
    assert m["model_name"] in {"logreg_balanced", "logreg_smote", "random_forest", "xgboost"}
    assert 0 < m["threshold"] < 1
    assert m["test"]["pr_auc"] > 0.8  # synthetic data has a strong signal
    assert m["data"]["split"].startswith("time-ordered")
    assert len(bundle["comparison"]) == 5  # 4 supervised + isolation forest
    assert len(bundle["test_predictions"]) == m["test"]["tp"] + m["test"]["fp"] + m["test"]["tn"] + m["test"]["fn"]
