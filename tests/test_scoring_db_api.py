import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudguard.config import PCA_FEATURES
from fraudguard.db import alert_summary, list_alerts, save_scored, update_alert
from fraudguard.explain import global_importance, top_reasons
from fraudguard.reports import report_sheets, summary, to_excel_bytes, trend_by_amount, trend_by_hour
from fraudguard.scoring import risk_band, score_transactions


def test_risk_band_rules():
    assert risk_band(0.95, 0.5, 0.6) == "critical"
    assert risk_band(0.7, 0.9999, 0.6) == "critical"
    assert risk_band(0.7, 0.5, 0.6) == "high"
    assert risk_band(0.25, 0.5, 0.6) == "medium"
    assert risk_band(0.01, 0.995, 0.6) == "medium"
    assert risk_band(0.01, 0.5, 0.6) == "low"


def test_scoring_output(bundle, synth):
    scored = score_transactions(bundle, synth.tail(800))
    assert len(scored) == 800
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_band"]) <= {"low", "medium", "high", "critical"}
    alerts = scored[scored["is_alert"]]
    assert (alerts["reasons"] != "").all()
    # alerts concentrate on real fraud in the synthetic data
    assert alerts["Class"].mean() > 0.5


def test_scoring_without_label(bundle, synth):
    scored = score_transactions(bundle, synth.drop(columns=["Class"]).head(50))
    assert "Class" not in scored.columns


def test_explanations(bundle, synth):
    fraud_row = synth[synth["Class"] == 1].head(1)
    reasons = top_reasons(bundle, fraud_row, k=5)
    assert len(reasons) == 5
    assert reasons["effect"].abs().is_monotonic_decreasing
    imp = global_importance(bundle, synth.head(300))
    assert imp.index[0] in {"V14", "V12", "V4", "log_amount"}  # the planted signal
    with pytest.raises(ValueError):
        top_reasons(bundle, synth.head(2))


def test_reports_and_excel(bundle, synth):
    scored = score_transactions(bundle, synth)
    s = summary(scored)
    assert s["transactions"] == len(synth) and s["known_frauds"] == int(synth["Class"].sum())
    hour = trend_by_hour(scored)
    assert len(hour) == 24 and hour["transactions"].sum() == len(synth)
    amt = trend_by_amount(scored)
    assert amt["transactions"].sum() == len(synth)
    data = to_excel_bytes(report_sheets(scored, bundle["metrics"]))
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert {"Summary", "Alerts", "By hour", "By amount", "All scored", "Model"} <= set(sheets)
    assert len(sheets["Alerts"]) == int(scored["is_alert"].sum())


def test_alert_workflow(bundle, synth, session_factory):
    scored = score_transactions(bundle, synth.tail(600))
    with session_factory() as s:
        batch = save_scored(s, scored, "test.csv", bundle["model_name"], bundle["threshold"])
        assert batch.n_alerts == int(scored["is_alert"].sum()) > 0
        alerts = list_alerts(s, "open")
        assert len(alerts) == batch.n_alerts
        assert alerts["risk_score"].is_monotonic_decreasing
        aid = int(alerts.iloc[0]["alert_id"])
        update_alert(s, aid, "escalated", "call cardholder")
        update_alert(s, aid, "confirmed_fraud")
        with pytest.raises(ValueError, match="Cannot move"):
            update_alert(s, aid, "open")
        with pytest.raises(LookupError):
            update_alert(s, 999_999, "escalated")
        summ = alert_summary(s)
        assert summ["confirmed_fraud"] == 1 and summ["review_precision"] == 1.0


@pytest.fixture()
def client(bundle, tmp_path, monkeypatch):
    from fraudguard import api
    from fraudguard.db import make_session_factory

    factory = make_session_factory(f"sqlite:///{tmp_path / 'api.db'}")
    api.app.dependency_overrides[api.get_bundle] = lambda: bundle
    monkeypatch.setattr(api, "get_sessions", lambda: factory)
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def _tx(row):
    return {"Time": float(row["Time"]), "Amount": float(row["Amount"]), **{f: float(row[f]) for f in PCA_FEATURES}}


def test_api_score_and_alert_queue(client, synth):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/model").json()["model"]
    fraud = synth[synth["Class"] == 1].iloc[0]
    r = client.post("/score", json=_tx(fraud))
    assert r.status_code == 200 and 0 <= r.json()["risk_score"] <= 100

    batch = [_tx(r) for _, r in synth.tail(300).iterrows()]
    r = client.post("/score/batch", json={"transactions": batch, "store": True, "source": "pytest"})
    body = r.json()
    assert r.status_code == 200 and body["n"] == 300 and body["batch_id"] == 1
    alerts = client.get("/alerts", params={"status": "open"}).json()
    assert len(alerts["alerts"]) == body["alerts"]
    aid = alerts["alerts"][0]["alert_id"]
    assert client.patch(f"/alerts/{aid}", json={"status": "false_positive", "note": "known customer"}).status_code == 200
    assert client.patch(f"/alerts/{aid}", json={"status": "escalated"}).status_code == 422
    assert client.patch("/alerts/424242", json={"status": "escalated"}).status_code == 404


def test_api_validation(client, synth):
    bad = _tx(synth.iloc[0]) | {"Amount": -5}
    assert client.post("/score", json=bad).status_code == 422
    missing = _tx(synth.iloc[0])
    missing.pop("V3")
    assert client.post("/score", json=missing).status_code == 422
    assert client.post("/score/batch", json={"transactions": []}).status_code == 422
    assert client.get("/alerts", params={"status": "nope"}).status_code == 422


def test_cli_score(bundle, synth, tmp_path, monkeypatch):
    import joblib

    from fraudguard import cli

    model = tmp_path / "m.joblib"
    joblib.dump(bundle, model)
    monkeypatch.setattr(cli, "MODEL_PATH", model)
    src = tmp_path / "in.csv"
    synth.head(100).to_csv(src, index=False)
    out = tmp_path / "out.xlsx"
    assert cli.main(["score", str(src), "--output", str(out)]) == 0
    assert out.exists()
    assert cli.main(["score", str(tmp_path / "missing.csv"), "--output", str(out)]) == 1
    np.testing.assert_equal(pd.read_excel(out, sheet_name="All scored").shape[0], 100)
