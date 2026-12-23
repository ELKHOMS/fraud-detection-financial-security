"""FraudGuard security dashboard (Streamlit).

Run: streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fraudguard.config import DB_URL, MODEL_PATH, PRETRAINED_PATH, RAW_FEATURES, SAMPLE_PATH
from fraudguard.data import DataValidationError, read_table, to_csv_bytes
from fraudguard.db import ALERT_STATUSES, ALLOWED_MOVES, alert_summary, list_alerts, make_session_factory, save_scored, update_alert
from fraudguard.evaluate import threshold_metrics
from fraudguard.explain import top_reasons
from fraudguard.reports import report_sheets, summary, to_excel_bytes, trend_by_amount, trend_by_hour
from fraudguard.scoring import score_transactions
from fraudguard.training import load_bundle, train

st.set_page_config(page_title="FraudGuard", page_icon="🛡️", layout="wide")
BAND_COLORS = {"low": "#2e7d32", "medium": "#f9a825", "high": "#ef6c00", "critical": "#c62828"}


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    own = load_bundle(MODEL_PATH) if MODEL_PATH.exists() else None
    if own is not None and not own["metrics"].get("fast_mode"):
        return own  # a model you trained yourself
    if PRETRAINED_PATH.exists():
        try:
            return load_bundle(PRETRAINED_PATH)  # full-data model shipped with the repo
        except Exception:  # noqa: BLE001 - e.g. a library version that cannot read it
            pass
    if own is not None:
        return own
    train(SAMPLE_PATH, MODEL_PATH, fast=True, log=lambda *_: None)
    return load_bundle(MODEL_PATH)


@st.cache_resource
def sessions():
    return make_session_factory(DB_URL)


@st.cache_data(show_spinner="Scoring...")
def score_cached(df: pd.DataFrame, _bundle, key: str) -> pd.DataFrame:
    return score_transactions(_bundle, df)


bundle = get_bundle()
m = bundle["metrics"]
t = m["test"]

st.title("🛡️ FraudGuard: transaction fraud detection")
st.caption(
    f"Model: **{m['model_name']}** · alert threshold **{m['threshold']:.3f}** (chosen on the validation period) · "
    f"trained on `{m['data']['file']}` ({m['data']['rows']:,} transactions, {m['data']['frauds']} fraud)"
)
if m.get("fast_mode") or m["data"]["file"] != "creditcard.csv":
    st.info("This model was trained on the small demo sample. Run `python -m fraudguard download && python -m fraudguard train` for the full-data model.")

tabs = st.tabs(["Overview", "Model evaluation", "Score transactions", "Alert queue", "Explain a transaction", "Trends"])

with tabs[0]:
    c = st.columns(5)
    c[0].metric("PR-AUC (test)", f"{t['pr_auc']:.3f}", help=f"Random guessing scores {t['base_rate']:.4f}")
    c[1].metric("ROC-AUC (test)", f"{t['roc_auc']:.3f}")
    c[2].metric("Precision at threshold", f"{t['precision']:.0%}")
    c[3].metric("Recall at threshold", f"{t['recall']:.0%}")
    c[4].metric("Net savings (test)", f"€{t.get('net_savings', 0):,.0f}", help="Fraud amount caught minus €5 review cost per alert")
    st.markdown(
        f"""
On the **last 20% of the timeline** (held out, never used for choosing anything) the model raised
**{t['tp'] + t['fp']:,} alerts** out of {t['tp'] + t['fp'] + t['tn'] + t['fn']:,} transactions:
**{t['tp']} were real fraud** and {t['fp']} were false alarms. It missed **{t['fn']}** fraud cases.

**Data:** ULB / Worldline credit card transactions (September 2013, European cardholders). Columns V1-V28 are
PCA components released instead of the original features for confidentiality, so explanations name components,
not business fields.
"""
    )
    st.dataframe(bundle["comparison"].round(4), width="stretch", hide_index=True)

with tabs[1]:
    pred = bundle["test_predictions"]
    left, right = st.columns(2)
    curve = m.get("pr_curve_test") or {}
    if curve:
        fig = go.Figure(go.Scatter(x=curve["recall"], y=curve["precision"], mode="lines", line_shape="vh", name=m["model_name"]))
        fig.add_hline(y=t["base_rate"], line_dash="dot", annotation_text="random guess")
        fig.update_layout(title="Precision-recall curve (test period)", xaxis_title="Recall", yaxis_title="Precision", height=420)
        left.plotly_chart(fig, width="stretch")
    thr = right.slider("Try another alert threshold", 0.01, 0.99, float(round(m["threshold"], 2)), 0.01)
    review_cost = right.number_input("Review cost per alert (€)", 0.0, 100.0, float(m.get("review_cost_eur", 5.0)), 1.0)
    tm = threshold_metrics(pred["y"], pred["score"], thr, pred["amount"], review_cost)
    cm = pd.DataFrame([[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]], index=["Genuine", "Fraud"], columns=["Not flagged", "Flagged"])
    right.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale="Blues", title="Confusion matrix (test)").update_layout(height=320), width="stretch")
    r = right.columns(3)
    r[0].metric("Precision", f"{tm['precision']:.0%}")
    r[1].metric("Recall", f"{tm['recall']:.0%}")
    r[2].metric("Net savings", f"€{tm['net_savings']:,.0f}")
    st.caption("The threshold in production is the one tuned on the validation period. Moving it here only shows the trade-off; it does not retrain or change the saved model.")

with tabs[2]:
    st.write(f"Upload a CSV or Excel file with columns `{', '.join(RAW_FEATURES[:3])} ... V28, Amount` (optional `Class`, `tx_id`).")
    up = st.file_uploader("Transactions file", type=["csv", "xlsx"])
    try:
        raw = read_table(up) if up else pd.read_csv(SAMPLE_PATH)
        source = up.name if up else "demo sample (real ULB rows)"
        scored = score_cached(raw, bundle, source + str(len(raw)))
    except DataValidationError as exc:
        st.error(str(exc))
        st.stop()
    st.session_state["scored"] = scored
    if not up:
        st.caption("The demo sample is real ULB rows (all 492 frauds + 10,000 random genuine ones). Many of them were in the training period, "
                   "so the catch rate here looks better than reality. The honest, held-out numbers are on the Overview and Model evaluation tabs.")
    s = summary(scored)
    c = st.columns(4)
    c[0].metric("Transactions", f"{s['transactions']:,}")
    c[1].metric("Alerts", f"{s['alerts']:,}", f"{s['alert_rate']:.2%} of rows", delta_color="off")
    c[2].metric("Flagged amount", f"€{s['amount_flagged']:,.0f}")
    if "recall" in s and s["recall"] is not None:
        c[3].metric("Known frauds caught", f"{s['frauds_caught']}/{s['known_frauds']}")
    bands = st.multiselect("Risk bands", ["critical", "high", "medium", "low"], default=["critical", "high"])
    view = scored[scored["risk_band"].isin(bands)].sort_values("risk_score", ascending=False)
    st.dataframe(view, width="stretch", hide_index=True, height=360)
    d = st.columns(3)
    d[0].download_button("Download CSV", to_csv_bytes(scored), "scored_transactions.csv", "text/csv")
    d[1].download_button("Download Excel report", to_excel_bytes(report_sheets(scored, m)), "fraud_report.xlsx")
    if d[2].button("Send alerts to the review queue"):
        with sessions()() as sess:
            b = save_scored(sess, scored, source, bundle["model_name"], bundle["threshold"])
        st.success(f"Saved batch {b.id}: {b.n_alerts} alerts added to the queue.")

with tabs[3]:
    with sessions()() as sess:
        summ = alert_summary(sess)
        c = st.columns(5)
        for i, status in enumerate(ALERT_STATUSES):
            c[i].metric(status.replace("_", " ").title(), summ[status])
        if summ["review_precision"] is not None:
            c[4].metric("Confirmed share of reviewed", f"{summ['review_precision']:.0%}")
        status = st.selectbox("Show", ["all", *ALERT_STATUSES])
        alerts = list_alerts(sess, None if status == "all" else status)
    if alerts.empty:
        st.info("No alerts yet. Score a file and press 'Send alerts to the review queue'.")
    else:
        st.dataframe(alerts, width="stretch", hide_index=True, height=320)
        with st.form("review"):
            aid = st.selectbox("Alert", alerts["alert_id"].tolist())
            current = alerts.set_index("alert_id").loc[aid, "status"]
            options = sorted(ALLOWED_MOVES[current]) or [current]
            new = st.selectbox(f"New status (now: {current})", options)
            note = st.text_input("Analyst note")
            if st.form_submit_button("Update alert"):
                try:
                    with sessions()() as sess:
                        update_alert(sess, int(aid), new, note)
                    st.success("Updated.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

with tabs[4]:
    scored = st.session_state.get("scored")
    if scored is None:
        st.info("Score a file first.")
    else:
        top = scored.sort_values("risk_score", ascending=False)
        tx = st.selectbox("Transaction (highest risk first)", top["tx_id"].head(300).tolist())
        raw_all = read_table(up) if up else pd.read_csv(SAMPLE_PATH)
        if "tx_id" not in raw_all.columns:
            raw_all.insert(0, "tx_id", [f"TX{i:07d}" for i in range(len(raw_all))])
        row = raw_all[raw_all["tx_id"].astype(str) == tx]
        info = scored[scored["tx_id"] == tx].iloc[0]
        c = st.columns(4)
        c[0].metric("Risk score", f"{info['risk_score']:.1f}")
        c[1].metric("Band", info["risk_band"].title())
        c[2].metric("Amount", f"€{info['Amount']:,.2f}")
        c[3].metric("Anomaly percentile", f"{info['anomaly_pct']:.2%}")
        if info["reasons"]:
            st.warning(info["reasons"])
        reasons = top_reasons(bundle, row[RAW_FEATURES], k=8)
        fig = px.bar(reasons[::-1], x="effect", y="feature", orientation="h", color="direction",
                     color_discrete_map={"towards fraud": "#c62828", "towards genuine": "#2e7d32"},
                     title="What drove this score (model log-odds contribution)")
        st.plotly_chart(fig.update_layout(height=420), width="stretch")
        st.dataframe(reasons, hide_index=True, width="stretch")

with tabs[5]:
    scored = st.session_state.get("scored")
    if scored is not None:
        hour = trend_by_hour(scored)
        y = "fraud_rate_pct" if "fraud_rate_pct" in hour else "alert_rate_pct"
        st.plotly_chart(px.bar(hour, x="hour", y=["alerts"], title="Alerts by hour of the recording cycle").update_layout(height=360), width="stretch")
        st.plotly_chart(px.line(hour, x="hour", y=[y, "alert_rate_pct"], markers=True, title="Rates by hour (%)").update_layout(height=360), width="stretch")
        amt = trend_by_amount(scored)
        st.plotly_chart(px.bar(amt, x="amount_band", y="alerts", title="Alerts by amount band (€)").update_layout(height=360), width="stretch")
        st.plotly_chart(px.histogram(scored, x="risk_score", color="risk_band", nbins=50, log_y=True,
                                     color_discrete_map=BAND_COLORS, title="Risk score distribution (log scale)").update_layout(height=360), width="stretch")
        st.caption("'Hour' is hours since the start of the recording, modulo 24. The dataset does not say what clock time the recording started at.")
