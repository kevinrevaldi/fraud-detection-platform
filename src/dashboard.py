"""Streamlit monitoring dashboard (Milestone 3).

Reads the artifacts written by src/run_m3.py: daily rolling PR-AUC and
alert volume, weekly PSI drift, and the delayed-label experiment.

Run: PYTHONPATH=src streamlit run src/dashboard.py
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud Detection — Monitoring", layout="wide")
st.title("Fraud Detection Platform — Monitoring")

with open("results/m3_metrics.json") as f:
    m = json.load(f)
daily = pd.read_csv("results/monitoring_daily.csv", parse_dates=["date"])
weekly = pd.read_csv("results/psi_weekly.csv")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Streaming PR-AUC", f"{m['streaming_pr_auc']:.3f}",
          f"batch {m['batch_pr_auc']:.3f}")
c2.metric("Latency p95", f"{m['latency_ms']['p95']:.2f} ms/tx",
          f"{m['latency_ms']['throughput_tx_per_s']:.0f} tx/s")
c3.metric("Alerts (test period)", f"{m['total_alerts_test_period']:,}",
          f"threshold {m['alert_threshold']:.3f}")
top_psi = m["psi_train_vs_test"][0]
c4.metric("Max PSI (train vs test)", f"{top_psi['psi']:.3f}",
          top_psi["feature"])

st.subheader("Daily PR-AUC (streaming scores)")
st.line_chart(daily.set_index("date")["pr_auc"])
st.subheader("Daily alert volume vs confirmed fraud")
st.bar_chart(daily.set_index("date")[["alerts", "fraud"]])
st.subheader("Weekly PSI drift vs first week (max / mean across features)")
st.line_chart(weekly.set_index("week_start")[["max_psi", "mean_psi"]])
st.caption("PSI < 0.10 stable · 0.10–0.25 moderate · > 0.25 significant (retrain).")

st.subheader("Per-feature PSI — reference (train) vs current (test)")
st.dataframe(pd.DataFrame(m["psi_train_vs_test"]), use_container_width=True)
st.subheader("Delayed-label retraining experiment")
st.dataframe(pd.DataFrame(m["delayed_labels"]), use_container_width=True)
