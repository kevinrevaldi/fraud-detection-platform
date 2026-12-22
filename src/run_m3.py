"""Milestone 3 runner: streaming scoring, PSI drift, delayed labels.

Writes results/m3_metrics.json and results/monitoring_daily.csv
(consumed by src/dashboard.py). All numbers are measured on the run;
nothing is hardcoded.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from delayed_labels import MODEL_PARAMS, delayed_label_experiment
from drift import psi_report
from features import FEATURE_COLUMNS, build_features
from streaming import stream_score


def main() -> None:
    df = pd.read_parquet("data/transactions.parquet")
    featured = build_features(df)
    split_at = featured["timestamp"].quantile(0.75)
    train = featured[featured.timestamp < split_at]
    test = featured[featured.timestamp >= split_at].reset_index(drop=True)
    print(f"train={len(train)} test={len(test)} split_at={split_at}")

    model = HistGradientBoostingClassifier(**MODEL_PARAMS)
    model.fit(train[FEATURE_COLUMNS], train["is_fraud"])
    batch_score = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    batch_pr_auc = float(average_precision_score(test["is_fraud"], batch_score))
    print(f"batch PR-AUC={batch_pr_auc:.4f}")

    # --- Streaming: warm state on train period, score test one by one.
    out = stream_score(df, model, warmup_until=split_at)
    stream_pr_auc = float(average_precision_score(out["frame"]["is_fraud"], out["scores"]))
    lat_ms = out["latency_s"] * 1000
    # Feature equivalence vs batch on the same test rows.
    batch_feats = test[FEATURE_COLUMNS].reset_index(drop=True)
    max_diff = (out["features"].reset_index(drop=True) - batch_feats).abs().max()
    print(f"streaming PR-AUC={stream_pr_auc:.4f}  scored={len(out['scores'])}")
    print(f"latency ms: mean={lat_ms.mean():.3f} p50={np.percentile(lat_ms,50):.3f} "
          f"p95={np.percentile(lat_ms,95):.3f} p99={np.percentile(lat_ms,99):.3f} "
          f"max={lat_ms.max():.3f}  throughput={1000/lat_ms.mean():.0f} tx/s")
    print("max |streaming-batch| feature diff:")
    print(max_diff.to_string())

    # --- Drift: PSI train (reference) vs test (current) + weekly series.
    report = psi_report(train, test, FEATURE_COLUMNS)
    print("\nPSI reference=train period, current=test period:")
    print(report.round(4).to_string(index=False))
    weekly = []
    featured["week"] = featured["timestamp"].dt.to_period("W").dt.start_time
    ref = featured[featured.week == featured.week.min()]
    for week, grp in featured.groupby("week"):
        r = psi_report(ref, grp, FEATURE_COLUMNS)
        weekly.append({"week_start": str(week.date()),
                       "max_psi": float(r.psi.max()),
                       "max_psi_feature": r.iloc[0].feature,
                       "mean_psi": float(r.psi.mean())})
    weekly = pd.DataFrame(weekly)
    print("\nWeekly PSI vs first week:")
    print(weekly.round(4).to_string(index=False))

    # --- Daily monitoring series for the dashboard.
    with open("models/metrics.json") as f:
        threshold = json.load(f)["results"][1]["cost_optimal"]["threshold"]
    mon = out["frame"][["timestamp", "is_fraud"]].copy()
    mon["score"] = out["scores"]
    mon["alert"] = (mon.score >= threshold).astype(int)
    mon["date"] = mon.timestamp.dt.date
    daily = mon.groupby("date").agg(
        transactions=("is_fraud", "size"), fraud=("is_fraud", "sum"),
        alerts=("alert", "sum")).reset_index()
    daily["pr_auc"] = [
        float(average_precision_score(g.is_fraud, g.score)) if g.is_fraud.sum() else np.nan
        for _, g in mon.groupby("date")
    ]
    print(f"\ndaily monitoring rows={len(daily)} threshold={threshold:.4f} "
          f"total alerts={int(daily.alerts.sum())}")

    # --- Delayed-label experiment at the same retrain moment.
    delay = delayed_label_experiment(featured, split_at)
    print("\nDelayed-label experiment (retrain at split, test after):")
    print(delay.round(4).to_string(index=False))

    os.makedirs("results", exist_ok=True)
    daily.to_csv("results/monitoring_daily.csv", index=False)
    weekly.to_csv("results/psi_weekly.csv", index=False)
    metrics = {
        "batch_pr_auc": batch_pr_auc,
        "streaming_pr_auc": stream_pr_auc,
        "streamed_transactions": int(len(out["scores"])),
        "latency_ms": {
            "mean": float(lat_ms.mean()), "p50": float(np.percentile(lat_ms, 50)),
            "p95": float(np.percentile(lat_ms, 95)), "p99": float(np.percentile(lat_ms, 99)),
            "max": float(lat_ms.max()),
            "throughput_tx_per_s": float(1000 / lat_ms.mean()),
        },
        "feature_equivalence_max_abs_diff": {k: float(v) for k, v in max_diff.items()},
        "psi_train_vs_test": report.round(4).to_dict("records"),
        "alert_threshold": float(threshold),
        "total_alerts_test_period": int(daily.alerts.sum()),
        "delayed_labels": delay.round(4).to_dict("records"),
    }
    with open("results/m3_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved results/m3_metrics.json, results/monitoring_daily.csv, results/psi_weekly.csv")


if __name__ == "__main__":
    main()
