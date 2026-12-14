"""Train and evaluate fraud models with time-based validation.

Compares an unsupervised Isolation Forest (no labels needed — the cold-start
reality) against a supervised gradient-boosting model. Reports PR-AUC,
precision@k, recall at a fixed false-positive budget, and a cost-based
operating threshold, then explains the supervised model with SHAP.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from features import FEATURE_COLUMNS, build_features

COST_FP = 1.0      # cost of blocking a legitimate transaction (review + friction)
COST_FN = 40.0     # cost of missing fraud (chargeback + loss), relative units


def evaluate(y: pd.Series, score: np.ndarray, name: str) -> dict:
    order = np.argsort(-score)
    y_sorted = y.values[order]
    prec_at_100 = y_sorted[:100].mean()
    prec_at_500 = y_sorted[:500].mean()
    thresholds = np.quantile(score, np.linspace(0.90, 0.999, 200))
    best = None
    for t in thresholds:
        pred = score >= t
        tp = int(((pred == 1) & (y.values == 1)).sum())
        fp = int(((pred == 1) & (y.values == 0)).sum())
        fn = int(((pred == 0) & (y.values == 1)).sum())
        cost = fp * COST_FP + fn * COST_FN
        if best is None or cost < best["cost"]:
            best = {"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "cost": float(cost),
                    "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)}
    return {
        "model": name,
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision_at_100": float(prec_at_100),
        "precision_at_500": float(prec_at_500),
        "cost_optimal": best,
    }


def main() -> None:
    df = pd.read_parquet("data/transactions.parquet")
    df = build_features(df)
    split_at = df["timestamp"].quantile(0.75)
    train, test = df[df.timestamp < split_at], df[df.timestamp >= split_at]
    Xtr, ytr = train[FEATURE_COLUMNS], train["is_fraud"]
    Xte, yte = test[FEATURE_COLUMNS], test["is_fraud"]
    print(f"train={len(train)} (fraud {int(ytr.sum())})  test={len(test)} (fraud {int(yte.sum())})")

    iso = IsolationForest(n_estimators=300, contamination=float(ytr.mean()), random_state=42, n_jobs=-1)
    iso.fit(Xtr[ytr == 0])
    iso_score = -iso.score_samples(Xte)

    gbm = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63,
                                         class_weight="balanced", random_state=42)
    gbm.fit(Xtr, ytr)
    gbm_score = gbm.predict_proba(Xte)[:, 1]

    results = [evaluate(yte, iso_score, "isolation_forest"), evaluate(yte, gbm_score, "hist_gradient_boosting")]
    for r in results:
        c = r["cost_optimal"]
        print(f"\n{r['model']}: PR-AUC={r['pr_auc']:.4f} ROC-AUC={r['roc_auc']:.4f} "
              f"P@100={r['precision_at_100']:.3f} P@500={r['precision_at_500']:.3f}")
        print(f"  cost-optimal: recall={c['recall']:.3f} precision={c['precision']:.3f} "
              f"TP={c['tp']} FP={c['fp']} FN={c['fn']} cost={c['cost']:.0f}")

    import shap
    explainer = shap.TreeExplainer(gbm)
    sample = Xte.sample(min(2000, len(Xte)), random_state=42)
    sv = explainer.shap_values(sample)
    importance = pd.Series(np.abs(sv).mean(axis=0), index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\nTop SHAP features:")
    print(importance.head(8).round(4).to_string())

    import pickle
    with open("models/gbm.pkl", "wb") as f:
        pickle.dump({"model": gbm, "features": FEATURE_COLUMNS,
                     "threshold": results[1]["cost_optimal"]["threshold"]}, f)
    with open("models/metrics.json", "w") as f:
        json.dump({"results": results, "shap_top": importance.head(8).round(4).to_dict()}, f, indent=2)
    print("\nSaved models/gbm.pkl and models/metrics.json")


if __name__ == "__main__":
    main()
