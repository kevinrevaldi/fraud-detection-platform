"""Delayed-label feedback loop experiment.

Fraud is confirmed days after the transaction (chargebacks, victim
reports); legitimate transactions are effectively known immediately.
At a retraining moment T, three label strategies are compared on the
same future test period:

- ``oracle``: train on all pre-T transactions with true labels
  (upper bound; impossible in production).
- ``naive``: train on all pre-T transactions, but fraud whose label
  has not matured by T is still labeled legitimate — the silent
  label-noise trap of retraining on fresh data.
- ``matured_only``: drop the immature window entirely and train only
  where labels are final — clean labels, staler data.

Label delay is modeled as a fixed D days per fraud transaction
(swept over 0/3/5/7); the production policy uses the 3-7 day band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

try:
    from features import FEATURE_COLUMNS
except ImportError:  # package import (tests)
    from src.features import FEATURE_COLUMNS

MODEL_PARAMS = {"max_iter": 400, "learning_rate": 0.06, "max_leaf_nodes": 63,
                "class_weight": "balanced", "random_state": 42}


def _fit_score(train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame) -> float:
    model = HistGradientBoostingClassifier(**MODEL_PARAMS)
    model.fit(train[FEATURE_COLUMNS], y)
    score = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    return float(average_precision_score(test["is_fraud"], score))


def delayed_label_experiment(df: pd.DataFrame, retrain_at,
                             delays=(0, 3, 5, 7)) -> pd.DataFrame:
    """df must already carry batch features. Test = rows >= retrain_at."""
    history = df[df.timestamp < retrain_at].reset_index(drop=True)
    test = df[df.timestamp >= retrain_at].reset_index(drop=True)
    rows = []
    oracle = _fit_score(history, history["is_fraud"].values, test)
    for delay in delays:
        matured_by = history["timestamp"] + pd.Timedelta(days=delay)
        known_fraud = (history["is_fraud"] == 1) & (matured_by <= retrain_at)
        naive_y = known_fraud.astype(int).values
        naive = _fit_score(history, naive_y, test)
        matured = history[matured_by <= retrain_at]
        matured_only = _fit_score(matured, matured["is_fraud"].values, test)
        rows.append({
            "delay_days": delay,
            "oracle_pr_auc": oracle,
            "naive_pr_auc": naive,
            "matured_only_pr_auc": matured_only,
            "naive_degradation": oracle - naive,
            "matured_only_degradation": oracle - matured_only,
            "fraud_labels_hidden": int(((history["is_fraud"] == 1) & ~known_fraud).sum()),
            "matured_train_rows": len(matured),
        })
    return pd.DataFrame(rows)
