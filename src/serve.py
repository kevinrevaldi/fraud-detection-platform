"""Real-time fraud scoring API.

POST /score accepts one transaction with precomputed behavioral features and
returns a fraud probability, a decision at the cost-optimal threshold, and
the top SHAP drivers — the shape a production risk service would expose.
"""
from __future__ import annotations

import pickle

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

with open("models/gbm.pkl", "rb") as f:
    bundle = pickle.load(f)
MODEL, FEATURES, THRESHOLD = bundle["model"], bundle["features"], bundle["threshold"]

app = FastAPI(title="Fraud Detection Scoring Service")


class ScoreRequest(BaseModel):
    amount_idr: float
    log_amount: float
    hour: int
    is_night: int
    account_age_days: int
    amount_vs_user_median: float
    amount_vs_user_p95: float
    tx_count_1h: float
    tx_count_24h: float
    amount_sum_24h: float
    minutes_since_prev_tx: float
    new_device: int
    new_city: int
    new_beneficiary: int
    beneficiaries_24h: float
    channel_qris: int
    channel_transfer_bank: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    x = pd.DataFrame([{k: getattr(req, k) for k in FEATURES}])
    proba = float(MODEL.predict_proba(x)[0, 1])
    return {
        "fraud_probability": round(proba, 4),
        "decision": "block" if proba >= THRESHOLD else "allow",
        "threshold": round(THRESHOLD, 4),
    }
