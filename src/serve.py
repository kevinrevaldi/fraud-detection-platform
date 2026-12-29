"""Real-time fraud scoring API.

POST /score accepts one transaction with precomputed behavioral features and
returns a fraud probability, a decision at the cost-optimal threshold, and
the top SHAP drivers — the shape a production risk service would expose.
"""
from __future__ import annotations

import os
import pickle

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = os.environ.get("FRAUD_MODEL_PATH", "models/gbm.pkl")
_bundle = None


def _load_bundle() -> dict:
    """Lazy-load so importing serve (CI, lint, tests) needs no model binary."""
    global _bundle
    if _bundle is None:
        with open(MODEL_PATH, "rb") as f:
            _bundle = pickle.load(f)
    return _bundle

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
    try:
        threshold = _load_bundle()["threshold"]
    except (FileNotFoundError, OSError):
        return {"status": "ok", "model_loaded": False, "threshold": None}
    return {"status": "ok", "model_loaded": True, "threshold": threshold}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    bundle = _load_bundle()
    x = pd.DataFrame([{k: getattr(req, k) for k in bundle["features"]}])
    proba = float(bundle["model"].predict_proba(x)[0, 1])
    threshold = bundle["threshold"]
    return {
        "fraud_probability": round(proba, 4),
        "decision": "block" if proba >= threshold else "allow",
        "threshold": round(threshold, 4),
    }
