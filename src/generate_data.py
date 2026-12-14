"""Synthetic Indonesian e-wallet transaction generator.

Generates a realistic transaction stream with labeled fraud patterns:
- account takeover bursts (rapid transfers after long dormancy)
- velocity attacks (many small QRIS payments in minutes)
- mule fan-out (one account paying many new beneficiaries)
- amount anomalies (transfers far above the user's baseline)

No external dataset or account is required; the generator is seeded so the
whole pipeline is reproducible end to end.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ["qris", "transfer_bank", "topup", "bill_payment", "ecommerce"]
MERCHANT_CATEGORIES = ["fnb", "retail", "transport", "telco", "utilities", "entertainment", "marketplace"]
CITIES = ["Surabaya", "Jakarta", "Bandung", "Semarang", "Yogyakarta", "Malang", "Medan", "Makassar"]


def generate(n_users: int = 4000, days: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-10-01")

    users = pd.DataFrame({
        "user_id": np.arange(n_users),
        "home_city": rng.choice(CITIES, n_users, p=[.22, .26, .10, .08, .08, .08, .09, .09]),
        "account_age_days": rng.integers(30, 1500, n_users),
        "base_amount": rng.lognormal(mean=11.0, sigma=0.7, size=n_users),  # ~Rp60k median
        "daily_freq": rng.gamma(shape=1.6, scale=1.4, size=n_users),
        "device_id": rng.integers(0, 10**6, n_users),
    })

    rows = []
    fraud_users = set(rng.choice(n_users, size=int(n_users * 0.03), replace=False).tolist())

    for _, u in users.iterrows():
        n_tx = int(rng.poisson(u.daily_freq * days))
        if n_tx == 0:
            continue
        offsets = np.sort(rng.uniform(0, days * 24 * 3600, n_tx))
        ts = start + pd.to_timedelta(offsets, unit="s")
        amounts = rng.lognormal(mean=np.log(u.base_amount), sigma=0.55, size=n_tx)
        channels = rng.choice(CHANNELS, n_tx, p=[.42, .18, .15, .12, .13])
        cities = np.where(rng.random(n_tx) < 0.88, u.home_city, rng.choice(CITIES, n_tx))
        devices = np.where(rng.random(n_tx) < 0.94, u.device_id, rng.integers(0, 10**6, n_tx))
        beneficiaries = rng.integers(0, 500, n_tx)
        frame = pd.DataFrame({
            "timestamp": ts, "user_id": int(u.user_id), "amount_idr": amounts.round(-2),
            "channel": channels, "merchant_category": rng.choice(MERCHANT_CATEGORIES, n_tx),
            "city": cities, "device_id": devices, "beneficiary_id": beneficiaries,
            "account_age_days": int(u.account_age_days), "is_fraud": 0, "fraud_pattern": "",
        })
        rows.append(frame)

        if int(u.user_id) in fraud_users:
            pattern = rng.choice(["takeover", "velocity", "mule", "amount_anomaly"])
            burst_start = start + pd.to_timedelta(rng.uniform(days * 0.5, days * 0.95) * 86400, unit="s")
            if pattern == "takeover":
                k = int(rng.integers(4, 9))
                fts = burst_start + pd.to_timedelta(np.sort(rng.uniform(0, 1800, k)), unit="s")
                f = pd.DataFrame({
                    "timestamp": fts, "user_id": int(u.user_id),
                    "amount_idr": (u.base_amount * rng.uniform(6, 20, k)).round(-2),
                    "channel": "transfer_bank", "merchant_category": "marketplace",
                    "city": rng.choice([c for c in CITIES if c != u.home_city]),
                    "device_id": int(rng.integers(0, 10**6)),
                    "beneficiary_id": rng.integers(500, 520, k),
                    "account_age_days": int(u.account_age_days), "is_fraud": 1, "fraud_pattern": pattern,
                })
            elif pattern == "velocity":
                k = int(rng.integers(15, 30))
                fts = burst_start + pd.to_timedelta(np.sort(rng.uniform(0, 900, k)), unit="s")
                f = pd.DataFrame({
                    "timestamp": fts, "user_id": int(u.user_id),
                    "amount_idr": (rng.uniform(15000, 75000, k)).round(-2),
                    "channel": "qris", "merchant_category": "retail",
                    "city": u.home_city, "device_id": int(u.device_id),
                    "beneficiary_id": rng.integers(0, 500, k),
                    "account_age_days": int(u.account_age_days), "is_fraud": 1, "fraud_pattern": pattern,
                })
            elif pattern == "mule":
                k = int(rng.integers(8, 16))
                fts = burst_start + pd.to_timedelta(np.sort(rng.uniform(0, 7200, k)), unit="s")
                f = pd.DataFrame({
                    "timestamp": fts, "user_id": int(u.user_id),
                    "amount_idr": (rng.uniform(200000, 1500000, k)).round(-2),
                    "channel": "transfer_bank", "merchant_category": "marketplace",
                    "city": u.home_city, "device_id": int(u.device_id),
                    "beneficiary_id": np.arange(1000, 1000 + k),
                    "account_age_days": int(u.account_age_days), "is_fraud": 1, "fraud_pattern": pattern,
                })
            else:  # amount_anomaly
                k = int(rng.integers(1, 4))
                fts = burst_start + pd.to_timedelta(np.sort(rng.uniform(0, 86400, k)), unit="s")
                f = pd.DataFrame({
                    "timestamp": fts, "user_id": int(u.user_id),
                    "amount_idr": (u.base_amount * rng.uniform(15, 40, k)).round(-2),
                    "channel": rng.choice(["transfer_bank", "ecommerce"], k),
                    "merchant_category": "marketplace", "city": u.home_city,
                    "device_id": int(u.device_id), "beneficiary_id": rng.integers(500, 520, k),
                    "account_age_days": int(u.account_age_days), "is_fraud": 1, "fraud_pattern": pattern,
                })
            rows.append(f)

    df = pd.concat(rows, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "tx_id", np.arange(len(df)))
    return df


if __name__ == "__main__":
    df = generate()
    df.to_parquet("data/transactions.parquet", index=False)
    print(f"rows={len(df)} fraud={int(df.is_fraud.sum())} rate={df.is_fraud.mean():.4%}")
    print(df.groupby("fraud_pattern").size().to_string())
