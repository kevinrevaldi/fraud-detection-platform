"""Leakage-safe behavioral features.

Every feature uses only transactions strictly before the current one
(expanding/rolling windows shifted by one), mirroring what a real-time
scoring service could know at decision time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "amount_idr", "log_amount", "hour", "is_night", "account_age_days",
    "amount_vs_user_median", "amount_vs_user_p95",
    "tx_count_1h", "tx_count_24h", "amount_sum_24h",
    "minutes_since_prev_tx", "new_device", "new_city", "new_beneficiary",
    "beneficiaries_24h", "channel_qris", "channel_transfer_bank",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["user_id", "timestamp"]).copy()
    g = df.groupby("user_id", sort=False)

    df["log_amount"] = np.log1p(df["amount_idr"])
    df["hour"] = df["timestamp"].dt.hour
    df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4]).astype(int)

    med = g["amount_idr"].transform(lambda s: s.expanding().median().shift(1))
    p95 = g["amount_idr"].transform(lambda s: s.expanding().quantile(0.95).shift(1))
    df["amount_vs_user_median"] = (df["amount_idr"] / med).fillna(1.0)
    df["amount_vs_user_p95"] = (df["amount_idr"] / p95).fillna(1.0)

    df["minutes_since_prev_tx"] = (g["timestamp"].diff().dt.total_seconds() / 60).fillna(99999)

    def rolling_count(s: pd.Series, window: str) -> pd.Series:
        idx = s.index
        tmp = pd.Series(1, index=s.values)
        out = tmp.rolling(window).sum().shift(1)
        return pd.Series(out.values, index=idx)

    def rolling_sum(ts: pd.Series, amt: pd.Series, window: str) -> pd.Series:
        tmp = pd.Series(amt.values, index=ts.values)
        out = tmp.rolling(window).sum().shift(1)
        return pd.Series(out.values, index=ts.index)

    df["tx_count_1h"] = g.apply(lambda x: rolling_count(x["timestamp"], "1h"), include_groups=False).reset_index(level=0, drop=True).fillna(0)
    df["tx_count_24h"] = g.apply(lambda x: rolling_count(x["timestamp"], "24h"), include_groups=False).reset_index(level=0, drop=True).fillna(0)
    df["amount_sum_24h"] = g.apply(lambda x: rolling_sum(x["timestamp"], x["amount_idr"], "24h"), include_groups=False).reset_index(level=0, drop=True).fillna(0)
    df["beneficiaries_24h"] = g.apply(
        lambda x: pd.Series(
            pd.Series(x["beneficiary_id"].values, index=x["timestamp"].values)
            .rolling("24h").apply(lambda v: len(set(v)), raw=True).shift(1).values,
            index=x.index), include_groups=False).reset_index(level=0, drop=True).fillna(0)

    df["new_device"] = (g["device_id"].transform(lambda s: s != s.expanding().apply(lambda v: v.iloc[0], raw=False))).astype(int)
    df["new_city"] = (df["city"] != g["city"].transform("first")).astype(int)
    df["new_beneficiary"] = g["beneficiary_id"].transform(lambda s: (~s.duplicated()).astype(int))

    df["channel_qris"] = (df["channel"] == "qris").astype(int)
    df["channel_transfer_bank"] = (df["channel"] == "transfer_bank").astype(int)
    return df.sort_values("timestamp").reset_index(drop=True)
