"""Streaming scoring with incremental per-user feature state.

Transactions are processed one by one in timestamp order. Each user's
state holds only what the batch pipeline in ``features.py`` would have
seen from strictly-prior transactions, so streaming features are
equivalent to batch features (proven in tests/test_streaming.py) while
never recomputing history:

- sorted prior amounts (bisect insert) -> expanding median / p95 in O(1)
- a 24h deque of (timestamp, amount, beneficiary) -> velocity counts,
  amount sum, distinct beneficiaries. The batch pipeline shifts its
  rolling windows by one row, so the window is anchored at the user's
  previous transaction; the store snapshots those window aggregates at
  each update and serves the snapshot for the next transaction, which
  reproduces batch semantics exactly.
- first device / city, seen beneficiaries, last timestamp
"""
from __future__ import annotations

import bisect
import math
import time
from collections import deque
from dataclasses import dataclass, field

import warnings

import numpy as np
import pandas as pd

try:
    from features import FEATURE_COLUMNS
except ImportError:  # package import (tests)
    from src.features import FEATURE_COLUMNS
except ImportError:  # package import (tests)
    from src.features import FEATURE_COLUMNS

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(hours=24)


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted list.

    Matches pandas/numpy default (method='linear')."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[int(pos)]
    return sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo)


@dataclass
class _UserState:
    amounts_sorted: list = field(default_factory=list)
    window: deque = field(default_factory=deque)  # (ts, amount, beneficiary), last 24h
    amount_sum_24h: float = 0.0
    beneficiary_counts: dict = field(default_factory=dict)
    snapshot: dict = field(default_factory=lambda: {
        "tx_count_1h": 0, "tx_count_24h": 0,
        "amount_sum_24h": 0.0, "beneficiaries_24h": 0})
    first_device: object = None
    first_city: object = None
    seen_beneficiaries: set = field(default_factory=set)
    last_ts: object = None


class IncrementalFeatureStore:
    """Computes the 17 batch features for one transaction at a time."""

    def __init__(self) -> None:
        self._users: dict[int, _UserState] = {}

    def _state(self, user_id: int) -> _UserState:
        st = self._users.get(user_id)
        if st is None:
            st = self._users[user_id] = _UserState()
        return st

    def features_for(self, tx) -> dict:
        """Features from strictly-prior state; does not mutate state."""
        st = self._state(tx.user_id)
        ts = tx.timestamp
        if st.amounts_sorted:
            med = _quantile_sorted(st.amounts_sorted, 0.5)
            p95 = _quantile_sorted(st.amounts_sorted, 0.95)
            vs_median = tx.amount_idr / med
            vs_p95 = tx.amount_idr / p95
        else:
            vs_median = vs_p95 = 1.0
        hour = ts.hour
        return {
            "amount_idr": float(tx.amount_idr),
            "log_amount": float(np.log1p(tx.amount_idr)),
            "hour": hour,
            "is_night": int(hour in (0, 1, 2, 3, 4)),
            "account_age_days": int(tx.account_age_days),
            "amount_vs_user_median": float(vs_median),
            "amount_vs_user_p95": float(vs_p95),
            "tx_count_1h": st.snapshot["tx_count_1h"],
            "tx_count_24h": st.snapshot["tx_count_24h"],
            "amount_sum_24h": float(st.snapshot["amount_sum_24h"]),
            "minutes_since_prev_tx": (
                (ts - st.last_ts).total_seconds() / 60.0
                if st.last_ts is not None else 99999.0
            ),
            "new_device": int(st.first_device is not None and tx.device_id != st.first_device),
            "new_city": int(st.first_city is not None and tx.city != st.first_city),
            "new_beneficiary": int(tx.beneficiary_id not in st.seen_beneficiaries),
            "beneficiaries_24h": st.snapshot["beneficiaries_24h"],
            "channel_qris": int(tx.channel == "qris"),
            "channel_transfer_bank": int(tx.channel == "transfer_bank"),
        }

    def update(self, tx) -> None:
        """Fold a scored transaction into the user's state."""
        st = self._state(tx.user_id)
        bisect.insort(st.amounts_sorted, float(tx.amount_idr))
        st.window.append((tx.timestamp, float(tx.amount_idr), tx.beneficiary_id))
        st.amount_sum_24h += float(tx.amount_idr)
        st.beneficiary_counts[tx.beneficiary_id] = (
            st.beneficiary_counts.get(tx.beneficiary_id, 0) + 1
        )
        cutoff = tx.timestamp - DAY
        while st.window and st.window[0][0] <= cutoff:
            _, amt, ben = st.window.popleft()
            st.amount_sum_24h -= amt
            st.beneficiary_counts[ben] -= 1
            if st.beneficiary_counts[ben] == 0:
                del st.beneficiary_counts[ben]
        cutoff_1h = tx.timestamp - HOUR
        count_1h = 0
        for w_ts, _, _ in reversed(st.window):
            if w_ts > cutoff_1h:
                count_1h += 1
            else:
                break
        st.snapshot = {
            "tx_count_1h": count_1h,
            "tx_count_24h": len(st.window),
            "amount_sum_24h": float(st.amount_sum_24h),
            "beneficiaries_24h": len(st.beneficiary_counts),
        }
        if st.first_device is None:
            st.first_device = tx.device_id
            st.first_city = tx.city
        st.seen_beneficiaries.add(tx.beneficiary_id)
        st.last_ts = tx.timestamp

    def process(self, tx) -> dict:
        feats = self.features_for(tx)
        self.update(tx)
        return feats


def stream_score(df: pd.DataFrame, model, warmup_until=None) -> dict:
    """Score ``df`` one transaction at a time in timestamp order.

    Rows with timestamp < ``warmup_until`` only update state (history a
    production service would already hold); the rest are scored with
    per-transaction latency (feature computation + model inference).
    Returns scores, feature rows, and latency array for scored rows.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    store = IncrementalFeatureStore()
    scores, feat_rows, latencies, scored_idx = [], [], [], []
    for i, tx in enumerate(df.itertuples(index=False)):
        if warmup_until is not None and tx.timestamp < warmup_until:
            store.update(tx)
            continue
        t0 = time.perf_counter()
        feats = store.features_for(tx)
        x = np.array([[feats[c] for c in FEATURE_COLUMNS]], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = float(model.predict_proba(x)[0, 1])
        latencies.append(time.perf_counter() - t0)
        store.update(tx)
        scores.append(score)
        feat_rows.append(feats)
        scored_idx.append(i)
    return {
        "scores": np.array(scores),
        "features": pd.DataFrame(feat_rows, columns=FEATURE_COLUMNS),
        "latency_s": np.array(latencies),
        "index": np.array(scored_idx),
        "frame": df.iloc[scored_idx].reset_index(drop=True),
    }
