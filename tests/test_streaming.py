import numpy as np
import pandas as pd
import pytest

from src.drift import psi, psi_level
from src.features import FEATURE_COLUMNS, build_features
from src.generate_data import generate
from src.streaming import IncrementalFeatureStore


def test_incremental_features_equal_batch():
    df = generate(n_users=120, days=20, seed=11)
    batch = build_features(df).sort_values("timestamp").reset_index(drop=True)
    store = IncrementalFeatureStore()
    rows = [store.process(tx) for tx in
            df.sort_values("timestamp").itertuples(index=False)]
    stream = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    for col in FEATURE_COLUMNS:
        np.testing.assert_allclose(
            stream[col].values, batch[col].values, rtol=1e-9, atol=1e-6,
            err_msg=f"feature {col} diverges between streaming and batch")


def test_first_transaction_sees_zero_velocity():
    df = generate(n_users=10, days=3, seed=5)
    store = IncrementalFeatureStore()
    tx = df.sort_values("timestamp").iloc[0]
    feats = store.features_for(tx)
    assert feats["tx_count_1h"] == 0
    assert feats["tx_count_24h"] == 0
    assert feats["amount_vs_user_median"] == 1.0
    assert feats["new_beneficiary"] == 1


def test_psi_identical_distributions_is_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert psi(x, x.copy()) == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20000)
    same = rng.normal(0, 1, 20000)
    shifted = rng.normal(1.5, 1, 20000)
    assert psi(ref, same) < 0.10
    assert psi(ref, shifted) > 0.25
    assert psi_level(psi(ref, shifted)) == "significant"


def test_psi_binary_feature():
    ref = np.array([0] * 900 + [1] * 100)
    cur = np.array([0] * 500 + [1] * 500)
    assert psi(ref, cur) > 0.25
