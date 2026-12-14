import pandas as pd

from src.features import FEATURE_COLUMNS, build_features
from src.generate_data import generate


def test_generator_labels_and_rate():
    df = generate(n_users=200, days=10, seed=7)
    assert len(df) > 0
    assert set(df["is_fraud"].unique()) <= {0, 1}
    assert 0 < df["is_fraud"].mean() < 0.05


def test_features_no_leakage_shape():
    df = generate(n_users=100, days=5, seed=3)
    out = build_features(df)
    for col in FEATURE_COLUMNS:
        assert col in out.columns
        assert out[col].notna().all()
    # First transaction of every user must see zero prior velocity.
    firsts = out.groupby("user_id").head(1)
    assert (firsts["tx_count_24h"] == 0).all()
