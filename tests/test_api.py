import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from serve import ScoreRequest, health, score

TAKEOVER = {"amount_idr": 5000000, "log_amount": 15.42, "hour": 2, "is_night": 1,
    "account_age_days": 400, "amount_vs_user_median": 25, "amount_vs_user_p95": 10,
    "tx_count_1h": 12, "tx_count_24h": 20, "amount_sum_24h": 30000000,
    "minutes_since_prev_tx": 1, "new_device": 1, "new_city": 1, "new_beneficiary": 1,
    "beneficiaries_24h": 8, "channel_qris": 0, "channel_transfer_bank": 1}
NORMAL = {"amount_idr": 50000, "log_amount": 10.82, "hour": 12, "is_night": 0,
    "account_age_days": 400, "amount_vs_user_median": 1, "amount_vs_user_p95": 0.5,
    "tx_count_1h": 0, "tx_count_24h": 1, "amount_sum_24h": 50000,
    "minutes_since_prev_tx": 600, "new_device": 0, "new_city": 0, "new_beneficiary": 0,
    "beneficiaries_24h": 1, "channel_qris": 1, "channel_transfer_bank": 0}


def test_health():
    assert health()["status"] == "ok"


def test_takeover_blocked_normal_allowed():
    assert score(ScoreRequest(**TAKEOVER))["decision"] == "block"
    assert score(ScoreRequest(**NORMAL))["decision"] == "allow"
