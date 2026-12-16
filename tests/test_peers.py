"""Tests for peer-aware baseline engine (SPEC_ADDENDUM.md Section C)."""

from __future__ import annotations

import pandas as pd

from src.peers import compute_peer_baselines


def test_merchant_vs_individual_peer_deviation() -> None:
    """A busy merchant with 400 payers and low forwarding stays low deviation,
    whereas an individual with 400 payers and fast forwarding scores high deviation.
    """
    accounts = [{"account_id": "MERCH_BUSY", "account_type": "merchant"}]
    accounts += [{"account_id": f"M{i}", "account_type": "merchant"} for i in range(10)]
    accounts.append({"account_id": "IND_MULE", "account_type": "individual"})
    accounts += [{"account_id": f"I{i}", "account_type": "individual"} for i in range(10)]
    accounts += [{"account_id": f"P{i}", "account_type": "individual"} for i in range(400)]
    accounts_df = pd.DataFrame(accounts)

    txns = []
    # 400 payers to MERCH_BUSY with low forwarding
    for i in range(400):
        txns.append({"txn_id": f"TM{i}", "ts": "2026-12-01T10:00:00", "src": f"P{i}", "dst": "MERCH_BUSY", "amount": 500.0, "channel": "UPI_P2M", "status": "success"})
    # 400 payers to IND_MULE + fast onward forwarding of 95%
    for i in range(400):
        txns.append({"txn_id": f"TI{i}", "ts": "2026-12-02T10:00:00", "src": f"P{i}", "dst": "IND_MULE", "amount": 500.0, "channel": "UPI_P2P", "status": "success"})
    txns.append({"txn_id": "TOUT", "ts": "2026-12-02T10:15:00", "src": "IND_MULE", "dst": "I0", "amount": 190000.0, "channel": "IMPS", "status": "success"})
    # Normal baseline transactions for peers
    for i in range(10):
        txns.append({"txn_id": f"TN_M{i}", "ts": "2026-12-03T12:00:00", "src": f"P{i}", "dst": f"M{i}", "amount": 400.0, "channel": "UPI_P2M", "status": "success"})
        txns.append({"txn_id": f"TN_I{i}", "ts": "2026-12-03T12:00:00", "src": f"P{i}", "dst": f"I{i}", "amount": 300.0, "channel": "UPI_P2P", "status": "success"})

    peer_df, _ = compute_peer_baselines(accounts_df, pd.DataFrame(txns))
    dev_map = peer_df.set_index("account_id")["peer_deviation"].to_dict()

    assert dev_map["MERCH_BUSY"] < 0.40
    assert dev_map["IND_MULE"] > 0.70

