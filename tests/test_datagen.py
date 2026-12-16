"""Tests for synthetic data generator invariants (Spec Section 4, 5)."""

from __future__ import annotations

import pandas as pd

import config
from src.datagen.generate import generate_dataset


def test_datagen_invariants(tmp_path) -> None:
    """Verify full-scale schemas, counts, invariants, hard negatives, and fraud flows."""
    accounts_df, txns_df, labels_df = generate_dataset(seed=config.SEED, out_dir=tmp_path)

    assert list(accounts_df.columns) == [
        "account_id",
        "account_type",
        "created_date",
        "bank",
        "city",
        "kyc_tier",
        "avg_balance",
    ]
    assert list(txns_df.columns) == [
        "txn_id",
        "ts",
        "src",
        "dst",
        "amount",
        "channel",
        "status",
    ]
    assert list(labels_df.columns) == ["account_id", "is_fraud", "pattern", "group_id"]

    # Full-scale target counts (~2,500 accounts, ~60,000 transactions)
    assert 2400 <= len(accounts_df) <= 2650
    assert 55000 <= len(txns_df) <= 65000
    assert len(labels_df) == len(accounts_df)

    # Transaction invariants
    assert (txns_df["amount"] > 0).all()
    assert (txns_df["src"] != txns_df["dst"]).all()
    assert txns_df["txn_id"].is_unique
    assert txns_df["ts"].is_monotonic_increasing

    win_start = pd.Timestamp(str(config.DATAGEN_CONFIG["window_start_iso"]))
    win_end = win_start + pd.Timedelta(days=int(config.DATAGEN_CONFIG["window_days"]))
    ts_dt = pd.to_datetime(txns_df["ts"])
    assert (ts_dt >= win_start).all()
    assert (ts_dt <= win_end).all()

    # All 4 fraud patterns and all 5 hard-negative types present
    patterns = set(labels_df["pattern"].unique())
    for expected_pat in (
        "ring",
        "mule_hub",
        "layering",
        "structuring",
        "hard_negative_merchant",
        "hard_negative_salary",
        "hard_negative_split",
        "hard_negative_family",
        "hard_negative_oneoff",
    ):
        assert expected_pat in patterns

    # Fraud rate around 3.5-7.0%
    fraud_rate = float(labels_df["is_fraud"].mean())
    assert 0.035 <= fraud_rate <= 0.075

    # Expected planted group counts
    fraud_groups = labels_df[labels_df["is_fraud"] == 1]
    assert fraud_groups[fraud_groups["pattern"] == "ring"]["group_id"].nunique() == int(config.DATAGEN_CONFIG["n_rings"])
    assert fraud_groups[fraud_groups["pattern"] == "mule_hub"]["group_id"].nunique() == int(config.DATAGEN_CONFIG["n_mule_hubs"])
    assert fraud_groups[fraud_groups["pattern"] == "layering"]["group_id"].nunique() == int(config.DATAGEN_CONFIG["n_layering_chains"])
    assert fraud_groups[fraud_groups["pattern"] == "structuring"]["group_id"].nunique() == int(config.DATAGEN_CONFIG["n_structuring"])

    # fraud_flows.csv written with valid txn_ids and group_ids
    flows_path = tmp_path / "fraud_flows.csv"
    assert flows_path.exists()
    flows_df = pd.read_csv(flows_path)
    assert set(["txn_id", "group_id"]).issubset(flows_df.columns)
    assert len(flows_df) > 0
    assert flows_df["txn_id"].isin(set(txns_df["txn_id"])).all()
    # Deliberate overlap: HUB_01 and CHAIN_01 share at least one account in transactions
    hub_txns = flows_df[flows_df["group_id"] == "HUB_01"]["txn_id"]
    chain_txns = flows_df[flows_df["group_id"] == "CHAIN_01"]["txn_id"]
    hub_accs = set(txns_df[txns_df["txn_id"].isin(hub_txns)]["dst"])
    chain_accs = set(txns_df[txns_df["txn_id"].isin(chain_txns)]["src"])
    assert len(hub_accs & chain_accs) >= 1


def test_datagen_determinism(tmp_path) -> None:
    """Same seed produces identical accounts, transactions, and labels."""
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    a1, t1, l1 = generate_dataset(seed=config.SEED, out_dir=d1)
    a2, t2, l2 = generate_dataset(seed=config.SEED, out_dir=d2)
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(l1, l2)
