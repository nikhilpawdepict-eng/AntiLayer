"""Tests for synthetic data generator invariants (Spec Section 4, 5.4)."""

from __future__ import annotations

import pandas as pd

import config
from src.datagen.generate import generate_dataset


def test_datagen_invariants(tmp_path) -> None:
    """Verify schemas, row counts, domains, referential integrity, and group sizes."""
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

    assert 180 <= len(accounts_df) <= 220
    assert 2500 <= len(txns_df) <= 3500
    assert len(labels_df) == len(accounts_df)

    # Categorical domain & referential integrity
    valid_ids = set(accounts_df["account_id"])
    assert set(labels_df["account_id"]) == valid_ids
    assert set(accounts_df["account_type"]).issubset(set(config.ACCOUNT_TYPES))
    assert set(txns_df["channel"]).issubset(set(config.CHANNELS))
    assert (txns_df["status"] == "success").all()
    assert set(txns_df["src"]).issubset(valid_ids)
    assert set(txns_df["dst"]).issubset(valid_ids)

    # Transaction invariants
    assert (txns_df["amount"] > 0).all()
    assert (txns_df["src"] != txns_df["dst"]).all()
    assert txns_df["txn_id"].is_unique

    win_start = pd.Timestamp(str(config.DATAGEN_CONFIG["window_start_iso"]))
    win_end = win_start + pd.Timedelta(days=int(config.DATAGEN_CONFIG["window_days"]))
    ts_dt = pd.to_datetime(txns_df["ts"])
    assert (ts_dt >= win_start).all()
    assert (ts_dt <= win_end).all()

    # Expected planted groups and hard negatives
    group_counts = labels_df[labels_df["group_id"] != ""].groupby("group_id").size().to_dict()
    assert group_counts["RING_01"] == int(config.DATAGEN_CONFIG["ring_size"])
    assert group_counts["HUB_01"] == 1 + int(config.DATAGEN_CONFIG["mule_hub_collectors"])
    assert group_counts["CHAIN_01"] == int(config.DATAGEN_CONFIG["layering_chain_length"])
    assert group_counts["HN_MERCH_01"] == 1
    assert group_counts["HN_SAL_01"] == 1
    assert (labels_df[labels_df["pattern"].str.startswith("hard_negative")]["is_fraud"] == 0).all()


def test_datagen_deterministic_for_same_seed(tmp_path) -> None:
    """Running generate_dataset twice with the same seed yields identical CSVs."""
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    a1, t1, l1 = generate_dataset(seed=config.SEED, out_dir=d1)
    a2, t2, l2 = generate_dataset(seed=config.SEED, out_dir=d2)
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(l1, l2)
