"""Tests for synthetic data generator invariants (Spec Section 4, 5.4)."""

from __future__ import annotations

import pandas as pd

import config
from src.datagen.generate import generate_dataset


def test_datagen_invariants(tmp_path) -> None:
    """Verify schemas, row counts, value bounds, and planted group sizes."""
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

