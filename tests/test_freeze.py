"""Tests for Freeze Priority & freeze simulation (SPEC_ADDENDUM.md Section A)."""

from __future__ import annotations

import pandas as pd

from src.freeze import simulate_freeze


def test_frozen_account_with_no_later_outflows() -> None:
    """Freezing after all transactions gives prevented_first_hop == 0."""
    txns_df = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-01T10:00:00", "src": "A", "dst": "B", "amount": 10000.0},
            {"txn_id": "T2", "ts": "2026-12-01T10:10:00", "src": "B", "dst": "C", "amount": 9500.0},
        ]
    )
    res = simulate_freeze("B", ["A", "B", "C"], txns_df, "2026-12-01T12:00:00")
    assert res["prevented_first_hop"] == 0.0
    assert res["downstream_exposure"] == 0.0


def test_four_hop_chain_freeze_at_hop2() -> None:
    """Hand-built 4-hop chain: freezing hop 2 yields exact first-hop and downstream bounds."""
    txns_df = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-01T10:00:00", "src": "H1", "dst": "H2", "amount": 10000.0},
            {"txn_id": "T2", "ts": "2026-12-01T10:10:00", "src": "H2", "dst": "H3", "amount": 9500.0},
            {"txn_id": "T3", "ts": "2026-12-01T10:20:00", "src": "H3", "dst": "H4", "amount": 9000.0},
            {"txn_id": "T4", "ts": "2026-12-01T10:30:00", "src": "H4", "dst": "H5", "amount": 8500.0},
        ]
    )
    res = simulate_freeze("H2", ["H1", "H2", "H3", "H4", "H5"], txns_df, "2026-12-01T10:05:00")
    assert res["prevented_first_hop"] == 9500.0
    assert res["downstream_exposure"] == 9500.0 + 9000.0 + 8500.0
    assert res["prevented_first_hop"] <= res["downstream_exposure"]

