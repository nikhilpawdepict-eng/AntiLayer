"""Tests for Freeze Priority & freeze simulation (SPEC_ADDENDUM.md Section A)."""

from __future__ import annotations

import pandas as pd

from src.detectors.base import Detection
from src.freeze import compute_freeze_metrics, retained_estimate, simulate_freeze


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


def test_retained_estimate_and_stoppable_value_band_gating() -> None:
    """Only Medium/High accounts have stoppable_value > 0; Low accounts get 0."""
    txns_df = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-01T10:00:00", "src": "S1", "dst": "M1", "amount": 20000.0},
            {"txn_id": "T2", "ts": "2026-12-01T12:00:00", "src": "M1", "dst": "M2", "amount": 5000.0},
            {"txn_id": "T3", "ts": "2026-12-01T13:00:00", "src": "S1", "dst": "L1", "amount": 12000.0},
        ]
    )
    assert retained_estimate("M1", txns_df, as_of="2026-12-01T15:00:00", retention_window_hours=24) == 15000.0

    scores_df = pd.DataFrame(
        [
            {"account_id": "M1", "risk_score": 80, "band": "High"},
            {"account_id": "L1", "risk_score": 20, "band": "Low"},
        ]
    )
    det = Detection(detector="mule_hub", accounts=["M1"], strength=0.9, group_id="HUB_T")
    out_scores, cases_df = compute_freeze_metrics(scores_df, txns_df, [det], as_of="2026-12-01T15:00:00")
    by_id = out_scores.set_index("account_id").to_dict("index")

    assert by_id["M1"]["stoppable_value"] == 15000.0
    assert by_id["M1"]["freeze_priority"] == 12000.0  # 0.80 * 15000
    assert by_id["L1"]["retained_estimate"] == 12000.0
    assert by_id["L1"]["stoppable_value"] == 0.0
    assert cases_df.iloc[0]["case_stoppable_value"] == 15000.0
