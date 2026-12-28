"""Tests for scoring engine corroboration cap and legit dampeners (Spec Section 8)."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from src.detectors.base import Detection
from src.scoring import assign_band, score_accounts


def test_scoring_corroboration_cap_and_legit_dampeners() -> None:
    """Single non-strong detector is capped at 49; merchants with low pass-through are damped."""
    accounts_df = pd.DataFrame(
        [
            {"account_id": "ACC_SINGLE", "account_type": "individual"},
            {"account_id": "ACC_STRONG", "account_type": "individual"},
            {"account_id": "ACC_MERCH", "account_type": "merchant"},
            {"account_id": "ACC_PAYER1", "account_type": "individual"},
            {"account_id": "ACC_PAYER2", "account_type": "individual"},
        ]
    )
    txns_df = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-01T10:00:00", "src": "ACC_PAYER1", "dst": "ACC_MERCH", "amount": 5000.0, "channel": "UPI_P2M", "status": "success"},
            {"txn_id": "T2", "ts": "2026-12-01T11:00:00", "src": "ACC_PAYER2", "dst": "ACC_MERCH", "amount": 6000.0, "channel": "UPI_P2M", "status": "success"},
            {"txn_id": "T3", "ts": "2026-12-01T12:00:00", "src": "ACC_PAYER1", "dst": "ACC_SINGLE", "amount": 8000.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "T4", "ts": "2026-12-01T12:30:00", "src": "ACC_PAYER1", "dst": "ACC_STRONG", "amount": 15000.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "T5", "ts": "2026-12-01T12:40:00", "src": "ACC_STRONG", "dst": "ACC_PAYER2", "amount": 14500.0, "channel": "UPI_P2P", "status": "success"},
        ]
    )
    G_agg = nx.DiGraph()
    for acc in accounts_df["account_id"]:
        G_agg.add_node(acc, account_type=accounts_df.set_index("account_id").loc[acc, "account_type"])

    detections = [
        # Single weak-ish signal (< 0.90) on ACC_SINGLE -> must be capped <= 49 (Medium at most)
        Detection(detector="cycle", accounts=["ACC_SINGLE"], strength=0.80, group_id="G1"),
        # Very strong (>= 0.90) + second independent signal on ACC_STRONG -> allowed High (>= 70)
        Detection(detector="cycle", accounts=["ACC_STRONG"], strength=0.95, group_id="G2"),
        Detection(detector="passthrough", accounts=["ACC_STRONG"], strength=0.90, group_id="G3"),
        # Merchant with low pass-through gets damped even if touched by a detection
        Detection(detector="mule_hub", accounts=["ACC_MERCH"], strength=0.85, group_id="G4"),
    ]

    scores_df, _sig, _peer = score_accounts(G_agg, accounts_df, txns_df, detections)
    score_map = scores_df.set_index("account_id").to_dict("index")

    assert score_map["ACC_SINGLE"]["risk_score"] <= 49
    assert score_map["ACC_SINGLE"]["band"] != "High"
    assert score_map["ACC_STRONG"]["risk_score"] >= 70
    assert score_map["ACC_STRONG"]["band"] == "High"
    # Merchant damped by 40% from <=49 cap -> <=30 (Low)
    assert score_map["ACC_MERCH"]["risk_score"] <= 34
    assert score_map["ACC_MERCH"]["band"] == "Low"
    assert assign_band(0) == "Low"
    assert assign_band(35) == "Medium"
    assert assign_band(70) == "High"


def test_low_forward_oneoff_stays_low() -> None:
    """A large one-off transfer with zero onward forwarding must stay Low."""
    accounts_df = pd.DataFrame(
        [
            {"account_id": "ONEOFF_PAYER", "account_type": "individual"},
            {"account_id": "ONEOFF_PAYEE", "account_type": "individual"},
        ]
    )
    txns_df = pd.DataFrame(
        [
            {
                "txn_id": "T_BIG",
                "ts": "2026-12-05T14:00:00",
                "src": "ONEOFF_PAYER",
                "dst": "ONEOFF_PAYEE",
                "amount": 180000.0,
                "channel": "NEFT",
                "status": "success",
            }
        ]
    )
    G_agg = nx.DiGraph()
    G_agg.add_node("ONEOFF_PAYER", account_type="individual", in_amount=0.0, out_amount=180000.0, unique_in=0, unique_out=1)
    G_agg.add_node("ONEOFF_PAYEE", account_type="individual", in_amount=180000.0, out_amount=0.0, unique_in=1, unique_out=0)

    scores_df, _, _ = score_accounts(G_agg, accounts_df, txns_df, detections=[])
    smap = scores_df.set_index("account_id").to_dict("index")
    assert smap["ONEOFF_PAYER"]["band"] == "Low"
    assert smap["ONEOFF_PAYEE"]["band"] == "Low"
    assert smap["ONEOFF_PAYER"]["risk_score"] <= 24
    assert smap["ONEOFF_PAYEE"]["risk_score"] <= 24

