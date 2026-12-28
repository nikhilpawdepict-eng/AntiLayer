"""Unit tests for MuleHunter-style device_footprint detector and Live Transfer Check."""

from __future__ import annotations

import pandas as pd

import config
from src.detectors.device_footprint import detect as detect_device_footprint
from src.graph_build import build_graphs
from src.live_check import evaluate_live_transfer
from src.peers import compute_peer_baselines
from src.scoring import score_accounts


def test_device_footprint_catches_mule_syndicate_and_spares_family() -> None:
    """Shared operator device with high pass-through fires; low-forwarding family pair does not."""
    accs = pd.DataFrame(
        [
            {"account_id": "M1", "account_type": "individual", "created_date": "2025-01-01", "bank": "HDFC_SIM", "city": "Mumbai", "kyc_tier": "full", "avg_balance": 5000.0},
            {"account_id": "M2", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "SBI_SIM", "city": "Mumbai", "kyc_tier": "min", "avg_balance": 1000.0},
            {"account_id": "M3", "account_type": "individual", "created_date": "2025-03-01", "bank": "AXIS_SIM", "city": "Mumbai", "kyc_tier": "full", "avg_balance": 3000.0},
            {"account_id": "F1", "account_type": "individual", "created_date": "2023-01-01", "bank": "ICICI_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 45000.0},
            {"account_id": "F2", "account_type": "individual", "created_date": "2023-01-01", "bank": "ICICI_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 42000.0},
            {"account_id": "EXT", "account_type": "individual", "created_date": "2022-01-01", "bank": "KOTAK_SIM", "city": "Delhi", "kyc_tier": "full", "avg_balance": 90000.0},
        ]
    )
    txns = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-10T10:00:00", "src": "EXT", "dst": "M1", "amount": 40000.0, "channel": "IMPS", "status": "success"},
            {"txn_id": "T2", "ts": "2026-12-10T10:12:00", "src": "M1", "dst": "M2", "amount": 38500.0, "channel": "IMPS", "status": "success"},
            {"txn_id": "T3", "ts": "2026-12-10T10:22:00", "src": "M2", "dst": "M3", "amount": 37000.0, "channel": "IMPS", "status": "success"},
            {"txn_id": "T4", "ts": "2026-12-10T10:35:00", "src": "M3", "dst": "EXT", "amount": 35500.0, "channel": "IMPS", "status": "success"},
            # Family pair shares tablet but only sends one steady allowance (no onward forwarding)
            {"txn_id": "T5", "ts": "2026-12-08T11:00:00", "src": "F1", "dst": "F2", "amount": 10000.0, "channel": "UPI_P2P", "status": "success"},
        ]
    )
    devices_df = pd.DataFrame(
        [
            {"account_id": "M1", "device_id": "DEV_OP_99", "ip_subnet": "103.99.5.0/24", "device_os": "Android"},
            {"account_id": "M2", "device_id": "DEV_OP_99", "ip_subnet": "103.99.5.0/24", "device_os": "Android"},
            {"account_id": "M3", "device_id": "DEV_OP_99", "ip_subnet": "103.99.5.0/24", "device_os": "Android"},
            {"account_id": "F1", "device_id": "DEV_FAM_01", "ip_subnet": "192.168.1.0/24", "device_os": "Android"},
            {"account_id": "F2", "device_id": "DEV_FAM_01", "ip_subnet": "192.168.1.0/24", "device_os": "Android"},
            {"account_id": "EXT", "device_id": "DEV_EXT", "ip_subnet": "103.72.10.0/24", "device_os": "iOS"},
        ]
    )
    G_multi, G_agg, _ = build_graphs(accs, txns)
    params = dict(config.THRESHOLDS)
    params["devices_df"] = devices_df

    dets = detect_device_footprint(G_multi, G_agg, accs, txns, params)
    assert len(dets) == 1
    assert set(dets[0].accounts) == {"M1", "M2", "M3"}
    assert dets[0].evidence["device_id"] == "DEV_OP_99"


def test_live_transfer_check_blocks_mule_and_allows_merchant() -> None:
    """Live pre-settlement guard blocks shared-device rapid mule transfer and allows low-forward merchant."""
    accs = pd.DataFrame(
        [
            {"account_id": "PAYER", "account_type": "individual", "created_date": "2024-01-01", "bank": "HDFC_SIM", "city": "Mumbai", "kyc_tier": "full", "avg_balance": 50000.0},
            {"account_id": "MULE_DST", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "SBI_SIM", "city": "Mumbai", "kyc_tier": "min", "avg_balance": 1200.0},
            {"account_id": "SHOP_DST", "account_type": "merchant", "created_date": "2022-01-01", "bank": "AXIS_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 150000.0},
        ]
    )
    txns = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-10T09:00:00", "src": "PAYER", "dst": "MULE_DST", "amount": 48000.0, "channel": "IMPS", "status": "success"},
            {"txn_id": "T2", "ts": "2026-12-10T09:10:00", "src": "MULE_DST", "dst": "PAYER", "amount": 46000.0, "channel": "IMPS", "status": "success"},
            {"txn_id": "T3", "ts": "2026-12-10T09:20:00", "src": "PAYER", "dst": "MULE_DST", "amount": 47500.0, "channel": "IMPS", "status": "success"},
            {"txn_id": "T4", "ts": "2026-12-10T11:00:00", "src": "PAYER", "dst": "SHOP_DST", "amount": 850.0, "channel": "UPI_P2M", "status": "success"},
        ]
    )
    devices_df = pd.DataFrame(
        [
            {"account_id": "PAYER", "device_id": "DEV_SHARED", "ip_subnet": "103.99.1.0/24", "device_os": "Android"},
            {"account_id": "MULE_DST", "device_id": "DEV_SHARED", "ip_subnet": "103.99.1.0/24", "device_os": "Android"},
            {"account_id": "SHOP_DST", "device_id": "DEV_POS_1", "ip_subnet": "103.114.8.0/24", "device_os": "POS_Terminal"},
        ]
    )
    _, G_agg, _ = build_graphs(accs, txns)
    peer_df, _ = compute_peer_baselines(accs, txns)
    scores_df, _, _ = score_accounts(G_agg, accs, txns, detections=[])
    scores_df["stoppable_value"] = 0.0
    scores_df["case_id"] = ""

    blocked = evaluate_live_transfer(
        src="PAYER",
        dst="MULE_DST",
        amount=48500.0,
        channel="IMPS",
        scores_df=scores_df,
        accounts_df=accs,
        txns_df=txns,
        peer_df=peer_df,
        G_agg=G_agg,
        devices_df=devices_df,
    )
    assert blocked["decision"] == "BLOCK & ESCALATE"
    assert blocked["transfer_risk_score"] >= 70
    assert blocked["device_match"]["shared_device"] is True

    allowed = evaluate_live_transfer(
        src="PAYER",
        dst="SHOP_DST",
        amount=1200.0,
        channel="UPI_P2M",
        scores_df=scores_df,
        accounts_df=accs,
        txns_df=txns,
        peer_df=peer_df,
        G_agg=G_agg,
        devices_df=devices_df,
    )
    assert allowed["decision"] == "ALLOW"
    assert allowed["transfer_risk_score"] < 40
