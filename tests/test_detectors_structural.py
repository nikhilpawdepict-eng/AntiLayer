"""Handcrafted-graph unit tests for structural detectors (Spec Section 7.1, 7.4, 7.6)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

import config
from src.detectors.communities import detect as detect_communities
from src.detectors.cycles import detect as detect_cycles
from src.detectors.paths import detect as detect_paths
from src.graph_build import build_graphs


def _make_accounts(ids: list[str], acc_type: str = "individual", days_old: int = 10) -> pd.DataFrame:
    created = (datetime(2026, 12, 10) - timedelta(days=days_old)).date().isoformat()
    return pd.DataFrame(
        [
            {
                "account_id": aid,
                "account_type": acc_type,
                "created_date": created,
                "bank": "HDFC_SIM",
                "city": "Mumbai",
                "kyc_tier": "min",
                "avg_balance": 5000.0,
            }
            for aid in ids
        ]
    )


def test_known_3_cycle_fires_with_first_flag_ts() -> None:
    """A rapid 3-account ring with similar amounts fires cycle detection."""
    accs = _make_accounts(["C1", "C2", "C3"])
    t0 = datetime(2026, 12, 10, 10, 0, 0)
    rows = []
    amt = 40000.0
    for lap in range(2):
        for hop in range(3):
            t0 += timedelta(minutes=30)
            amt = round(amt * 0.97, 2)
            rows.append(
                {
                    "txn_id": f"T{len(rows) + 1}",
                    "ts": t0.isoformat(),
                    "src": f"C{hop + 1}",
                    "dst": f"C{((hop + 1) % 3) + 1}",
                    "amount": amt,
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )
    txns = pd.DataFrame(rows)
    G_multi, G_agg, _ = build_graphs(accs, txns)
    dets = detect_cycles(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    assert len(dets) == 1
    assert set(dets[0].accounts) == {"C1", "C2", "C3"}
    assert dets[0].evidence["laps"] == 2
    assert dets[0].evidence["first_flag_ts"] != ""


def test_bill_splitting_small_cycle_does_not_fire() -> None:
    """A small-amount bill-splitting cycle spread across days must NOT fire."""
    accs = _make_accounts(["B1", "B2", "B3"])
    t0 = datetime(2026, 12, 1, 12, 0, 0)
    txns = pd.DataFrame(
        [
            {"txn_id": "S1", "ts": t0.isoformat(), "src": "B1", "dst": "B2", "amount": 450.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "S2", "ts": (t0 + timedelta(days=3)).isoformat(), "src": "B2", "dst": "B3", "amount": 420.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "S3", "ts": (t0 + timedelta(days=6)).isoformat(), "src": "B3", "dst": "B1", "amount": 400.0, "channel": "UPI_P2P", "status": "success"},
        ]
    )
    G_multi, G_agg, _ = build_graphs(accs, txns)
    dets = detect_cycles(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    assert dets == []


def test_known_5_hop_chain_fires() -> None:
    """A 5-hop rapid forwarding chain with high retention fires layering_path."""
    nodes = [f"L{i}" for i in range(6)]
    accs = _make_accounts(nodes)
    t0 = datetime(2026, 12, 12, 9, 0, 0)
    amt = 100000.0
    rows = []
    for i in range(5):
        t0 += timedelta(minutes=10)
        amt = round(amt * 0.95, 2)
        rows.append(
            {
                "txn_id": f"P{i + 1}",
                "ts": t0.isoformat(),
                "src": nodes[i],
                "dst": nodes[i + 1],
                "amount": amt,
                "channel": "IMPS",
                "status": "success",
            }
        )
    txns = pd.DataFrame(rows)
    G_multi, G_agg, _ = build_graphs(accs, txns)
    dets = detect_paths(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    assert len(dets) == 1
    assert dets[0].accounts == nodes
    assert dets[0].evidence["hops"] == 5
    assert dets[0].evidence["first_flag_ts"] == rows[3]["ts"]


def test_giant_component_ignored_by_communities() -> None:
    """A dense component > comm_max_size (60) must be ignored by Louvain community detector."""
    giant_nodes = [f"G{i}" for i in range(65)]
    accs = _make_accounts(giant_nodes, acc_type="individual", days_old=400)
    t0 = datetime(2026, 12, 5, 11, 0, 0)
    rows = []
    # Complete-like 65-node dense component so Louvain assigns one community > 60
    for i in range(len(giant_nodes)):
        for j in range(i + 1, len(giant_nodes)):
            rows.append(
                {
                    "txn_id": f"GC_{i}_{j}",
                    "ts": (t0 + timedelta(minutes=i)).isoformat(),
                    "src": giant_nodes[i],
                    "dst": giant_nodes[j],
                    "amount": 5000.0,
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )
    txns = pd.DataFrame(rows)
    G_multi, G_agg, _ = build_graphs(accs, txns)
    dets = detect_communities(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    assert all(len(d.accounts) <= int(config.THRESHOLDS["comm_max_size"]) for d in dets)
    assert dets == []
