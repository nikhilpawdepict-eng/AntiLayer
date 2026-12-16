"""Handcrafted-graph unit tests for behavioural detectors (Spec Section 7.2, 7.3, 7.5, 7.7)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

import config
from src.detectors.fan import detect as detect_fan
from src.detectors.passthrough import detect as detect_passthrough
from src.detectors.structuring import detect as detect_structuring
from src.graph_build import build_graphs
from src.scoring import score_accounts


def test_busy_merchant_400_payers_not_high() -> None:
    """A busy merchant with 400 unique payers and low forward ratio must NOT score High."""
    payers = [f"P{i:03d}" for i in range(400)]
    acc_rows = [
        {
            "account_id": "MERCH_BUSY",
            "account_type": "merchant",
            "created_date": "2023-01-01",
            "bank": "HDFC_SIM",
            "city": "Mumbai",
            "kyc_tier": "full",
            "avg_balance": 300000.0,
        },
        {
            "account_id": "SUPPLIER",
            "account_type": "merchant",
            "created_date": "2023-01-01",
            "bank": "SBI_SIM",
            "city": "Mumbai",
            "kyc_tier": "full",
            "avg_balance": 150000.0,
        },
    ] + [
        {
            "account_id": p,
            "account_type": "individual",
            "created_date": "2024-01-01",
            "bank": "ICICI_SIM",
            "city": "Pune",
            "kyc_tier": "full",
            "avg_balance": 20000.0,
        }
        for p in payers
    ]
    accs = pd.DataFrame(acc_rows)

    t0 = datetime(2026, 12, 10, 10, 0, 0)
    txn_rows = [
        {
            "txn_id": f"M{i}",
            "ts": (t0 + timedelta(minutes=i * 2)).isoformat(),
            "src": p,
            "dst": "MERCH_BUSY",
            "amount": float(150 + (i % 7) * 80),
            "channel": "UPI_P2M",
            "status": "success",
        }
        for i, p in enumerate(payers)
    ]
    # Single small supplier payout (~10% of inflow)
    txn_rows.append(
        {
            "txn_id": "M_SUP",
            "ts": (t0 + timedelta(days=2)).isoformat(),
            "src": "MERCH_BUSY",
            "dst": "SUPPLIER",
            "amount": 12000.0,
            "channel": "NEFT",
            "status": "success",
        }
    )
    txns = pd.DataFrame(txn_rows)
    G_multi, G_agg, _ = build_graphs(accs, txns)

    fan_dets = detect_fan(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    scores_df, _sig, _peer = score_accounts(G_agg, accs, txns, fan_dets)
    merch_row = scores_df.set_index("account_id").loc["MERCH_BUSY"]
    assert merch_row["band"] != "High"
    assert merch_row["risk_score"] < 35


def test_salary_account_does_not_fire_fan_out() -> None:
    """A salary employer paying regular equal-ish salaries must NOT fire fan-out."""
    employees = [f"EMP{i:02d}" for i in range(25)]
    accs = pd.DataFrame(
        [
            {
                "account_id": "EMPLOYER_1",
                "account_type": "salary_employer",
                "created_date": "2022-01-01",
                "bank": "HDFC_SIM",
                "city": "Bengaluru",
                "kyc_tier": "full",
                "avg_balance": 2000000.0,
            }
        ]
        + [
            {
                "account_id": e,
                "account_type": "salary_employee",
                "created_date": "2023-06-01",
                "bank": "AXIS_SIM",
                "city": "Bengaluru",
                "kyc_tier": "full",
                "avg_balance": 45000.0,
            }
            for e in employees
        ]
    )
    t0 = datetime(2026, 12, 1, 10, 0, 0)
    txns = pd.DataFrame(
        [
            {
                "txn_id": f"SAL{i}",
                "ts": (t0 + timedelta(seconds=i * 15)).isoformat(),
                "src": "EMPLOYER_1",
                "dst": emp,
                "amount": 48000.0 + (i % 3) * 500.0,
                "channel": "NEFT",
                "status": "success",
            }
            for i, emp in enumerate(employees)
        ]
    )
    G_multi, G_agg, _ = build_graphs(accs, txns)
    fan_dets = detect_fan(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    struct_dets = detect_structuring(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    assert fan_dets == []
    assert struct_dets == []


def test_individual_fast_passthrough_fires() -> None:
    """An individual receiving inflows and forwarding >= 85% within 60 min fires passthrough."""
    accs = pd.DataFrame(
        [
            {"account_id": "S1", "account_type": "individual", "created_date": "2024-01-01", "bank": "SBI_SIM", "city": "Delhi", "kyc_tier": "full", "avg_balance": 20000.0},
            {"account_id": "MULE_FAST", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "YES_SIM", "city": "Delhi", "kyc_tier": "min", "avg_balance": 1000.0},
            {"account_id": "COLL", "account_type": "individual", "created_date": "2024-01-01", "bank": "KOTAK_SIM", "city": "Delhi", "kyc_tier": "full", "avg_balance": 30000.0},
        ]
    )
    t0 = datetime(2026, 12, 10, 14, 0, 0)
    rows = []
    for i in range(4):
        tin = t0 + timedelta(hours=i * 2)
        tout = tin + timedelta(minutes=12)
        rows.append({"txn_id": f"IN{i}", "ts": tin.isoformat(), "src": "S1", "dst": "MULE_FAST", "amount": 8000.0, "channel": "UPI_P2P", "status": "success"})
        rows.append({"txn_id": f"OUT{i}", "ts": tout.isoformat(), "src": "MULE_FAST", "dst": "COLL", "amount": 7600.0, "channel": "IMPS", "status": "success"})
    txns = pd.DataFrame(rows)
    G_multi, G_agg, _ = build_graphs(accs, txns)

    dets = detect_passthrough(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    assert len(dets) == 1
    assert dets[0].accounts == ["MULE_FAST"]
    assert dets[0].evidence["pass_ratio"] >= 0.85
    assert dets[0].evidence["first_flag_ts"] != ""


def test_structuring_burst_with_consolidation_fires() -> None:
    """Repeated near-threshold transfers in [45k, 50k) within 48h fire structuring."""
    accs = pd.DataFrame(
        [{"account_id": "SRC", "account_type": "individual", "created_date": "2025-01-01", "bank": "HDFC_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 50000.0}]
        + [{"account_id": f"R{i}", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "SBI_SIM", "city": "Pune", "kyc_tier": "min", "avg_balance": 2000.0} for i in range(4)]
        + [{"account_id": "CONS", "account_type": "individual", "created_date": "2025-01-01", "bank": "AXIS_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 90000.0}]
    )
    t0 = datetime(2026, 12, 8, 9, 0, 0)
    rows = []
    for k in range(8):
        rows.append(
            {
                "txn_id": f"ST{k}",
                "ts": (t0 + timedelta(hours=k * 2)).isoformat(),
                "src": "SRC",
                "dst": f"R{k % 4}",
                "amount": 48500.0 - k * 50.0,
                "channel": "IMPS",
                "status": "success",
            }
        )
    for r in range(4):
        rows.append(
            {
                "txn_id": f"CN{r}",
                "ts": (t0 + timedelta(hours=18 + r)).isoformat(),
                "src": f"R{r}",
                "dst": "CONS",
                "amount": 92000.0,
                "channel": "IMPS",
                "status": "success",
            }
        )
    txns = pd.DataFrame(rows)
    G_multi, G_agg, _ = build_graphs(accs, txns)

    dets = detect_structuring(G_multi, G_agg, accs, txns, config.THRESHOLDS)
    assert len(dets) == 1
    assert "SRC" in dets[0].accounts
    assert "CONS" in dets[0].accounts
    assert dets[0].evidence["first_flag_ts"] != ""
