"""Unit tests for evaluation metrics, ablation, and fraud_flows stoppable curve."""

from __future__ import annotations

import pandas as pd

import config
from src.detectors.base import Detection
from src.evaluate import evaluate_predictions
from src.graph_build import build_graphs
from src.scoring import score_accounts


def test_evaluate_predictions_with_fraud_flows_and_ablation(tmp_path) -> None:
    """Verify evaluation outputs PR curve, ablation drops, and fraud_flows totals."""
    accs = pd.DataFrame(
        [
            {"account_id": "F1", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "HDFC_SIM", "city": "Mumbai", "kyc_tier": "min", "avg_balance": 1000.0},
            {"account_id": "F2", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "SBI_SIM", "city": "Mumbai", "kyc_tier": "min", "avg_balance": 1000.0},
            {"account_id": "F3", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "AXIS_SIM", "city": "Mumbai", "kyc_tier": "min", "avg_balance": 1000.0},
            {"account_id": "L1", "account_type": "individual", "created_date": "2024-01-01", "bank": "ICICI_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 20000.0},
        ]
    )
    txns = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-10T10:00:00", "src": "F1", "dst": "F2", "amount": 20000.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "T2", "ts": "2026-12-10T10:15:00", "src": "F2", "dst": "F3", "amount": 19000.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "T3", "ts": "2026-12-10T10:30:00", "src": "F3", "dst": "F1", "amount": 18000.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "T4", "ts": "2026-12-09T10:00:00", "src": "L1", "dst": "F1", "amount": 500.0, "channel": "UPI_P2P", "status": "success"},
        ]
    )
    labels_path = tmp_path / "labels.csv"
    pd.DataFrame(
        [
            {"account_id": "F1", "is_fraud": 1, "pattern": "ring", "group_id": "RING_T"},
            {"account_id": "F2", "is_fraud": 1, "pattern": "ring", "group_id": "RING_T"},
            {"account_id": "F3", "is_fraud": 1, "pattern": "ring", "group_id": "RING_T"},
            {"account_id": "L1", "is_fraud": 0, "pattern": "normal", "group_id": ""},
        ]
    ).to_csv(labels_path, index=False)

    flows_path = tmp_path / "fraud_flows.csv"
    pd.DataFrame(
        [
            {"txn_id": "T1", "group_id": "RING_T", "pattern": "ring", "amount": 20000.0},
            {"txn_id": "T2", "group_id": "RING_T", "pattern": "ring", "amount": 19000.0},
            {"txn_id": "T3", "group_id": "RING_T", "pattern": "ring", "amount": 18000.0},
        ]
    ).to_csv(flows_path, index=False)

    _, G_agg, _ = build_graphs(accs, txns)
    dets = [
        Detection(
            detector="cycle",
            accounts=["F1", "F2", "F3"],
            strength=0.92,
            group_id="cycle_0001",
            evidence={"cycle_length": 3, "laps": 1, "total_value": 57000.0},
            txn_ids=["T1", "T2", "T3"],
        )
    ]
    scores_df, signals_df, _ = score_accounts(G_agg, accs, txns, dets, params=config.THRESHOLDS)
    metrics = evaluate_predictions(
        scores_df,
        txns,
        dets,
        labels_path=labels_path,
        fraud_flows_path=flows_path,
        G_agg=G_agg,
        accounts_df=accs,
        signals_df=signals_df,
    )

    assert metrics["total_true_fraud_flow_value"] == 57000.0
    assert len(metrics["stoppable_as_of_curve"]) == 5
    assert "true_fraud_remaining_flow" in metrics["stoppable_as_of_curve"][0]
    assert len(metrics["ablation"]) == 7
    cycle_row = next(r for r in metrics["ablation"] if r["disabled_signal"] == "cycle")
    assert "f1_drop_high" in cycle_row
    assert cycle_row["f1_drop_med_plus"] > 0.0
    assert "ml_comparison" in metrics and "hybrid_med_plus" in metrics["ml_comparison"]
