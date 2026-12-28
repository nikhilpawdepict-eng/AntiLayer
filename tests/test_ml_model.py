"""Tests for inductive graph-feature ML classifier and zero-leakage guarantees."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.graph_build import build_graphs
from src.ml_model import (
    ML_FEATURE_NAMES,
    extract_graph_features,
    predict_ml_risk,
    train_hybrid_classifier,
)
from src.peers import compute_peer_baselines

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ml_model_has_no_labels_leakage() -> None:
    """ml_model.py must never reference 'labels' or data/labels.csv."""
    text = (REPO_ROOT / "src" / "ml_model.py").read_text(encoding="utf-8").lower()
    assert "labels" not in text


def test_ml_feature_extraction_and_prediction(tmp_path) -> None:
    """Inductive ML model extracts all graph features and scores accounts in [0, 1]."""
    accs = pd.DataFrame(
        [
            {"account_id": "M1", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "HDFC_SIM", "city": "Mumbai", "kyc_tier": "min", "avg_balance": 1000.0},
            {"account_id": "M2", "account_type": "new_individual", "created_date": "2026-12-01", "bank": "SBI_SIM", "city": "Mumbai", "kyc_tier": "min", "avg_balance": 1000.0},
            {"account_id": "N1", "account_type": "individual", "created_date": "2023-01-01", "bank": "ICICI_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 45000.0},
            {"account_id": "S1", "account_type": "merchant", "created_date": "2022-05-01", "bank": "AXIS_SIM", "city": "Pune", "kyc_tier": "full", "avg_balance": 120000.0},
        ]
    )
    txns = pd.DataFrame(
        [
            {"txn_id": "T1", "ts": "2026-12-10T10:00:00", "src": "N1", "dst": "M1", "amount": 25000.0, "channel": "UPI_P2P", "status": "success"},
            {"txn_id": "T2", "ts": "2026-12-10T10:10:00", "src": "M1", "dst": "M2", "amount": 24000.0, "channel": "IMPS", "status": "success"},
            {"txn_id": "T3", "ts": "2026-12-10T12:00:00", "src": "N1", "dst": "S1", "amount": 450.0, "channel": "UPI_P2M", "status": "success"},
        ]
    )
    _, G_agg, _ = build_graphs(accs, txns)
    peer_df, _ = compute_peer_baselines(accs, txns)

    feat_df = extract_graph_features(G_agg, accs, txns, peer_df)
    assert list(feat_df.columns) == ["account_id", *ML_FEATURE_NAMES]
    assert len(feat_df) == 4

    bundle = train_hybrid_classifier(train_seeds=(101,), cache_path=tmp_path / "ml.pkl")
    assert bundle["train_rows"] > 0
    assert (tmp_path / "ml.pkl").exists()

    preds = predict_ml_risk(G_agg, accs, txns, peer_df, model_bundle=bundle)
    assert list(preds["account_id"]) == ["M1", "M2", "N1", "S1"]
    assert preds["ml_prob"].between(0.0, 1.0).all()
    assert preds["ml_risk_score"].between(0, 100).all()
