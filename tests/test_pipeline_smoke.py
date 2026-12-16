"""End-to-end smoke test on synthetic dataset with real detectors (Spec Section 11)."""

from __future__ import annotations

import json

import pandas as pd

import config
from src.datagen.generate import generate_dataset
from src.pipeline import SCORES_COLUMNS, run_pipeline


def test_pipeline_smoke(tmp_path, monkeypatch) -> None:
    """Generate dataset, run full pipeline, and verify schemas, fraud flags, and guards."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    # Use compact counts in unit test for fast CI runtime while exercising all 4 typologies
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_accounts", 220)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "target_txns", 3500)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_rings", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_mule_hubs", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_layering_chains", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_structuring", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_busy_merchants", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_salary_employers", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "salary_employees_per_employer", 12)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_merchants", 12)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_landlords", 5)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_bill_split_groups", 2)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_family_groups", 2)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_large_oneoff", 2)

    _acc_df, _txns_df, labels_df = generate_dataset(seed=config.SEED, out_dir=data_dir)
    summary = run_pipeline(data_dir=data_dir, outputs_dir=out_dir)

    assert summary["accounts"] == len(labels_df)
    assert summary["detections"] >= 4
    assert summary["total_stoppable_value"] > 0

    scores_path = out_dir / "scores.csv"
    detections_path = out_dir / "detections.json"
    metrics_path = out_dir / "metrics.json"

    assert scores_path.exists()
    assert detections_path.exists()
    assert metrics_path.exists()

    scores_df = pd.read_csv(scores_path, keep_default_na=False)
    assert list(scores_df.columns) == SCORES_COLUMNS
    assert len(scores_df) == len(labels_df)
    assert set(scores_df["band"].unique()).issubset({"Low", "Medium", "High"})
    assert (scores_df["risk_score"].between(0, 100)).all()
    assert (scores_df["explanation_suspicious"].str.len() > 0).all()
    assert (scores_df["explanation_innocent"].str.len() > 0).all()

    # Verify planted fraud is flagged (Medium/High) while merchant & salary hard negatives stay Low
    merged = scores_df.merge(labels_df, on="account_id")
    fraud_rows = merged[merged["is_fraud"] == 1]
    assert fraud_rows["band"].isin(["Medium", "High"]).mean() >= 0.85
    guarded_hn = merged[merged["pattern"].isin(["hard_negative_merchant", "hard_negative_salary"])]
    assert (guarded_hn["band"] == "Low").all()

    detections = json.loads(detections_path.read_text(encoding="utf-8"))
    assert isinstance(detections, list) and len(detections) >= 4

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "account_level_med_plus" in metrics
    assert "hard_negative_fp" in metrics
    assert "ablation" in metrics and len(metrics["ablation"]) >= 5
    assert metrics["total_true_fraud_flow_value"] > 0
