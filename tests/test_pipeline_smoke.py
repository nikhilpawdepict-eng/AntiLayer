"""End-to-end smoke test on tiny synthetic dataset (Spec Section 11)."""

from __future__ import annotations

import json

import pandas as pd

import config
from src.datagen.generate import generate_dataset
from src.pipeline import SCORES_COLUMNS, run_pipeline


def test_pipeline_smoke(tmp_path, monkeypatch) -> None:
    """Generate tiny dataset, run pipeline, and verify schemas, fraud flags, and hard negatives."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    _acc_df, _txns_df, labels_df = generate_dataset(seed=config.SEED, out_dir=data_dir)
    monkeypatch.setattr("src.datagen.stub_helper.STUB_MANIFEST_PATH", data_dir / ".planted_stub.json")

    summary = run_pipeline(data_dir=data_dir, outputs_dir=out_dir)

    assert summary["accounts"] == 200
    assert summary["detections"] >= 3
    assert summary["total_stoppable_value"] > 0

    scores_path = out_dir / "scores.csv"
    detections_path = out_dir / "detections.json"
    metrics_path = out_dir / "metrics.json"

    assert scores_path.exists()
    assert detections_path.exists()
    assert metrics_path.exists()

    scores_df = pd.read_csv(scores_path, keep_default_na=False)
    assert list(scores_df.columns) == SCORES_COLUMNS
    assert len(scores_df) == 200
    assert set(scores_df["band"].unique()).issubset({"Low", "Medium", "High"})
    assert (scores_df["risk_score"].between(0, 100)).all()
    assert (scores_df["explanation_suspicious"].str.len() > 0).all()
    assert (scores_df["explanation_innocent"].str.len() > 0).all()

    # Verify planted fraud is flagged (Medium/High) while hard negatives remain Low
    merged = scores_df.merge(labels_df, on="account_id")
    fraud_rows = merged[merged["is_fraud"] == 1]
    assert fraud_rows["band"].isin(["Medium", "High"]).all()
    hn_rows = merged[merged["pattern"].str.startswith("hard_negative")]
    assert (hn_rows["band"] == "Low").all()

    detections = json.loads(detections_path.read_text(encoding="utf-8"))
    assert isinstance(detections, list) and len(detections) >= 3

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "account_level_med_plus" in metrics
    assert "hard_negative_fp" in metrics
