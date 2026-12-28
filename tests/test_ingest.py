"""Tests for custom CSV upload normalisation and live pattern injection."""

from __future__ import annotations

import pandas as pd

from src.datagen.generate import generate_dataset
from src.ingest import (
    ingest_custom_dataset,
    inject_live_pattern,
    normalize_or_infer_accounts,
    normalize_uploaded_transactions,
)


def test_custom_csv_ingestion_with_alias_columns(tmp_path) -> None:
    """Uploaded CSVs with sender/receiver/amt aliases normalise and run end-to-end."""
    raw_txns = pd.DataFrame(
        [
            {"sender": "U1", "receiver": "U2", "amt": 42000.0},
            {"sender": "U2", "receiver": "U3", "amt": 41000.0},
            {"sender": "U3", "receiver": "U1", "amt": 39800.0},
            {"sender": "U1", "receiver": "U2", "amt": 41500.0},
            {"sender": "U2", "receiver": "U3", "amt": 40500.0},
            {"sender": "U3", "receiver": "U1", "amt": 39200.0},
            {"sender": "U4", "receiver": "U5", "amt": 650.0},
        ]
    )
    norm_t = normalize_uploaded_transactions(raw_txns)
    assert list(norm_t.columns) == ["txn_id", "ts", "src", "dst", "amount", "channel", "status"]
    assert len(norm_t) == 7

    accs = normalize_or_infer_accounts(norm_t)
    assert set(accs["account_id"]) == {"U1", "U2", "U3", "U4", "U5"}

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    summary = ingest_custom_dataset(raw_txns, data_dir=data_dir, outputs_dir=out_dir)
    assert summary["accounts"] == 5
    assert summary["detections"] >= 1
    assert (out_dir / "scores.csv").exists()
    assert not (data_dir / "labels.csv").exists()


def test_live_pattern_injection_detects_new_ring(tmp_path, monkeypatch) -> None:
    """Injecting a live 4-account mule ring flags all 4 new accounts."""
    import config

    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_accounts", 140)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "target_txns", 1200)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_rings", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_mule_hubs", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_layering_chains", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_structuring", 0)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_busy_merchants", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_salary_employers", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "salary_employees_per_employer", 8)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_merchants", 8)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_landlords", 3)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_bill_split_groups", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_family_groups", 1)
    monkeypatch.setitem(config.DATAGEN_CONFIG, "n_large_oneoff", 1)

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    generate_dataset(seed=42, out_dir=data_dir)

    res = inject_live_pattern(
        pattern_type="Mule Ring (4 Accounts + Shared Device)",
        amount=45000.0,
        data_dir=data_dir,
        outputs_dir=out_dir,
    )
    assert res["injected_txns"] == 12
    assert len(res["injected_accounts"]) == 4

    scores = pd.read_csv(out_dir / "scores.csv")
    inj_scores = scores[scores["account_id"].isin(res["injected_accounts"])]
    assert (inj_scores["band"].isin(["Medium", "High"])).all()
