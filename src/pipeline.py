"""End-to-end AntiLayer pipeline (Spec Section 3, 11).

Usage:
    python -m src.pipeline

Loads ``data/accounts.csv`` and ``data/transactions.csv``, builds graphs, runs all
registered detectors, computes peer-aware scores, explanations, freeze priority
estimates, and evaluation metrics, and writes all artifacts to ``outputs/``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import config
from src.detectors.base import Detection, run_all_detectors
from src.evaluate import evaluate_predictions, save_metrics
from src.freeze import compute_freeze_metrics
from src.graph_build import build_graphs, load_csvs, save_graph_cache
from src.scoring import score_accounts

logger = logging.getLogger(__name__)

SCORES_COLUMNS: list[str] = [
    "account_id",
    "risk_score",
    "band",
    "top_signals",
    "explanation",
    "explanation_suspicious",
    "explanation_innocent",
    "community_id",
    "ring_ids",
    "chain_ids",
    "retained_estimate",
    "stoppable_value",
    "freeze_priority",
    "case_id",
]


def run_pipeline(
    data_dir: Path | str = config.DATA_DIR,
    outputs_dir: Path | str = config.OUTPUTS_DIR,
    params: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run graph build -> detectors -> scoring -> freeze -> evaluation."""
    data_path = Path(data_dir)
    out_path = Path(outputs_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = dict(params or config.THRESHOLDS)
    cfg.setdefault("devices_path", data_path / "devices.csv")
    w = weights or config.WEIGHTS

    accounts_df, txns_df = load_csvs(data_path)
    G_multi, G_agg, G_und = build_graphs(accounts_df, txns_df)
    save_graph_cache((G_multi, G_agg, G_und), out_path / "graphs.pkl")

    detections: list[Detection] = run_all_detectors(G_multi, G_agg, accounts_df, txns_df, cfg)
    (out_path / "detections.json").write_text(
        json.dumps([d.to_dict() for d in detections], indent=2),
        encoding="utf-8",
    )

    scores_df, signals_df, peer_df = score_accounts(
        G_agg=G_agg,
        accounts_df=accounts_df,
        txns_df=txns_df,
        detections=detections,
        weights=w,
        params=cfg,
    )

    scores_df, cases_df = compute_freeze_metrics(
        scores_df=scores_df,
        txns_df=txns_df,
        detections=detections,
        retention_window_hours=int(cfg.get("retention_window_hours", 24)),
    )
    scores_df = scores_df[SCORES_COLUMNS].sort_values("risk_score", ascending=False).reset_index(drop=True)

    scores_df.to_csv(out_path / "scores.csv", index=False)
    signals_df.to_csv(out_path / "signals.csv", index=False)
    peer_df.to_csv(out_path / "peers.csv", index=False)
    cases_df.to_csv(out_path / "cases.csv", index=False)

    metrics: dict[str, Any] = {}
    labels_file = data_path / "labels.csv"
    if labels_file.exists():
        flows_file = data_path / "fraud_flows.csv"
        metrics = evaluate_predictions(
            scores_df,
            txns_df,
            detections,
            labels_path=labels_file,
            fraud_flows_path=flows_file if flows_file.exists() else None,
            G_agg=G_agg,
            accounts_df=accounts_df,
            weights=w,
            params=cfg,
            signals_df=signals_df,
        )
        save_metrics(metrics, out_path / "metrics.json")

    logger.info(
        "Pipeline finished: %d accounts scored, %d detections, outputs in %s",
        len(scores_df),
        len(detections),
        out_path,
    )
    return {
        "accounts": len(scores_df),
        "detections": len(detections),
        "cases": len(cases_df),
        "band_counts": scores_df["band"].value_counts().to_dict(),
        "total_stoppable_value": round(float(scores_df["stoppable_value"].sum()), 2),
    }


def main() -> None:
    """CLI entrypoint for ``python -m src.pipeline``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    summary = run_pipeline()
    print(f"\nPipeline complete: {summary}")


if __name__ == "__main__":
    main()

