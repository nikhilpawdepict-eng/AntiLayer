"""Evaluation against synthetic ground truth (Spec Section 10; Addendum A).

This is the ONLY backend module permitted to read ``data/labels.csv``.

TODO (Spec 10): Add full detector-by-detector ablation loop and 3-seed
robustness report once all real detectors are implemented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
    )
except (ImportError, OSError):
    # Pure-NumPy exact fallbacks if scikit-learn binary extensions are blocked by OS policy
    def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> np.ndarray:
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tp = int(np.sum((yt == 1) & (yp == 1)))
        return np.array([[tn, fp], [fn, tp]], dtype=int)

    def precision_score(y_true: np.ndarray, y_pred: np.ndarray, zero_division: int = 0) -> float:
        cm = confusion_matrix(y_true, y_pred)
        tp, fp = int(cm[1, 1]), int(cm[0, 1])
        return tp / (tp + fp) if (tp + fp) > 0 else float(zero_division)

    def recall_score(y_true: np.ndarray, y_pred: np.ndarray, zero_division: int = 0) -> float:
        cm = confusion_matrix(y_true, y_pred)
        tp, fn = int(cm[1, 1]), int(cm[1, 0])
        return tp / (tp + fn) if (tp + fn) > 0 else float(zero_division)

    def f1_score(y_true: np.ndarray, y_pred: np.ndarray, zero_division: int = 0) -> float:
        p = precision_score(y_true, y_pred, zero_division=zero_division)
        r = recall_score(y_true, y_pred, zero_division=zero_division)
        return (2 * p * r / (p + r)) if (p + r) > 0 else float(zero_division)

    def precision_recall_curve(
        y_true: np.ndarray, y_score: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        yt = np.asarray(y_true, dtype=int)
        ys = np.asarray(y_score, dtype=float)
        thresholds = np.unique(ys)
        precs, recs = [], []
        for t in thresholds:
            yp = (ys >= t).astype(int)
            precs.append(precision_score(yt, yp, zero_division=1))
            recs.append(recall_score(yt, yp, zero_division=0))
        precs.append(1.0)
        recs.append(0.0)
        return np.array(precs), np.array(recs), thresholds

import config
from src.freeze import compute_freeze_metrics
from src.detectors.base import Detection


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def evaluate_predictions(
    scores_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    detections: list[Detection],
    labels_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compute account-level, group-level, hard-negative, baseline, and stoppable metrics."""
    lbl_file = Path(labels_path) if labels_path else (config.DATA_DIR / "labels.csv")
    labels_df = pd.read_csv(lbl_file)
    merged = scores_df.merge(labels_df, on="account_id", how="inner")

    y_true = merged["is_fraud"].to_numpy(dtype=int)
    y_score = merged["risk_score"].to_numpy(dtype=float) / 100.0
    pred_high = (merged["band"] == "High").to_numpy(dtype=int)
    pred_med_plus = merged["band"].isin(["Medium", "High"]).to_numpy(dtype=int)

    # PR curve
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)

    # Per-pattern recall (using Medium or High as flagged)
    fraud_rows = merged[merged["is_fraud"] == 1]
    per_pattern: dict[str, dict[str, Any]] = {}
    for pat, grp in fraud_rows.groupby("pattern"):
        flagged = grp["band"].isin(["Medium", "High"])
        per_pattern[str(pat)] = {
            "total_accounts": int(len(grp)),
            "flagged_accounts": int(flagged.sum()),
            "recall_med_plus": round(float(flagged.mean()), 4),
            "recall_high": round(float((grp["band"] == "High").mean()), 4),
        }

    # Group/ring-level recall (>= 70% members flagged)
    member_thresh = float(config.THRESHOLDS["ring_recall_member_threshold"])
    group_recalls: list[dict[str, Any]] = []
    for gid, grp in fraud_rows.groupby("group_id"):
        if not gid:
            continue
        frac_flagged = float(grp["band"].isin(["Medium", "High"]).mean())
        group_recalls.append(
            {
                "group_id": str(gid),
                "pattern": str(grp["pattern"].iloc[0]),
                "member_recall": round(frac_flagged, 4),
                "group_detected": bool(frac_flagged >= member_thresh),
            }
        )
    ring_level_recall = (
        round(float(np.mean([g["group_detected"] for g in group_recalls])), 4)
        if group_recalls
        else 0.0
    )

    # Hard-negative false-positive rate
    hn_rows = merged[merged["pattern"].str.startswith("hard_negative", na=False)]
    hard_negative_fp: dict[str, dict[str, Any]] = {}
    for pat, grp in hn_rows.groupby("pattern"):
        fp_med = int(grp["band"].isin(["Medium", "High"]).sum())
        fp_high = int((grp["band"] == "High").sum())
        hard_negative_fp[str(pat)] = {
            "total": int(len(grp)),
            "fp_med_plus": fp_med,
            "fp_high": fp_high,
            "fpr_med_plus": round(fp_med / max(1, len(grp)), 4),
            "fpr_high": round(fp_high / max(1, len(grp)), 4),
        }

    # Naive baseline comparison (Spec 10)
    window_days = int(config.DATAGEN_CONFIG["window_days"])
    tx_counts = (
        pd.concat([txns_df["src"], txns_df["dst"]]).value_counts().to_dict()
        if not txns_df.empty
        else {}
    )
    max_amt_src = txns_df.groupby("src")["amount"].max().to_dict() if not txns_df.empty else {}
    max_amt_dst = txns_df.groupby("dst")["amount"].max().to_dict() if not txns_df.empty else {}

    tx_day_cut = float(config.BASELINE_THRESHOLDS["txns_per_day"])
    amt_cut = float(config.BASELINE_THRESHOLDS["single_txn_amount"])
    baseline_preds = np.array(
        [
            1
            if (
                (tx_counts.get(acc, 0) / max(1, window_days) > tx_day_cut)
                or max(max_amt_src.get(acc, 0.0), max_amt_dst.get(acc, 0.0)) > amt_cut
            )
            else 0
            for acc in merged["account_id"]
        ],
        dtype=int,
    )

    # Stoppable value at multiple as_of points (Addendum A)
    stoppable_curve: list[dict[str, Any]] = []
    if not txns_df.empty:
        df_ts = txns_df.copy()
        df_ts["ts_dt"] = pd.to_datetime(df_ts["ts"])
        fraud_ids = set(fraud_rows["account_id"].tolist())
        t_min, t_max = df_ts["ts_dt"].min(), df_ts["ts_dt"].max()
        for frac in (0.25, 0.50, 0.75, 0.90, 1.00):
            as_of = t_min + (t_max - t_min) * frac
            scored_at, _ = compute_freeze_metrics(scores_df, df_ts, detections, as_of=as_of)
            fraud_stop = float(scored_at[scored_at["account_id"].isin(fraud_ids)]["stoppable_value"].sum())
            stoppable_curve.append(
                {
                    "fraction": frac,
                    "as_of": as_of.isoformat(),
                    "fraud_stoppable_estimate": round(fraud_stop, 2),
                }
            )

    return {
        "note": "Synthetic data; results are optimistic and are not production accuracy. Stub detectors active.",
        "account_level_high": _binary_metrics(y_true, pred_high),
        "account_level_med_plus": _binary_metrics(y_true, pred_med_plus),
        "per_pattern_recall": per_pattern,
        "group_recalls": group_recalls,
        "ring_level_recall": ring_level_recall,
        "hard_negative_fp": hard_negative_fp,
        "baseline": _binary_metrics(y_true, baseline_preds),
        "pr_curve": {
            "precision": [round(float(x), 4) for x in prec_curve],
            "recall": [round(float(x), 4) for x in rec_curve],
        },
        "stoppable_as_of_curve": stoppable_curve,
    }


def save_metrics(metrics: dict[str, Any], path: Path | None = None) -> Path:
    """Write evaluation metrics to ``outputs/metrics.json``."""
    target = path or (config.OUTPUTS_DIR / "metrics.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return target
