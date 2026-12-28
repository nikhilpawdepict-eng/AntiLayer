"""Evaluation against synthetic ground truth (Spec Section 10; Addendum A).

This is the ONLY backend module permitted to read ``data/labels.csv`` and
``data/fraud_flows.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx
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
from src.detectors.base import Detection
from src.freeze import compute_freeze_metrics
from src.ml_model import get_feature_importances, train_hybrid_classifier
from src.scoring import score_accounts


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


def compute_ablation(
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    detections: list[Detection],
    labels_df: pd.DataFrame,
    full_f1_med_plus: float,
    weights: dict[str, float] | None = None,
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run leave-one-detector-out rule scoring ablation and report F1 drop."""
    _ = full_f1_med_plus
    w_base = dict(weights or config.WEIGHTS)
    cfg = dict(params or config.THRESHOLDS)
    cfg["enable_ml_hybrid"] = False

    # Baseline rule-only scores so ablation isolates each detector's contribution cleanly
    base_rules_df, _, _ = score_accounts(
        G_agg=G_agg,
        accounts_df=accounts_df,
        txns_df=txns_df,
        detections=detections,
        weights=w_base,
        params=cfg,
    )
    base_merged = base_rules_df.merge(labels_df, on="account_id", how="inner")
    yt_base = base_merged["is_fraud"].to_numpy(dtype=int)
    base_f1_med = float(f1_score(yt_base, base_merged["band"].isin(["Medium", "High"]).to_numpy(dtype=int), zero_division=0))
    base_f1_high = float(f1_score(yt_base, (base_merged["band"] == "High").to_numpy(dtype=int), zero_division=0))

    det_groups: list[tuple[str, set[str]]] = [
        ("cycle", {"cycle"}),
        ("passthrough", {"passthrough"}),
        ("mule_hub", {"mule_hub", "fan", "fan_in", "fan_out"}),
        ("layering_path", {"layering_path"}),
        ("structuring", {"structuring"}),
        ("community", {"community"}),
        ("propagation", set()),
    ]
    rows: list[dict[str, Any]] = []
    for label_name, det_names in det_groups:
        if label_name == "propagation":
            sub_dets = detections
            sub_w = dict(w_base)
            sub_w["propagation"] = 0.0
        else:
            sub_dets = [d for d in detections if d.detector not in det_names]
            sub_w = w_base

        sub_scores, _, _ = score_accounts(
            G_agg=G_agg,
            accounts_df=accounts_df,
            txns_df=txns_df,
            detections=sub_dets,
            weights=sub_w,
            params=cfg,
        )
        merged = sub_scores.merge(labels_df, on="account_id", how="inner")
        yt = merged["is_fraud"].to_numpy(dtype=int)
        yp_med = merged["band"].isin(["Medium", "High"]).to_numpy(dtype=int)
        yp_high = (merged["band"] == "High").to_numpy(dtype=int)
        f1_med = float(f1_score(yt, yp_med, zero_division=0))
        f1_high = float(f1_score(yt, yp_high, zero_division=0))
        rows.append(
            {
                "disabled_signal": label_name,
                "f1_med_plus": round(f1_med, 4),
                "f1_drop_med_plus": round(base_f1_med - f1_med, 4),
                "f1_high": round(f1_high, 4),
                "f1_drop_high": round(base_f1_high - f1_high, 4),
            }
        )
    return rows


def evaluate_predictions(
    scores_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    detections: list[Detection],
    labels_path: Path | str | None = None,
    fraud_flows_path: Path | str | None = None,
    G_agg: nx.DiGraph | None = None,
    accounts_df: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
    params: dict[str, Any] | None = None,
    include_ablation: bool = True,
    signals_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute account-level, group-level, hard-negative, baseline, ablation, and stoppable metrics."""
    lbl_file = Path(labels_path) if labels_path else (config.DATA_DIR / "labels.csv")
    labels_df = pd.read_csv(lbl_file)
    merged = scores_df.merge(labels_df, on="account_id", how="inner")

    y_true = merged["is_fraud"].to_numpy(dtype=int)
    y_score = merged["risk_score"].to_numpy(dtype=float) / 100.0
    pred_high = (merged["band"] == "High").to_numpy(dtype=int)
    pred_med_plus = merged["band"].isin(["Medium", "High"]).to_numpy(dtype=int)

    acc_high = _binary_metrics(y_true, pred_high)
    acc_med_plus = _binary_metrics(y_true, pred_med_plus)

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

    # Stoppable fraud value at multiple as_of points (Addendum A + fraud_flows.csv)
    flows_file = Path(fraud_flows_path) if fraud_flows_path else (lbl_file.parent / "fraud_flows.csv")
    flows_df = pd.read_csv(flows_file) if flows_file.exists() else pd.DataFrame()

    stoppable_curve: list[dict[str, Any]] = []
    total_true_fraud_value = 0.0
    if not txns_df.empty:
        df_ts = txns_df.copy()
        df_ts["ts_dt"] = pd.to_datetime(df_ts["ts"])
        fraud_ids = set(fraud_rows["account_id"].tolist())
        t_min, t_max = df_ts["ts_dt"].min(), df_ts["ts_dt"].max()

        flow_txns_df = pd.DataFrame()
        if not flows_df.empty and "txn_id" in flows_df.columns:
            flow_txns_df = df_ts.merge(flows_df[["txn_id", "group_id"]], on="txn_id", how="inner")
            total_true_fraud_value = round(float(flow_txns_df["amount"].sum()), 2)

        for frac in (0.25, 0.50, 0.75, 0.90, 1.00):
            as_of = t_min + (t_max - t_min) * frac
            scored_at, _ = compute_freeze_metrics(scores_df, df_ts, detections, as_of=as_of)
            fraud_stop = float(scored_at[scored_at["account_id"].isin(fraud_ids)]["stoppable_value"].sum())
            remaining_true_flow = (
                float(flow_txns_df[flow_txns_df["ts_dt"] > as_of]["amount"].sum())
                if not flow_txns_df.empty
                else 0.0
            )
            stoppable_curve.append(
                {
                    "fraction": frac,
                    "as_of": as_of.isoformat(),
                    "fraud_stoppable_estimate": round(fraud_stop, 2),
                    "true_fraud_remaining_flow": round(remaining_true_flow, 2),
                }
            )

    ablation_rows: list[dict[str, Any]] = []
    if include_ablation and G_agg is not None and accounts_df is not None:
        ablation_rows = compute_ablation(
            G_agg=G_agg,
            accounts_df=accounts_df,
            txns_df=txns_df,
            detections=detections,
            labels_df=labels_df,
            full_f1_med_plus=float(acc_med_plus["f1"]),
            weights=weights,
            params=params,
        )

    ml_comparison: dict[str, Any] = {}
    if signals_df is not None and not signals_df.empty and {"rule_score", "ml_prob"}.issubset(signals_df.columns):
        sig_merged = merged.merge(signals_df[["account_id", "rule_score", "ml_prob"]], on="account_id", how="inner")
        yt_sig = sig_merged["is_fraud"].to_numpy(dtype=int)
        rules_med_pred = (sig_merged["rule_score"].to_numpy(dtype=float) >= 35.0).astype(int)
        rules_high_pred = (sig_merged["rule_score"].to_numpy(dtype=float) >= 70.0).astype(int)
        ml_med_pred = (sig_merged["ml_prob"].to_numpy(dtype=float) >= 0.50).astype(int)
        ml_high_pred = (sig_merged["ml_prob"].to_numpy(dtype=float) >= 0.70).astype(int)
        bundle = train_hybrid_classifier(train_seeds=config.ML_TRAIN_SEEDS)
        ml_comparison = {
            "model_kind": str(bundle.get("model_kind", "RandomForestClassifier")),
            "train_seeds": list(bundle.get("train_seeds", list(config.ML_TRAIN_SEEDS))),
            "train_rows": int(bundle.get("train_rows", 0)),
            "rules_only_med_plus": _binary_metrics(yt_sig, rules_med_pred),
            "rules_only_high": _binary_metrics(yt_sig, rules_high_pred),
            "ml_only_med_plus": _binary_metrics(yt_sig, ml_med_pred),
            "ml_only_high": _binary_metrics(yt_sig, ml_high_pred),
            "hybrid_med_plus": acc_med_plus,
            "hybrid_high": acc_high,
            "feature_importances": get_feature_importances(bundle)[:10],
        }

    return {
        "note": "Synthetic data; results are optimistic and are not production accuracy.",
        "account_level_high": acc_high,
        "account_level_med_plus": acc_med_plus,
        "per_pattern_recall": per_pattern,
        "group_recalls": group_recalls,
        "ring_level_recall": ring_level_recall,
        "hard_negative_fp": hard_negative_fp,
        "baseline": _binary_metrics(y_true, baseline_preds),
        "ablation": ablation_rows,
        "ml_comparison": ml_comparison,
        "total_true_fraud_flow_value": total_true_fraud_value,
        "pr_curve": {
            "precision": [round(float(x), 4) for x in prec_curve],
            "recall": [round(float(x), 4) for x in rec_curve],
        },
        "stoppable_as_of_curve": stoppable_curve,
    }


def run_seed_robustness(
    seeds: tuple[int, ...] = (42, 43, 44),
    tmp_root: Path | None = None,
) -> dict[str, Any]:
    """Run generation + detection + scoring across multiple seeds for robustness stats."""
    import tempfile
    from src.datagen.generate import generate_dataset
    from src.detectors.base import run_all_detectors
    from src.graph_build import build_graphs

    per_seed: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        base_dir = Path(tmp_root) if tmp_root else Path(tmp)
        for seed in seeds:
            s_dir = base_dir / f"seed_{seed}"
            accounts_df, txns_df, _labels_df = generate_dataset(seed=seed, out_dir=s_dir)
            txns_df["ts_dt"] = pd.to_datetime(txns_df["ts"])
            _, G_agg, _ = build_graphs(accounts_df, txns_df)
            G_multi, G_agg, _ = build_graphs(accounts_df, txns_df)
            run_cfg = dict(config.THRESHOLDS)
            run_cfg["devices_path"] = s_dir / "devices.csv"
            dets = run_all_detectors(G_multi, G_agg, accounts_df, txns_df, run_cfg)
            scores_df, _, _ = score_accounts(G_agg, accounts_df, txns_df, dets, params=run_cfg)
            m = evaluate_predictions(
                scores_df,
                txns_df,
                dets,
                labels_path=s_dir / "labels.csv",
                fraud_flows_path=s_dir / "fraud_flows.csv",
                include_ablation=False,
            )
            per_seed.append(
                {
                    "seed": int(seed),
                    "f1_med_plus": m["account_level_med_plus"]["f1"],
                    "precision_med_plus": m["account_level_med_plus"]["precision"],
                    "recall_med_plus": m["account_level_med_plus"]["recall"],
                    "f1_high": m["account_level_high"]["f1"],
                    "ring_level_recall": m["ring_level_recall"],
                }
            )

    f1_vals = [r["f1_med_plus"] for r in per_seed]
    ring_vals = [r["ring_level_recall"] for r in per_seed]
    return {
        "seeds": list(seeds),
        "per_seed": per_seed,
        "f1_med_plus_mean": round(float(np.mean(f1_vals)), 4),
        "f1_med_plus_min": round(float(np.min(f1_vals)), 4),
        "f1_med_plus_max": round(float(np.max(f1_vals)), 4),
        "ring_level_recall_mean": round(float(np.mean(ring_vals)), 4),
    }


def save_metrics(metrics: dict[str, Any], path: Path | None = None) -> Path:
    """Write evaluation metrics to ``outputs/metrics.json``."""
    target = path or (config.OUTPUTS_DIR / "metrics.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return target


def main() -> None:
    """Optional CLI to run 3-seed robustness and attach it to outputs/metrics.json."""
    parser = argparse.ArgumentParser(description="AntiLayer evaluation helpers.")
    parser.add_argument("--robustness", action="store_true", help="Run 3-seed robustness check")
    args = parser.parse_args()
    if args.robustness:
        rob = run_seed_robustness()
        metrics_path = config.OUTPUTS_DIR / "metrics.json"
        if metrics_path.exists():
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            data["seed_robustness"] = rob
            save_metrics(data, metrics_path)
        print(json.dumps(rob, indent=2))


if __name__ == "__main__":
    main()
