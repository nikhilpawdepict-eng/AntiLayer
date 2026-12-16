"""Peer-aware baseline engine (SPEC_ADDENDUM.md Section C).

Computes per-``account_type`` robust statistics (median and IQR) and derives
per-account peer percentiles and ``peer_deviation`` scores in ``[0.0, 1.0]``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import config

PEER_FEATURES: list[str] = [
    "unique_senders",
    "unique_recipients",
    "pass_ratio",
    "median_dwell_min",
    "txns_per_day",
    "avg_amount",
]


def compute_account_features(
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    window_days: int = int(config.DATAGEN_CONFIG["window_days"]),
) -> pd.DataFrame:
    """Compute per-account behavioural features used for peer comparison."""
    df = txns_df.copy()
    if "ts_dt" not in df.columns:
        df["ts_dt"] = pd.to_datetime(df["ts"])

    in_grp = df.groupby("dst").agg(
        unique_senders=("src", "nunique"),
        in_count=("txn_id", "count"),
        in_amount=("amount", "sum"),
    )
    out_grp = df.groupby("src").agg(
        unique_recipients=("dst", "nunique"),
        out_count=("txn_id", "count"),
        out_amount=("amount", "sum"),
    )

    # Approximate median dwell time (minutes between an inflow and earliest subsequent outflow)
    in_times = df.groupby("dst")["ts_dt"].apply(list).to_dict()
    out_times = df.groupby("src")["ts_dt"].apply(list).to_dict()
    default_dwell = float(window_days * 24 * 60)

    rows: list[dict[str, Any]] = []
    for row in accounts_df.itertuples(index=False):
        acc_id = str(row.account_id)
        in_c = int(in_grp.loc[acc_id, "in_count"]) if acc_id in in_grp.index else 0
        out_c = int(out_grp.loc[acc_id, "out_count"]) if acc_id in out_grp.index else 0
        in_amt = float(in_grp.loc[acc_id, "in_amount"]) if acc_id in in_grp.index else 0.0
        out_amt = float(out_grp.loc[acc_id, "out_amount"]) if acc_id in out_grp.index else 0.0
        u_send = int(in_grp.loc[acc_id, "unique_senders"]) if acc_id in in_grp.index else 0
        u_recv = int(out_grp.loc[acc_id, "unique_recipients"]) if acc_id in out_grp.index else 0

        pass_ratio = min(out_amt / in_amt, 2.0) if in_amt > 0 else 0.0
        total_txns = in_c + out_c
        txns_per_day = total_txns / max(1, window_days)
        avg_amount = (in_amt + out_amt) / total_txns if total_txns > 0 else 0.0

        dwells: list[float] = []
        ins = sorted(in_times.get(acc_id, []))
        outs = sorted(out_times.get(acc_id, []))
        if ins and outs:
            j = 0
            for t_in in ins:
                while j < len(outs) and outs[j] < t_in:
                    j += 1
                if j < len(outs):
                    dwells.append((outs[j] - t_in).total_seconds() / 60.0)
                    j += 1
        median_dwell = float(np.median(dwells)) if dwells else default_dwell

        rows.append(
            {
                "account_id": acc_id,
                "account_type": str(row.account_type),
                "unique_senders": float(u_send),
                "unique_recipients": float(u_recv),
                "pass_ratio": float(round(pass_ratio, 4)),
                "median_dwell_min": float(round(median_dwell, 2)),
                "txns_per_day": float(round(txns_per_day, 4)),
                "avg_amount": float(round(avg_amount, 2)),
            }
        )

    return pd.DataFrame(rows)


def compute_peer_baselines(
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, float]]]]:
    """Compute per-account peer percentiles and ``peer_deviation`` in ``[0, 1]``.

    Returns:
        Tuple of ``(peer_df, type_stats)`` where ``peer_df`` has
        ``account_id``, ``account_type``, ``peer_deviation``, ``peer_anomaly``,
        raw features, and ``pct_<feature>`` / ``ind_pct_<feature>`` columns.
    """
    cfg = params or config.THRESHOLDS
    z_clip = float(cfg.get("peer_z_clip", 3.0))
    features_df = compute_account_features(accounts_df, txns_df)

    type_stats: dict[str, dict[str, dict[str, float]]] = {}
    for acc_type, grp in features_df.groupby("account_type"):
        type_stats[str(acc_type)] = {}
        for feat in PEER_FEATURES:
            vals = grp[feat].to_numpy(dtype=float)
            med = float(np.median(vals))
            q75, q25 = np.percentile(vals, [75, 25])
            iqr = float(q75 - q25)
            scale = iqr if iqr > 1e-6 else max(abs(med) * 0.5, 1.0)
            type_stats[str(acc_type)][feat] = {
                "median": med,
                "iqr": iqr,
                "scale": scale,
            }

    ind_df = features_df[features_df["account_type"] == "individual"]
    if ind_df.empty:
        ind_df = features_df

    deviations: list[float] = []
    pct_records: list[dict[str, float]] = []

    for row in features_df.itertuples(index=False):
        acc_type = str(row.account_type)
        same_type_df = features_df[features_df["account_type"] == acc_type]
        stats_map = type_stats[acc_type]

        z_scores: list[float] = []
        pct_row: dict[str, float] = {}
        for feat in PEER_FEATURES:
            val = float(getattr(row, feat))
            same_vals = same_type_df[feat].to_numpy(dtype=float)
            ind_vals = ind_df[feat].to_numpy(dtype=float)

            # Percentile within own type and among individuals (for Investigation table)
            pct_own = float(np.mean(same_vals <= val) * 100.0) if len(same_vals) else 50.0
            pct_ind = float(np.mean(ind_vals <= val) * 100.0) if len(ind_vals) else 50.0
            pct_row[f"pct_{feat}"] = round(pct_own, 1)
            pct_row[f"ind_pct_{feat}"] = round(pct_ind, 1)

            med = stats_map[feat]["median"]
            scale = stats_map[feat]["scale"]
            if feat == "median_dwell_min":
                # Lower dwell time than peers is suspicious
                z = max(0.0, (med - val) / scale)
            else:
                z = max(0.0, (val - med) / scale)
            z_scores.append(z)

        # Merchants with high fan-in but low forwarding should stay low deviation
        if acc_type == "merchant" and float(row.pass_ratio) < float(cfg.get("merchant_forward_cap", 0.30)):
            dev = float(np.clip(np.mean(z_scores) / (z_clip * 2.0), 0.0, 0.35))
        else:
            max_z = float(np.percentile(z_scores, 85)) if z_scores else 0.0
            dev = float(np.clip(max_z / z_clip, 0.0, 1.0))

        deviations.append(round(dev, 4))
        pct_records.append(pct_row)

    pct_df = pd.DataFrame(pct_records)
    peer_df = pd.concat([features_df.reset_index(drop=True), pct_df], axis=1)
    peer_df["peer_deviation"] = deviations
    peer_df["peer_anomaly"] = deviations
    return peer_df, type_stats

