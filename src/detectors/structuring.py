"""Structuring / smurfing detector (Spec Section 7.5).

Groups near-threshold outgoing transfers in ``[struct_lower_frac * T, T)``
within ``struct_window_hours`` per source account, checks low amount variance,
detects optional second-leg consolidation to a single account, and guards
declared salary employers.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "structuring"


def _parse_ts(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        return val.timestamp()
    return pd.Timestamp(val).timestamp()


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect structuring / smurfing bursts (Spec Section 7.5)."""
    thresh = float(params.get("struct_threshold", 50000.0))
    lower = float(params.get("struct_lower_frac", 0.90)) * thresh
    min_txns = int(params.get("struct_min_txns", 6))
    win_sec = float(params.get("struct_window_hours", 48)) * 3600.0

    near_by_src: dict[str, list[tuple[float, str, float, str, str]]] = {}
    all_out_by_src: dict[str, list[tuple[float, str, float, str]]] = {}

    if txns_df is not None and not txns_df.empty:
        for row in txns_df.itertuples(index=False):
            ts_raw = str(row.ts)
            ts_sec = _parse_ts(ts_raw)
            amt = float(row.amount)
            tid = str(row.txn_id)
            s, d = str(row.src), str(row.dst)
            all_out_by_src.setdefault(s, []).append((ts_sec, d, amt, tid))
            if lower <= amt < thresh:
                near_by_src.setdefault(s, []).append((ts_sec, d, amt, tid, ts_raw))
    elif G_multi is not None and G_multi.number_of_edges() > 0:
        for u, v, data in G_multi.edges(data=True):
            ts_raw = str(data.get("ts", ""))
            if not ts_raw:
                continue
            ts_sec = _parse_ts(ts_raw)
            amt = float(data.get("amount", 0.0))
            tid = str(data.get("txn_id", ""))
            su, sv = str(u), str(v)
            all_out_by_src.setdefault(su, []).append((ts_sec, sv, amt, tid))
            if lower <= amt < thresh:
                near_by_src.setdefault(su, []).append((ts_sec, sv, amt, tid, ts_raw))
    else:
        return []

    acc_types: dict[str, str] = {}
    if accounts_df is not None and not accounts_df.empty:
        for row in accounts_df.itertuples(index=False):
            acc_types[str(row.account_id)] = str(getattr(row, "account_type", "individual"))
    elif G_agg is not None:
        for n, ndata in G_agg.nodes(data=True):
            acc_types[str(n)] = str(ndata.get("account_type", "individual"))

    detections: list[Detection] = []
    idx = 0

    for src in sorted(near_by_src):
        if acc_types.get(src) == "salary_employer":
            continue
        events = sorted(near_by_src[src], key=lambda x: x[0])
        if len(events) < min_txns:
            continue

        # Sliding window to locate dense near-threshold burst
        left = 0
        best_slice: list[tuple[float, str, float, str, str]] = []
        first_flag_ts = ""

        for right in range(len(events)):
            while events[left][0] < events[right][0] - win_sec:
                left += 1
            cur = events[left : right + 1]
            if len(cur) >= min_txns:
                amts = np.array([x[2] for x in cur], dtype=float)
                cv = float(np.std(amts) / max(np.mean(amts), 1e-6))
                if cv <= 0.15:
                    if not first_flag_ts:
                        first_flag_ts = cur[min_txns - 1][4]
                    if len(cur) > len(best_slice):
                        best_slice = list(cur)

        if len(best_slice) < min_txns:
            continue

        amts = np.array([x[2] for x in best_slice], dtype=float)
        cv = float(np.std(amts) / max(np.mean(amts), 1e-6))
        total_val = float(np.sum(amts))
        recips = list(dict.fromkeys(x[1] for x in best_slice))
        txn_ids = [x[3] for x in best_slice]
        t_min_burst = best_slice[0][0]
        t_max_burst = best_slice[-1][0]

        # Optional second leg: recipients consolidating onward to one account
        consol_counts: Counter[str] = Counter()
        consol_tids_by_dst: dict[str, list[str]] = {}
        for r in recips:
            for ts_o, dst_o, _amt_o, tid_o in all_out_by_src.get(r, []):
                if t_min_burst <= ts_o <= t_max_burst + 24 * 3600.0 and dst_o != src:
                    consol_counts[dst_o] += 1
                    consol_tids_by_dst.setdefault(dst_o, []).append(tid_o)

        consolidator = None
        if consol_counts:
            top_dst, top_cnt = consol_counts.most_common(1)[0]
            if top_cnt >= max(2, len(recips) // 2):
                consolidator = top_dst
                txn_ids.extend(consol_tids_by_dst[top_dst])

        accounts = [src] + recips + ([consolidator] if consolidator and consolidator not in recips else [])
        has_consol = consolidator is not None
        strength = min(
            1.0,
            round(
                0.52
                + 0.20 * min(1.0, len(best_slice) / 12.0)
                + 0.15 * max(0.0, 1.0 - cv / 0.15)
                + (0.12 if has_consol else 0.0),
                4,
            ),
        )

        idx += 1
        detections.append(
            Detection(
                detector="structuring",
                accounts=accounts,
                strength=strength,
                group_id=f"struct_{idx:04d}",
                evidence={
                    "source": src,
                    "txn_count": len(best_slice),
                    "unique_recipients": len(recips),
                    "mean_amount": round(float(np.mean(amts)), 2),
                    "amount_cv": round(cv, 4),
                    "total_value": round(total_val, 2),
                    "consolidator": consolidator,
                    "first_flag_ts": first_flag_ts,
                },
                txn_ids=txn_ids,
            )
        )

    return detections
