"""Pass-through / rapid movement detector (Spec Section 7.2).

Uses FIFO inflow-to-outflow matching within ``dwell_minutes`` per account,
checking ``pass_ratio``, ``median_dwell``, ``min_inflow_events``, and
``min_total_inflow``, with a new-account boost and merchant/salary guards.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "passthrough"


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
    """Detect rapid pass-through accounts (Spec Section 7.2)."""
    dwell_min = float(params.get("dwell_minutes", 60))
    dwell_sec = dwell_min * 60.0
    pass_thresh = float(params.get("pass_ratio", 0.85))
    min_events = int(params.get("min_inflow_events", 3))
    min_inflow = float(params.get("min_total_inflow", 10000.0))
    new_days = int(params.get("new_account_days", 30))
    merch_cap = float(params.get("merchant_forward_cap", 0.30))

    inflows_by_acc: dict[str, list[tuple[float, float, str, str]]] = {}
    outflows_by_acc: dict[str, list[tuple[float, float, str, str]]] = {}
    max_ts_sec = 0.0

    if txns_df is not None and not txns_df.empty:
        for row in txns_df.itertuples(index=False):
            ts_raw = str(row.ts)
            ts_sec = _parse_ts(ts_raw)
            if ts_sec > max_ts_sec:
                max_ts_sec = ts_sec
            amt = float(row.amount)
            tid = str(row.txn_id)
            inflows_by_acc.setdefault(str(row.dst), []).append((ts_sec, amt, tid, ts_raw))
            outflows_by_acc.setdefault(str(row.src), []).append((ts_sec, amt, tid, ts_raw))
    elif G_multi is not None and G_multi.number_of_edges() > 0:
        for u, v, data in G_multi.edges(data=True):
            ts_raw = str(data.get("ts", ""))
            if not ts_raw:
                continue
            ts_sec = _parse_ts(ts_raw)
            if ts_sec > max_ts_sec:
                max_ts_sec = ts_sec
            amt = float(data.get("amount", 0.0))
            tid = str(data.get("txn_id", ""))
            inflows_by_acc.setdefault(str(v), []).append((ts_sec, amt, tid, ts_raw))
            outflows_by_acc.setdefault(str(u), []).append((ts_sec, amt, tid, ts_raw))
    else:
        return []

    acc_meta: dict[str, tuple[str, str]] = {}
    if accounts_df is not None and not accounts_df.empty:
        for row in accounts_df.itertuples(index=False):
            acc_meta[str(row.account_id)] = (
                str(getattr(row, "account_type", "individual")),
                str(getattr(row, "created_date", "")),
            )
    elif G_agg is not None:
        for n, ndata in G_agg.nodes(data=True):
            acc_meta[str(n)] = (
                str(ndata.get("account_type", "individual")),
                str(ndata.get("created_date", "")),
            )

    detections: list[Detection] = []
    idx = 0

    for acc_id in sorted(inflows_by_acc):
        ins = sorted(inflows_by_acc[acc_id], key=lambda x: x[0])
        outs = sorted(outflows_by_acc.get(acc_id, []), key=lambda x: x[0])
        if len(ins) < min_events or not outs:
            continue

        total_in = sum(x[1] for x in ins)
        total_out = sum(x[1] for x in outs)
        if total_in < min_inflow:
            continue

        acc_type, created_str = acc_meta.get(acc_id, ("individual", ""))
        overall_ratio = total_out / total_in if total_in > 0 else 0.0
        if acc_type == "merchant" and overall_ratio < merch_cap:
            continue
        if acc_type == "salary_employer":
            continue

        # FIFO inflow-to-outflow matching within dwell_sec
        out_rem = [x[1] for x in outs]
        j = 0
        matched_amt = 0.0
        matched_events = 0
        dwells_min: list[float] = []
        used_tids: list[str] = []
        seen_tids: set[str] = set()
        first_flag_ts = ""

        for t_in, a_in, tid_in, _iso_in in ins:
            while j < len(outs) and (outs[j][0] < t_in or out_rem[j] <= 1e-6):
                j += 1

            need = a_in
            k = j
            matched_this_in = 0.0
            first_match_dwell = None
            last_out_iso = ""

            while k < len(outs) and outs[k][0] <= t_in + dwell_sec and need > 1e-6:
                if out_rem[k] > 1e-6:
                    take = min(need, out_rem[k])
                    out_rem[k] -= take
                    need -= take
                    matched_this_in += take
                    if first_match_dwell is None:
                        first_match_dwell = (outs[k][0] - t_in) / 60.0
                    last_out_iso = outs[k][3]
                    if outs[k][2] not in seen_tids:
                        seen_tids.add(outs[k][2])
                        used_tids.append(outs[k][2])
                k += 1

            if matched_this_in > 0 and first_match_dwell is not None:
                matched_amt += matched_this_in
                matched_events += 1
                dwells_min.append(first_match_dwell)
                if tid_in not in seen_tids:
                    seen_tids.add(tid_in)
                    used_tids.append(tid_in)
                if not first_flag_ts and matched_events >= min_events and matched_amt >= min_inflow * pass_thresh:
                    first_flag_ts = last_out_iso

        if matched_events < min_events or not dwells_min:
            continue

        pass_ratio = matched_amt / total_in
        med_dwell = float(np.median(dwells_min))
        if pass_ratio < pass_thresh or med_dwell > dwell_min:
            continue

        retention = max(0.0, total_in - total_out) / total_in
        is_new = acc_type == "new_individual"
        if not is_new and created_str and max_ts_sec > 0:
            try:
                age_days = (max_ts_sec - _parse_ts(created_str)) / 86400.0
                is_new = age_days < new_days
            except (ValueError, TypeError):
                pass

        speed_bonus = max(0.0, 1.0 - med_dwell / max(1.0, dwell_min))
        strength = min(
            1.0,
            round(
                0.48
                + 0.25 * min(1.0, pass_ratio)
                + 0.14 * speed_bonus
                + 0.08 * min(1.0, matched_events / 10.0)
                + (0.09 if is_new else 0.0),
                4,
            ),
        )

        idx += 1
        detections.append(
            Detection(
                detector="passthrough",
                accounts=[acc_id],
                strength=strength,
                group_id=f"pass_{idx:04d}",
                evidence={
                    "pass_ratio": round(pass_ratio, 4),
                    "median_dwell_min": round(med_dwell, 1),
                    "retention_ratio": round(retention, 4),
                    "matched_inflow_events": matched_events,
                    "total_inflow": round(total_in, 2),
                    "is_new_account": is_new,
                    "first_flag_ts": first_flag_ts or outs[-1][3],
                },
                txn_ids=used_tids,
            )
        )

    return detections
