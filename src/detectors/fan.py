"""Fan-in, fan-out, and mule-hub detector (Spec Section 7.3).

Detects accounts with high unique senders (``fan_in_min``) or recipients
(``fan_out_min``) within ``fan_window_hours``, combining fan-in with rapid
onward forwarding to identify mule hubs, while applying peer-aware merchant
and salary guards.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.detectors.base import Detection, register_detector
from src.peers import compute_peer_baselines

DETECTOR_NAME = "mule_hub"


def _parse_ts(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        return val.timestamp()
    return pd.Timestamp(val).timestamp()


def _max_unique_in_window(
    events: list[tuple[float, str, float, str, str]],
    window_sec: float,
    min_unique: int,
) -> tuple[int, str, list[str]]:
    """Sliding window returning ``(max_unique_counterparties, first_flag_ts, window_txn_ids)``."""
    if not events:
        return 0, "", []
    counts: Counter[str] = Counter()
    left = 0
    best_unique = 0
    best_tids: list[str] = []
    first_flag_ts = ""

    for right, (ts_r, cp_r, _amt_r, _tid_r, iso_r) in enumerate(events):
        counts[cp_r] += 1
        while events[left][0] < ts_r - window_sec:
            cp_l = events[left][1]
            counts[cp_l] -= 1
            if counts[cp_l] <= 0:
                del counts[cp_l]
            left += 1

        u_cnt = len(counts)
        if not first_flag_ts and u_cnt >= min_unique:
            first_flag_ts = iso_r
        if u_cnt > best_unique:
            best_unique = u_cnt
            best_tids = [ev[3] for ev in events[left : right + 1]]

    return best_unique, first_flag_ts, best_tids


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect mule hubs, fan-in, and fan-out anomalies with merchant/salary guards."""
    fan_win_sec = float(params.get("fan_window_hours", 24)) * 3600.0
    fan_in_min = int(params.get("fan_in_min", 10))
    fan_out_min = int(params.get("fan_out_min", 10))
    merch_cap = float(params.get("merchant_forward_cap", 0.30))
    merch_damp = float(params.get("merchant_damping_factor", 0.20))
    dwell_min = float(params.get("dwell_minutes", 60))

    inflows: dict[str, list[tuple[float, str, float, str, str]]] = {}
    outflows: dict[str, list[tuple[float, str, float, str, str]]] = {}

    if txns_df is not None and not txns_df.empty:
        for row in txns_df.itertuples(index=False):
            ts_raw = str(row.ts)
            ts_sec = _parse_ts(ts_raw)
            amt = float(row.amount)
            tid = str(row.txn_id)
            s, d = str(row.src), str(row.dst)
            inflows.setdefault(d, []).append((ts_sec, s, amt, tid, ts_raw))
            outflows.setdefault(s, []).append((ts_sec, d, amt, tid, ts_raw))
    elif G_multi is not None and G_multi.number_of_edges() > 0:
        for u, v, data in G_multi.edges(data=True):
            ts_raw = str(data.get("ts", ""))
            if not ts_raw:
                continue
            ts_sec = _parse_ts(ts_raw)
            amt = float(data.get("amount", 0.0))
            tid = str(data.get("txn_id", ""))
            su, sv = str(u), str(v)
            inflows.setdefault(sv, []).append((ts_sec, su, amt, tid, ts_raw))
            outflows.setdefault(su, []).append((ts_sec, sv, amt, tid, ts_raw))
    else:
        return []

    acc_types: dict[str, str] = {}
    peer_lookup: dict[str, dict[str, Any]] = {}
    if accounts_df is not None and not accounts_df.empty:
        for row in accounts_df.itertuples(index=False):
            acc_types[str(row.account_id)] = str(getattr(row, "account_type", "individual"))
        if txns_df is not None and not txns_df.empty:
            peer_df, _ = compute_peer_baselines(accounts_df, txns_df, params=params)
            peer_lookup = peer_df.set_index("account_id").to_dict("index")
    elif G_agg is not None:
        for n, ndata in G_agg.nodes(data=True):
            acc_types[str(n)] = str(ndata.get("account_type", "individual"))

    all_accs = sorted(set(inflows) | set(outflows))
    detections: list[Detection] = []
    hub_idx = 0
    fan_idx = 0

    for acc_id in all_accs:
        ins = sorted(inflows.get(acc_id, []), key=lambda x: x[0])
        outs = sorted(outflows.get(acc_id, []), key=lambda x: x[0])

        max_in, in_flag_ts, in_tids = _max_unique_in_window(ins, fan_win_sec, fan_in_min)
        max_out, out_flag_ts, out_tids = _max_unique_in_window(outs, fan_win_sec, fan_out_min)
        if max_in < fan_in_min and max_out < fan_out_min:
            continue

        acc_type = acc_types.get(acc_id, "individual")
        p_row = peer_lookup.get(acc_id, {})
        total_in = sum(x[2] for x in ins)
        total_out = sum(x[2] for x in outs)
        fwd_ratio = (total_out / total_in) if total_in > 0 else 0.0

        # Compute rapid dwell time between inflows and outflows
        dwells: list[float] = []
        if ins and outs:
            j = 0
            for t_in, *_ in ins:
                while j < len(outs) and outs[j][0] < t_in:
                    j += 1
                if j < len(outs):
                    dwells.append((outs[j][0] - t_in) / 60.0)
                    j += 1
        med_dwell = float(np.median(dwells)) if dwells else float("inf")

        # ------------------------------------------------------------------
        # Case A: Fan-in / Mule hub
        # ------------------------------------------------------------------
        if max_in >= fan_in_min:
            # Merchant guard using account_type, forward ratio, amount CV, and peer percentile
            in_amts = np.array([x[2] for x in ins], dtype=float)
            amt_cv = float(np.std(in_amts) / max(np.mean(in_amts), 1e-6)) if len(in_amts) > 1 else 0.0
            pct_pass_own = float(p_row.get("pct_pass_ratio", 50.0))
            is_typical_merchant = (
                acc_type == "merchant"
                and fwd_ratio < merch_cap
                and (pct_pass_own <= 80.0 or amt_cv > 0.20)
            )

            is_mule_hub = fwd_ratio >= 0.45 and med_dwell <= dwell_min * 3.0 and len(outs) > 0
            if is_mule_hub and not is_typical_merchant:
                # Identify top collector counterparties receiving onward funds
                out_by_dst: Counter[str] = Counter()
                for _ts, dst, amt, _tid, _iso in outs:
                    out_by_dst[dst] += amt
                collectors = [dst for dst, _ in out_by_dst.most_common(5)]

                hub_idx += 1
                strength = min(
                    1.0,
                    round(
                        0.52
                        + 0.20 * min(1.0, max_in / max(fan_in_min * 2, 1))
                        + 0.18 * min(1.0, fwd_ratio)
                        + 0.10 * max(0.0, 1.0 - med_dwell / max(dwell_min * 2.0, 1.0)),
                        4,
                    ),
                )
                # Combined supporting txn_ids (unique, ordered by arrival)
                seen_t: set[str] = set()
                combined_tids: list[str] = []
                for tid in [x[3] for x in ins] + [x[3] for x in outs]:
                    if tid not in seen_t:
                        seen_t.add(tid)
                        combined_tids.append(tid)

                detections.append(
                    Detection(
                        detector="mule_hub",
                        accounts=[acc_id] + [c for c in collectors if c != acc_id],
                        strength=strength,
                        group_id=f"hub_{hub_idx:04d}",
                        evidence={
                            "hub_account": acc_id,
                            "collector_accounts": collectors,
                            "unique_senders": max_in,
                            "total_inflow": round(total_in, 2),
                            "forward_ratio": round(fwd_ratio, 4),
                            "median_dwell_min": round(med_dwell, 1) if np.isfinite(med_dwell) else None,
                            "first_flag_ts": in_flag_ts,
                        },
                        txn_ids=combined_tids,
                    )
                )
            elif not is_typical_merchant and fwd_ratio >= merch_cap:
                fan_idx += 1
                strength = min(0.85, round(0.45 + 0.25 * min(1.0, max_in / 30.0), 4))
                detections.append(
                    Detection(
                        detector="fan_in",
                        accounts=[acc_id],
                        strength=strength,
                        group_id=f"fan_in_{fan_idx:04d}",
                        evidence={
                            "unique_senders": max_in,
                            "forward_ratio": round(fwd_ratio, 4),
                            "first_flag_ts": in_flag_ts,
                        },
                        txn_ids=in_tids,
                    )
                )
            elif is_typical_merchant:
                # Merchant guard cuts strength by ~80% (70-90%); skip when negligible
                raw_s = min(0.85, 0.45 + 0.25 * min(1.0, max_in / 30.0))
                damped_s = round(raw_s * merch_damp, 4)
                if damped_s >= 0.25:
                    fan_idx += 1
                    detections.append(
                        Detection(
                            detector="fan_in",
                            accounts=[acc_id],
                            strength=damped_s,
                            group_id=f"fan_in_{fan_idx:04d}",
                            evidence={
                                "unique_senders": max_in,
                                "forward_ratio": round(fwd_ratio, 4),
                                "merchant_guard_applied": True,
                                "first_flag_ts": in_flag_ts,
                            },
                            txn_ids=in_tids,
                        )
                    )

        # ------------------------------------------------------------------
        # Case B: Fan-out with salary regularity guard
        # ------------------------------------------------------------------
        if max_out >= fan_out_min:
            out_amts = np.array([x[2] for x in outs], dtype=float)
            out_ts = np.array([x[0] for x in outs], dtype=float)
            out_cv = float(np.std(out_amts) / max(np.mean(out_amts), 1e-6)) if len(out_amts) > 1 else 0.0
            span_hours = (out_ts[-1] - out_ts[0]) / 3600.0 if len(out_ts) > 1 else 0.0
            pct_out_own = float(p_row.get("pct_unique_recipients", 50.0))

            # Salary guard: declared salary employer OR regular payroll burst with near-equal amounts and no pass-through
            is_salary_like = (
                acc_type == "salary_employer"
                or (total_in == 0.0 and span_hours <= 6.0 and out_cv <= 0.25)
            )
            if is_salary_like and pct_out_own <= 95.0:
                continue
            if total_in == 0.0 and out_cv <= 0.25 and span_hours <= 12.0:
                continue

            # Only emit fan_out if not already captured as a mule_hub above
            if not (max_in >= fan_in_min and fwd_ratio >= 0.45):
                fan_idx += 1
                strength = min(0.85, round(0.45 + 0.25 * min(1.0, max_out / 30.0), 4))
                detections.append(
                    Detection(
                        detector="fan_out",
                        accounts=[acc_id],
                        strength=strength,
                        group_id=f"fan_out_{fan_idx:04d}",
                        evidence={
                            "unique_recipients": max_out,
                            "total_outflow": round(total_out, 2),
                            "first_flag_ts": out_flag_ts,
                        },
                        txn_ids=out_tids,
                    )
                )

    return detections
