"""Multi-hop layering path detector (Spec Section 7.4).

Runs time-respecting DFS from source-like accounts up to ``max_hops``,
checking per-hop time window (``hop_window_minutes``), per-hop retention
(``[hop_retention_min, hop_retention_max]``), and cumulative retention
(``cum_retention_min``), then de-duplicates overlapping bursts/forks.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime
from typing import Any

import networkx as nx
import pandas as pd

from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "layering_path"


def _parse_ts(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        return val.timestamp()
    return pd.Timestamp(val).timestamp()


def _build_node_txns(
    G_multi: nx.MultiDiGraph,
    txns_df: pd.DataFrame,
) -> tuple[
    dict[str, list[tuple[float, str, float, str, str]]],
    dict[str, list[tuple[float, float]]],
]:
    """Return sorted outgoing and incoming txn lists per account."""
    out_txns: dict[str, list[tuple[float, str, float, str, str]]] = {}
    in_txns: dict[str, list[tuple[float, float]]] = {}

    if G_multi is not None and G_multi.number_of_edges() > 0:
        for u, v, data in G_multi.edges(data=True):
            ts_raw = str(data.get("ts", ""))
            if not ts_raw:
                continue
            ts_sec = _parse_ts(ts_raw)
            amt = float(data.get("amount", 0.0))
            tid = str(data.get("txn_id", ""))
            su, sv = str(u), str(v)
            out_txns.setdefault(su, []).append((ts_sec, sv, amt, tid, ts_raw))
            in_txns.setdefault(sv, []).append((ts_sec, amt))
    elif txns_df is not None and not txns_df.empty:
        for row in txns_df.itertuples(index=False):
            ts_raw = str(row.ts)
            ts_sec = _parse_ts(ts_raw)
            amt = float(row.amount)
            su, sv = str(row.src), str(row.dst)
            out_txns.setdefault(su, []).append((ts_sec, sv, amt, str(row.txn_id), ts_raw))
            in_txns.setdefault(sv, []).append((ts_sec, amt))

    for k in out_txns:
        out_txns[k].sort(key=lambda x: x[0])
    for k in in_txns:
        in_txns[k].sort(key=lambda x: x[0])
    return out_txns, in_txns


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect multi-hop rapid layering chains (Spec Section 7.4)."""
    _ = accounts_df
    if G_agg is None or G_agg.number_of_edges() == 0:
        return []

    max_hops = int(params.get("max_hops", 7))
    min_hops = int(params.get("min_path_hops", 4))
    hop_window_sec = float(params.get("hop_window_minutes", 60)) * 60.0
    hop_ret_min = float(params.get("hop_retention_min", 0.85))
    hop_ret_max = float(params.get("hop_retention_max", 1.00))
    cum_ret_min = float(params.get("cum_retention_min", 0.60))

    out_txns, in_txns = _build_node_txns(G_multi, txns_df)
    if not out_txns:
        return []

    out_times = {u: [x[0] for x in lst] for u, lst in out_txns.items()}
    in_times = {v: [x[0] for x in lst] for v, lst in in_txns.items()}

    # Identify source-like accounts (Spec 7.4)
    small_graph = G_agg.number_of_nodes() <= 50
    source_nodes: list[str] = []
    for node in G_agg.nodes():
        s_node = str(node)
        if s_node not in out_txns:
            continue
        if small_graph:
            source_nodes.append(s_node)
            continue
        ndata = G_agg.nodes[node]
        in_amt = float(ndata.get("in_amount", 0.0))
        out_amt = float(ndata.get("out_amount", 0.0))
        u_in = int(ndata.get("unique_in", 0))
        if in_amt <= 0.0 or out_amt >= in_amt * 0.85 or u_in >= 3:
            source_nodes.append(s_node)

    raw_paths: list[dict[str, Any]] = []

    def _has_compatible_upstream(node: str, ts_sec: float, amt: float) -> bool:
        ins = in_txns.get(node, [])
        if not ins or amt <= 0:
            return False
        t_list = in_times[node]
        idx = bisect_left(t_list, ts_sec - hop_window_sec)
        while idx < len(ins) and ins[idx][0] <= ts_sec:
            in_amt = ins[idx][1]
            if in_amt > 0 and hop_ret_min <= (amt / in_amt) <= hop_ret_max:
                return True
            idx += 1
        return False

    def _dfs(
        cur_node: str,
        cur_ts: float,
        cur_amt: float,
        start_amt: float,
        start_ts: float,
        path_nodes: list[str],
        path_tids: list[str],
        path_ts: list[str],
        hop_ratios: list[float],
    ) -> None:
        hops_done = len(path_tids)
        if hops_done >= min_hops:
            cum_ret = cur_amt / max(start_amt, 1e-6)
            total_dur_min = max(1.0, (cur_ts - start_ts) / 60.0)
            avg_hop_min = total_dur_min / hops_done
            speed_score = max(0.0, 1.0 - avg_hop_min / max(1.0, hop_window_sec / 60.0))
            consistency = 1.0 - (max(hop_ratios) - min(hop_ratios)) if hop_ratios else 1.0
            strength = min(
                1.0,
                round(
                    0.46
                    + 0.055 * min(hops_done, max_hops)
                    + 0.22 * min(1.0, cum_ret)
                    + 0.14 * speed_score
                    + 0.08 * max(0.0, consistency),
                    4,
                ),
            )
            raw_paths.append(
                {
                    "accounts": list(path_nodes),
                    "txn_ids": list(path_tids),
                    "hops": hops_done,
                    "cum_retention": round(cum_ret, 4),
                    "start_ts": start_ts,
                    "first_flag_ts": path_ts[min_hops - 1],
                    "duration_min": round(total_dur_min, 1),
                    "strength": strength,
                }
            )

        if hops_done >= max_hops:
            return

        cands = out_txns.get(cur_node, [])
        if not cands:
            return
        t_list = out_times[cur_node]
        idx = bisect_left(t_list, cur_ts)
        while idx < len(cands) and cands[idx][0] <= cur_ts + hop_window_sec:
            nxt_ts, nxt_node, nxt_amt, nxt_tid, nxt_iso = cands[idx]
            idx += 1
            if nxt_node in path_nodes or nxt_amt <= 0 or cur_amt <= 0:
                continue
            hop_ret = nxt_amt / cur_amt
            cum_ret = nxt_amt / start_amt
            if hop_ret_min <= hop_ret <= hop_ret_max and cum_ret >= cum_ret_min:
                _dfs(
                    cur_node=nxt_node,
                    cur_ts=nxt_ts,
                    cur_amt=nxt_amt,
                    start_amt=start_amt,
                    start_ts=start_ts,
                    path_nodes=path_nodes + [nxt_node],
                    path_tids=path_tids + [nxt_tid],
                    path_ts=path_ts + [nxt_iso],
                    hop_ratios=hop_ratios + [hop_ret],
                )

    for src in source_nodes:
        for t0, dst0, amt0, tid0, iso0 in out_txns[src]:
            if amt0 < 1000.0 and not small_graph:
                continue
            if dst0 == src:
                continue
            # Avoid redundant mid-chain starts when an upstream hop exists
            if not small_graph and int(G_agg.nodes[src].get("unique_in", 0)) < 3:
                if _has_compatible_upstream(src, t0, amt0):
                    continue
            _dfs(
                cur_node=dst0,
                cur_ts=t0,
                cur_amt=amt0,
                start_amt=amt0,
                start_ts=t0,
                path_nodes=[src, dst0],
                path_tids=[tid0],
                path_ts=[iso0],
                hop_ratios=[],
            )

    if not raw_paths:
        return []

    # De-duplicate overlapping paths/bursts by Jaccard/containment overlap >= 0.60
    raw_paths.sort(key=lambda p: (p["strength"], p["hops"]), reverse=True)
    clusters: list[dict[str, Any]] = []

    for cand in raw_paths:
        cand_set = set(cand["accounts"])
        matched = None
        for cl in clusters:
            cl_set = cl["node_set"]
            overlap = len(cand_set & cl_set) / max(1, min(len(cand_set), len(cl_set)))
            if overlap >= 0.60:
                matched = cl
                break
        if matched is None:
            clusters.append(
                {
                    "rep": cand,
                    "node_set": set(cand["accounts"]),
                    "accounts_ordered": list(cand["accounts"]),
                    "txn_ids": list(cand["txn_ids"]),
                    "txn_set": set(cand["txn_ids"]),
                    "first_flag_ts": cand["first_flag_ts"],
                }
            )
        else:
            for acc in cand["accounts"]:
                if acc not in matched["node_set"]:
                    matched["node_set"].add(acc)
                    matched["accounts_ordered"].append(acc)
            for tid in cand["txn_ids"]:
                if tid not in matched["txn_set"]:
                    matched["txn_set"].add(tid)
                    matched["txn_ids"].append(tid)
            if cand["first_flag_ts"] < matched["first_flag_ts"]:
                matched["first_flag_ts"] = cand["first_flag_ts"]

    clusters.sort(key=lambda c: (c["first_flag_ts"], -c["rep"]["strength"]))
    detections: list[Detection] = []
    for idx, cl in enumerate(clusters, start=1):
        rep = cl["rep"]
        detections.append(
            Detection(
                detector="layering_path",
                accounts=cl["accounts_ordered"],
                strength=float(rep["strength"]),
                group_id=f"chain_{idx:04d}",
                evidence={
                    "hops": int(rep["hops"]),
                    "path": rep["accounts"],
                    "cumulative_retention": float(rep["cum_retention"]),
                    "duration_min": float(rep["duration_min"]),
                    "first_flag_ts": cl["first_flag_ts"],
                },
                txn_ids=cl["txn_ids"],
            )
        )
    return detections
