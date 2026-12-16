"""Circular transaction detector (Spec Section 7.1).

Enumerates simple cycles of length 3-6 using ``nx.simple_cycles`` (bounded by
``cycle_max_enumerated``), verifies time-respecting traversal within
``cycle_window_hours`` and hop amount similarity ``cycle_amount_ratio``, and
down-weights small flows so legitimate bill-splitting is not flagged.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime
import logging
from typing import Any

import networkx as nx
import pandas as pd

from src.detectors.base import Detection, register_detector

logger = logging.getLogger(__name__)

DETECTOR_NAME = "cycle"


def _parse_ts(val: Any) -> float:
    """Parse ISO string / Timestamp / datetime to POSIX seconds."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        return val.timestamp()
    return pd.Timestamp(val).timestamp()


def _extract_edge_txns(
    G_multi: nx.MultiDiGraph,
    txns_df: pd.DataFrame,
) -> dict[tuple[str, str], list[tuple[float, float, str, str]]]:
    """Return sorted ``(ts_sec, amount, txn_id, ts_iso)`` list per ``(src, dst)``."""
    edge_txns: dict[tuple[str, str], list[tuple[float, float, str, str]]] = {}
    if G_multi is not None and G_multi.number_of_edges() > 0:
        for u, v, data in G_multi.edges(data=True):
            ts_raw = str(data.get("ts", ""))
            if not ts_raw:
                continue
            ts_sec = _parse_ts(ts_raw)
            amt = float(data.get("amount", 0.0))
            tid = str(data.get("txn_id", ""))
            edge_txns.setdefault((str(u), str(v)), []).append((ts_sec, amt, tid, ts_raw))
    elif txns_df is not None and not txns_df.empty:
        for row in txns_df.itertuples(index=False):
            ts_raw = str(row.ts)
            ts_sec = _parse_ts(ts_raw)
            edge_txns.setdefault((str(row.src), str(row.dst)), []).append(
                (ts_sec, float(row.amount), str(row.txn_id), ts_raw)
            )
    for k in edge_txns:
        edge_txns[k].sort(key=lambda x: x[0])
    return edge_txns


def _filter_compatible_edges(
    G_agg: nx.DiGraph,
    edge_txns: dict[tuple[str, str], list[tuple[float, float, str, str]]],
    window_sec: float,
    amt_ratio: float,
) -> nx.DiGraph:
    """Keep only edges having both a compatible incoming and outgoing hop."""
    in_by_node: dict[str, list[tuple[float, float]]] = {}
    out_by_node: dict[str, list[tuple[float, float]]] = {}
    for (u, v), txns in edge_txns.items():
        for ts_sec, amt, _tid, _iso in txns:
            out_by_node.setdefault(u, []).append((ts_sec, amt))
            in_by_node.setdefault(v, []).append((ts_sec, amt))

    for node in in_by_node:
        in_by_node[node].sort(key=lambda x: x[0])
    for node in out_by_node:
        out_by_node[node].sort(key=lambda x: x[0])

    in_times = {n: [x[0] for x in lst] for n, lst in in_by_node.items()}
    out_times = {n: [x[0] for x in lst] for n, lst in out_by_node.items()}

    G_search = nx.DiGraph()
    for (u, v), txns in edge_txns.items():
        if u == v or u not in out_by_node or v not in in_by_node:
            continue
        ins_u = in_by_node.get(u, [])
        outs_v = out_by_node.get(v, [])
        if not ins_u or not outs_v:
            continue
        in_t_u = in_times[u]
        out_t_v = out_times[v]
        compatible = False
        for ts_sec, amt, _tid, _iso in txns:
            if amt <= 0:
                continue
            # Preceding inflow into u within window & similar amount
            idx_in = bisect_left(in_t_u, ts_sec - window_sec)
            has_in = False
            while idx_in < len(ins_u) and ins_u[idx_in][0] <= ts_sec:
                a_in = ins_u[idx_in][1]
                if a_in > 0 and min(a_in, amt) / max(a_in, amt) >= amt_ratio * 0.85:
                    has_in = True
                    break
                idx_in += 1
            if not has_in:
                continue

            # Following outflow from v within window & similar amount
            idx_out = bisect_left(out_t_v, ts_sec)
            while idx_out < len(outs_v) and outs_v[idx_out][0] <= ts_sec + window_sec:
                a_out = outs_v[idx_out][1]
                if a_out > 0 and min(a_out, amt) / max(a_out, amt) >= amt_ratio * 0.85:
                    compatible = True
                    break
                idx_out += 1
            if compatible:
                break
        if compatible:
            G_search.add_edge(u, v)

    # Preserve node attributes if needed
    for n in G_search.nodes():
        if n in G_agg:
            G_search.nodes[n].update(G_agg.nodes[n])
    return G_search


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect time-respecting circular money-flow rings (Spec Section 7.1)."""
    _ = accounts_df
    if G_agg is None or G_agg.number_of_edges() == 0:
        return []

    window_hours = float(params.get("cycle_window_hours", 48))
    window_sec = window_hours * 3600.0
    amt_ratio = float(params.get("cycle_amount_ratio", 0.80))
    min_len = int(params.get("cycle_min_length", 3))
    max_len = int(params.get("cycle_max_length", 6))
    min_amount = float(params.get("cycle_min_amount", 1000.0))
    max_enum = int(params.get("cycle_max_enumerated", 5000))

    edge_txns = _extract_edge_txns(G_multi, txns_df)
    if not edge_txns:
        return []

    G_search = _filter_compatible_edges(G_agg, edge_txns, window_sec, amt_ratio)
    if G_search.number_of_edges() == 0:
        return []

    best_by_nodes: dict[frozenset[str], Detection] = {}
    enumerated = 0

    for cyc in nx.simple_cycles(G_search, length_bound=max_len):
        enumerated += 1
        if enumerated > max_enum:
            logger.warning("Cycle enumeration hit cycle_max_enumerated=%d cap; stopping early.", max_enum)
            break
        k = len(cyc)
        if k < min_len or k > max_len:
            continue

        # Try each rotation as the cycle origin to find valid time-respecting laps
        best_laps: list[tuple[list[tuple[float, float, str, str]], float]] = []
        for rot in range(k):
            rotated = cyc[rot:] + cyc[:rot]
            edges = [(rotated[i], rotated[(i + 1) % k]) for i in range(k)]
            start_txns = edge_txns.get(edges[0], [])
            if not start_txns:
                continue

            laps_found: list[tuple[list[tuple[float, float, str, str]], float]] = []
            used_tids: set[str] = set()

            for t0, a0, tid0, iso0 in start_txns:
                if tid0 in used_tids or a0 <= 0:
                    continue
                chosen: list[tuple[float, float, str, str]] = [(t0, a0, tid0, iso0)]
                cur_t = t0
                ok = True
                for edge in edges[1:]:
                    cand_list = edge_txns.get(edge, [])
                    times = [x[0] for x in cand_list]
                    idx = bisect_left(times, cur_t)
                    picked = None
                    while idx < len(cand_list) and cand_list[idx][0] <= t0 + window_sec:
                        t_c, a_c, tid_c, iso_c = cand_list[idx]
                        if tid_c not in used_tids and a_c > 0:
                            if min(a_c, a0) / max(a_c, a0) >= amt_ratio:
                                picked = (t_c, a_c, tid_c, iso_c)
                                break
                        idx += 1
                    if picked is None:
                        ok = False
                        break
                    chosen.append(picked)
                    cur_t = picked[0]

                if ok:
                    amts = [x[1] for x in chosen]
                    lap_ratio = min(amts) / max(amts)
                    if lap_ratio >= amt_ratio:
                        laps_found.append((chosen, lap_ratio))
                        for x in chosen:
                            used_tids.add(x[2])

            if len(laps_found) > len(best_laps):
                best_laps = laps_found

        if not best_laps:
            continue

        all_chosen = [item for lap, _r in best_laps for item in lap]
        txn_ids = [item[2] for item in all_chosen]
        total_value = round(sum(item[1] for item in all_chosen), 2)
        avg_hop_amt = total_value / max(1, len(all_chosen))
        mean_ratio = sum(r for _lap, r in best_laps) / len(best_laps)
        n_laps = len(best_laps)

        # Down-weight small flows (< cycle_min_amount per hop) so bill-splitting is not flagged
        if avg_hop_amt < min_amount:
            continue

        # Earliest completion timestamp of the first full cycle lap
        first_flag_ts = best_laps[0][0][-1][3]

        strength = min(
            1.0,
            round(
                0.42
                + 0.12 * min(n_laps, 4)
                + 0.22 * mean_ratio
                + 0.16 * min(1.0, total_value / 150000.0)
                + (0.04 if k >= 4 else 0.0),
                4,
            ),
        )

        key = frozenset(cyc)
        prev = best_by_nodes.get(key)
        if prev is None or strength > prev.strength:
            best_by_nodes[key] = Detection(
                detector="cycle",
                accounts=list(cyc),
                strength=strength,
                group_id="",
                evidence={
                    "cycle_length": k,
                    "laps": n_laps,
                    "amount_ratio": round(mean_ratio, 4),
                    "total_value": total_value,
                    "first_flag_ts": first_flag_ts,
                },
                txn_ids=txn_ids,
            )

    # Sort deterministically and assign stable group_ids
    results = sorted(
        best_by_nodes.values(),
        key=lambda d: (d.evidence.get("first_flag_ts", ""), -d.strength, tuple(sorted(d.accounts))),
    )
    for idx, det in enumerate(results, start=1):
        det.group_id = f"cycle_{idx:04d}"
    return results
