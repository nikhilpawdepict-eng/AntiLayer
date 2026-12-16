"""Money Replay frame builder (SPEC_ADDENDUM.md Section B).

Prepares chronological transaction steps, cumulative metrics, node layout,
and ``first_flag_ts`` markers for Plotly animation and slider scrubbing.
"""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import pandas as pd

import config
from src.detectors.base import Detection


def list_replayable_cases(detections: list[Detection]) -> list[dict[str, Any]]:
    """Return replayable fraud cases ordered cleanly for the UI dropdown."""
    case_types = {"cycle", "mule_hub", "layering_path", "structuring"}
    seen: dict[str, dict[str, Any]] = {}
    for det in detections:
        if det.detector not in case_types:
            continue
        if det.group_id not in seen:
            seen[det.group_id] = {
                "case_id": det.group_id,
                "detector": det.detector,
                "accounts": list(det.accounts),
                "txn_ids": list(det.txn_ids),
                "first_flag_ts": str(det.evidence.get("first_flag_ts", "")),
                "strength": float(det.strength),
            }
    return sorted(seen.values(), key=lambda c: c["case_id"])


def build_replay_frames(
    case_id: str,
    detections: list[Detection],
    txns_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    max_nodes: int = int(config.THRESHOLDS["replay_max_nodes"]),
) -> dict[str, Any]:
    """Build frame-by-frame replay data for ``case_id`` (Addendum B).

    Guarantees:
    - Frame count equals the number of distinct timestamps in the case's txns.
    - The last frame includes all of the case's transactions.
    """
    matching = [d for d in detections if d.group_id == case_id]
    if not matching:
        return {
            "case_id": case_id,
            "frames": [],
            "positions": {},
            "first_flag_ts": "",
            "total_txns": 0,
            "node_bands": {},
        }

    case_txn_ids: set[str] = set()
    case_accounts: set[str] = set()
    first_flag_ts = ""
    for det in matching:
        case_txn_ids.update(det.txn_ids)
        case_accounts.update(det.accounts)
        if det.evidence.get("first_flag_ts") and not first_flag_ts:
            first_flag_ts = str(det.evidence["first_flag_ts"])

    if case_txn_ids:
        sub = txns_df[txns_df["txn_id"].isin(case_txn_ids)].copy()
    else:
        sub = txns_df[
            txns_df["src"].isin(case_accounts) & txns_df["dst"].isin(case_accounts)
        ].copy()

    sub = sub.sort_values("ts").reset_index(drop=True)
    if sub.empty:
        return {
            "case_id": case_id,
            "frames": [],
            "positions": {},
            "first_flag_ts": first_flag_ts,
            "total_txns": 0,
            "node_bands": {},
        }

    # Cap nodes at max_nodes while keeping all core case accounts
    involved_nodes = list(dict.fromkeys(list(case_accounts) + sub["src"].tolist() + sub["dst"].tolist()))
    if len(involved_nodes) > max_nodes:
        keep_nodes = set(involved_nodes[:max_nodes])
        sub = sub[sub["src"].isin(keep_nodes) & sub["dst"].isin(keep_nodes)].copy()
        involved_nodes = [n for n in involved_nodes if n in keep_nodes]

    # Deterministic spring/circular layout
    g_layout = nx.DiGraph()
    for n in involved_nodes:
        g_layout.add_node(n)
    for row in sub.itertuples(index=False):
        g_layout.add_edge(str(row.src), str(row.dst))

    if len(involved_nodes) <= 6:
        raw_pos = {
            n: (math.cos(2 * math.pi * i / len(involved_nodes)), math.sin(2 * math.pi * i / len(involved_nodes)))
            for i, n in enumerate(involved_nodes)
        }
    else:
        raw_pos = nx.spring_layout(g_layout, seed=config.SEED)

    positions: dict[str, tuple[float, float]] = {
        str(k): (float(v[0]), float(v[1])) for k, v in raw_pos.items()
    }

    band_map = scores_df.set_index("account_id")["band"].to_dict() if not scores_df.empty else {}
    node_bands = {n: str(band_map.get(n, "Low")) for n in involved_nodes}

    sub["ts_dt"] = pd.to_datetime(sub["ts"])
    t0 = sub["ts_dt"].iloc[0]
    distinct_ts = sorted(sub["ts"].unique().tolist())

    frames: list[dict[str, Any]] = []
    for step_idx, ts_val in enumerate(distinct_ts):
        cum_df = sub[sub["ts"] <= ts_val]
        touched = sorted(set(cum_df["src"].tolist()) | set(cum_df["dst"].tolist()))
        elapsed_min = round((pd.Timestamp(ts_val) - t0).total_seconds() / 60.0, 1)
        frames.append(
            {
                "step": step_idx + 1,
                "ts": str(ts_val),
                "elapsed_minutes": elapsed_min,
                "moved_so_far": round(float(cum_df["amount"].sum()), 2),
                "accounts_touched": len(touched),
                "touched_nodes": touched,
                "txn_count": len(cum_df),
                "edges": cum_df[["txn_id", "ts", "src", "dst", "amount", "channel"]].to_dict("records"),
                "alert_triggered": bool(first_flag_ts and str(ts_val) >= first_flag_ts),
            }
        )

    return {
        "case_id": case_id,
        "frames": frames,
        "positions": positions,
        "first_flag_ts": first_flag_ts,
        "total_txns": len(sub),
        "node_bands": node_bands,
    }

