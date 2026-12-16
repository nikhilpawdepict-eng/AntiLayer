"""Louvain community detector (Spec Section 7.6).

Runs ``nx.community.louvain_communities`` on the undirected weighted
projection of ``G_agg``, filters to communities of size ``comm_min_size`` to
``comm_max_size`` (ignoring giant components), and scores each community by
internal-flow ratio, edge density, mean pass-through, and new-account share.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

import config
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "community"


def _build_undirected(G_agg: nx.DiGraph) -> nx.Graph:
    G_und = nx.Graph()
    for n, attrs in G_agg.nodes(data=True):
        G_und.add_node(n, **attrs)
    for u, v, data in G_agg.edges(data=True):
        amt = float(data.get("total_amount", 0.0))
        if G_und.has_edge(u, v):
            G_und[u][v]["total_amount"] += amt
        else:
            G_und.add_edge(u, v, total_amount=amt)
    return G_und


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect suspicious dense communities via Louvain (Spec Section 7.6)."""
    _ = (G_multi, accounts_df)
    if G_agg is None or G_agg.number_of_edges() == 0:
        return []

    min_size = int(params.get("comm_min_size", 3))
    max_size = int(params.get("comm_max_size", 60))

    G_und = _build_undirected(G_agg)
    if G_und.number_of_edges() == 0:
        return []

    raw_comms = nx.community.louvain_communities(G_und, weight="total_amount", seed=config.SEED)

    # Determine window end for new-account share calculation
    max_ts = pd.to_datetime(txns_df["ts"]).max() if txns_df is not None and not txns_df.empty else None
    new_days = int(params.get("new_account_days", 30))

    candidates: list[dict[str, Any]] = []
    for comm in raw_comms:
        n = len(comm)
        if n < min_size or n > max_size:
            continue

        comm_set = set(comm)
        internal_vol = 0.0
        total_incident_vol = 0.0
        internal_tids: list[str] = []
        internal_ts_list: list[str] = []
        internal_edges = 0

        for u in comm_set:
            for v, edata in G_agg[u].items():
                amt = float(edata.get("total_amount", 0.0))
                total_incident_vol += amt
                if v in comm_set:
                    internal_vol += amt
                    internal_edges += 1
                    internal_tids.extend(edata.get("txn_ids", []))
                    if edata.get("first_ts"):
                        internal_ts_list.append(str(edata["first_ts"]))
            for p, _, edata in G_agg.in_edges(u, data=True):
                if p not in comm_set:
                    total_incident_vol += float(edata.get("total_amount", 0.0))

        if internal_edges == 0 or total_incident_vol <= 0:
            continue

        internal_flow_ratio = internal_vol / total_incident_vol
        sub_und = G_und.subgraph(comm_set)
        density = nx.density(sub_und)

        pass_ratios: list[float] = []
        new_count = 0
        for u in comm_set:
            ndata = G_agg.nodes[u]
            in_a = float(ndata.get("in_amount", 0.0))
            out_a = float(ndata.get("out_amount", 0.0))
            if in_a > 0:
                pass_ratios.append(min(1.0, out_a / in_a))
            acc_type = str(ndata.get("account_type", ""))
            created = str(ndata.get("created_date", ""))
            is_new = acc_type == "new_individual"
            if not is_new and max_ts is not None and created:
                try:
                    age_days = (max_ts - pd.Timestamp(created)).days
                    is_new = age_days <= new_days
                except (ValueError, TypeError):
                    pass
            if is_new:
                new_count += 1

        mean_pass = sum(pass_ratios) / len(pass_ratios) if pass_ratios else 0.0
        new_share = new_count / n

        # Normalised combination of community suspicion indicators
        strength = min(
            1.0,
            round(
                0.35 * internal_flow_ratio
                + 0.25 * min(1.0, density * 1.5)
                + 0.25 * mean_pass
                + 0.25 * new_share,
                4,
            ),
        )

        # Require meaningful internal concentration or new-account pass-through
        if strength < 0.35:
            continue

        first_flag_ts = min(internal_ts_list) if internal_ts_list else ""
        candidates.append(
            {
                "accounts": sorted(str(a) for a in comm_set),
                "strength": strength,
                "txn_ids": internal_tids,
                "evidence": {
                    "size": n,
                    "internal_flow_ratio": round(internal_flow_ratio, 4),
                    "density": round(float(density), 4),
                    "mean_pass_through": round(mean_pass, 4),
                    "new_account_share": round(new_share, 4),
                    "internal_volume": round(internal_vol, 2),
                    "first_flag_ts": first_flag_ts,
                },
            }
        )

    candidates.sort(key=lambda c: (-c["strength"], -c["evidence"]["internal_volume"], tuple(c["accounts"])))
    detections: list[Detection] = []
    for idx, c in enumerate(candidates, start=1):
        detections.append(
            Detection(
                detector="community",
                accounts=c["accounts"],
                strength=c["strength"],
                group_id=f"comm_{idx:04d}",
                evidence=c["evidence"],
                txn_ids=c["txn_ids"],
            )
        )
    return detections
