"""Risk propagation module (Spec Section 7.7).

Propagates risk iteratively from high-confidence seed accounts along
flow-weighted edges with decay, hop limits, a contribution cap, and
merchant/salary guards so legitimate hubs are not inflated by proximity.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "propagation"


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Registry hook for propagation (computed post-detection in scoring)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    return []


def compute_propagated_risk(
    G_agg: nx.DiGraph,
    seed_strengths: dict[str, float],
    accounts_df: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, float]:
    """Iterative flow-weighted risk propagation in ``[0.0, prop_cap]`` (Spec 7.7)."""
    if G_agg is None or G_agg.number_of_nodes() == 0:
        return {}

    seed_threshold = float(params.get("seed_threshold", 0.60))
    decay = float(params.get("prop_decay", 0.50))
    max_hops = int(params.get("prop_max_hops", 2))
    iterations = int(params.get("prop_iterations", 5))
    prop_cap = float(params.get("prop_cap", 0.30))
    merch_cap = float(params.get("merchant_forward_cap", 0.30))

    acc_types: dict[str, str] = {}
    if accounts_df is not None and not accounts_df.empty:
        for row in accounts_df.itertuples(index=False):
            acc_types[str(row.account_id)] = str(getattr(row, "account_type", "individual"))

    # Precompute bidirectional flow weights per node: weight = edge_flow / node_total_flow
    flow_nbrs: dict[str, list[tuple[str, float]]] = {}
    protected: set[str] = set()

    for n in G_agg.nodes():
        sn = str(n)
        ndata = G_agg.nodes[n]
        acc_type = acc_types.get(sn, str(ndata.get("account_type", "individual")))
        in_a = float(ndata.get("in_amount", 0.0))
        out_a = float(ndata.get("out_amount", 0.0))
        fwd = (out_a / in_a) if in_a > 0 else 0.0

        if acc_type == "salary_employer":
            protected.add(sn)
        elif acc_type == "merchant" and fwd < merch_cap:
            protected.add(sn)

        nbr_flow: dict[str, float] = {}
        for _, v, edata in G_agg.out_edges(n, data=True):
            sv = str(v)
            nbr_flow[sv] = nbr_flow.get(sv, 0.0) + float(edata.get("total_amount", 0.0))
        for u, _, edata in G_agg.in_edges(n, data=True):
            su = str(u)
            nbr_flow[su] = nbr_flow.get(su, 0.0) + float(edata.get("total_amount", 0.0))

        total_flow = sum(nbr_flow.values())
        if total_flow > 0:
            flow_nbrs[sn] = [(nbr, amt / total_flow) for nbr, amt in nbr_flow.items() if amt > 0]
        else:
            flow_nbrs[sn] = []

    # Seeds >= seed_threshold and hop distance tracking (<= max_hops)
    seeds: dict[str, float] = {}
    hop_dist: dict[str, int] = {}
    for node, strength in seed_strengths.items():
        sn = str(node)
        if strength >= seed_threshold and sn in G_agg and sn not in protected:
            seeds[sn] = float(strength)
            hop_dist[sn] = 0

    if not seeds:
        return {str(n): 0.0 for n in G_agg.nodes()}

    # BFS hop distances from seed set up to max_hops
    frontier = list(seeds.keys())
    for dist in range(1, max_hops + 1):
        next_frontier: list[str] = []
        for u in frontier:
            for v, _w in flow_nbrs.get(u, []):
                if v not in hop_dist and v not in protected:
                    hop_dist[v] = dist
                    next_frontier.append(v)
        frontier = next_frontier

    risk: dict[str, float] = {str(n): seeds.get(str(n), 0.0) for n in G_agg.nodes()}
    for _ in range(iterations):
        next_risk: dict[str, float] = dict(risk)
        for node in G_agg.nodes():
            sn = str(node)
            if sn in protected or sn not in hop_dist:
                continue
            incoming = 0.0
            for nbr, share in flow_nbrs.get(sn, []):
                incoming += decay * share * risk.get(nbr, 0.0)
            base_seed = seeds.get(sn, 0.0)
            next_risk[sn] = max(base_seed, min(1.0, incoming))
        risk = next_risk

    # Return capped propagated contribution for non-seed / neighbour influence
    propagated: dict[str, float] = {}
    for n in G_agg.nodes():
        sn = str(n)
        if sn in protected:
            propagated[sn] = 0.0
        elif sn in seeds:
            # Seeds keep propagated contribution only from neighbours, capped at prop_cap
            nbr_contrib = sum(decay * share * risk.get(nbr, 0.0) for nbr, share in flow_nbrs.get(sn, []))
            propagated[sn] = round(min(prop_cap, nbr_contrib), 4)
        else:
            propagated[sn] = round(min(prop_cap, risk.get(sn, 0.0)), 4)

    return propagated
