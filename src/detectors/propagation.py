"""Risk propagation module (Spec Section 7.7).

CURRENTLY A STUB: provides a lightweight 1-hop stub propagation helper and
registers an empty ``detect`` hook so module discovery stays uniform.
TODO (Spec 7.7): Implement full iterative weighted-flow propagation with
decay=0.5, max_hops=2, 5 iterations, prop_cap=0.3, and merchant/salary guards.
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
    """Registry hook for propagation (computed post-detection in scoring/pipeline)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    return []


def compute_propagated_risk(
    G_agg: nx.DiGraph,
    seed_strengths: dict[str, float],
    accounts_df: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, float]:
    """Compute per-account propagated risk in ``[0.0, 1.0]`` (STUB).

    TODO (Spec 7.7): Replace with iterative weighted-flow propagation and
    merchant/salary guards.
    """
    _ = accounts_df
    seed_threshold = float(params.get("seed_threshold", 0.60))
    prop_cap = float(params.get("prop_cap", 0.30))
    decay = float(params.get("prop_decay", 0.50))

    propagated: dict[str, float] = {str(n): 0.0 for n in G_agg.nodes()}
    for node, strength in seed_strengths.items():
        if strength < seed_threshold or node not in G_agg:
            continue
        for nbr in set(G_agg.successors(node)) | set(G_agg.predecessors(node)):
            if str(G_agg.nodes[nbr].get("account_type", "")) in {"merchant", "salary_employer"}:
                continue
            propagated[nbr] = min(prop_cap, max(propagated[nbr], round(strength * decay * 0.4, 4)))
    return propagated

