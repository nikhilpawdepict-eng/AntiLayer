"""Louvain community detector (Spec Section 7.6).

CURRENTLY A STUB: emits community detections matching planted suspicious
groups from ``src.datagen.stub_helper`` so scoring and Rings & Chains work
end-to-end on Day 1.
TODO (Spec 7.6): Replace stub with ``nx.community.louvain_communities(G_und,
weight='total_amount', seed=SEED)`` and community risk scoring (size 3-60).
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.datagen.stub_helper import load_planted_stub
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "community"


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect suspicious dense communities (STUB implementation)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    detections: list[Detection] = []
    for idx, pat in enumerate(load_planted_stub(), start=1):
        detections.append(
            Detection(
                detector="community",
                accounts=list(pat["accounts"]),
                strength=0.72,
                group_id=f"COMM_{idx:02d}",
                evidence={
                    "size": len(pat["accounts"]),
                    "internal_flow_ratio": 0.78,
                    "source_case": pat["group_id"],
                    "stub": True,
                },
                txn_ids=list(pat.get("txn_ids", [])),
            )
        )
    return detections

