"""Multi-hop layering path detector (Spec Section 7.4).

CURRENTLY A STUB: reads planted layering chains from ``src.datagen.stub_helper``.
TODO (Spec 7.4): Replace stub with time-respecting DFS/BFS from source-like
accounts up to ``max_hops``, per-hop retention [0.85, 1.0], and deduplication.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.datagen.stub_helper import load_planted_stub
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "layering_path"


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect multi-hop layering chains (STUB implementation)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    detections: list[Detection] = []
    for pat in load_planted_stub():
        if pat.get("detector") != "layering_path":
            continue
        evidence = dict(pat.get("evidence", {}))
        evidence["first_flag_ts"] = pat.get("first_flag_ts", "")
        evidence["stub"] = True
        detections.append(
            Detection(
                detector="layering_path",
                accounts=list(pat["accounts"]),
                strength=float(pat["strength"]),
                group_id=str(pat["group_id"]),
                evidence=evidence,
                txn_ids=list(pat.get("txn_ids", [])),
            )
        )
    return detections

