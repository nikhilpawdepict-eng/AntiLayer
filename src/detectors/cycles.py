"""Circular transaction detector (Spec Section 7.1).

CURRENTLY A STUB: reads planted circular rings from ``src.datagen.stub_helper``.
TODO (Spec 7.1): Replace stub with ``nx.simple_cycles(G_agg, length_bound=6)``,
time-respecting traversal within ``cycle_window_hours``, amount similarity
check, and down-weighting of small/2-cycle flows.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.datagen.stub_helper import load_planted_stub
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "cycle"


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect circular money-flow rings (STUB implementation)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    detections: list[Detection] = []
    for pat in load_planted_stub():
        if pat.get("detector") != "cycle":
            continue
        evidence = dict(pat.get("evidence", {}))
        evidence["first_flag_ts"] = pat.get("first_flag_ts", "")
        evidence["stub"] = True
        detections.append(
            Detection(
                detector="cycle",
                accounts=list(pat["accounts"]),
                strength=float(pat["strength"]),
                group_id=str(pat["group_id"]),
                evidence=evidence,
                txn_ids=list(pat.get("txn_ids", [])),
            )
        )
    return detections

