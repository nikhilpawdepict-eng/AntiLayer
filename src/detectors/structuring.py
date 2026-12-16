"""Structuring / smurfing detector (Spec Section 7.5).

CURRENTLY A STUB: reads any planted structuring cases from
``src.datagen.stub_helper`` (0 in tiny skeleton data).
TODO (Spec 7.5): Replace stub with 48h source-grouped window checks for
transfers in ``[0.9 * T, T)`` with low amount variance and consolidation leg.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.datagen.stub_helper import load_planted_stub
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "structuring"


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect structuring / smurfing bursts (STUB implementation)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    detections: list[Detection] = []
    for pat in load_planted_stub():
        if pat.get("detector") != "structuring":
            continue
        evidence = dict(pat.get("evidence", {}))
        evidence["first_flag_ts"] = pat.get("first_flag_ts", "")
        evidence["stub"] = True
        detections.append(
            Detection(
                detector="structuring",
                accounts=list(pat["accounts"]),
                strength=float(pat["strength"]),
                group_id=str(pat["group_id"]),
                evidence=evidence,
                txn_ids=list(pat.get("txn_ids", [])),
            )
        )
    return detections

