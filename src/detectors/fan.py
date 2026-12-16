"""Fan-in / fan-out / mule-hub detector (Spec Section 7.3).

CURRENTLY A STUB: reads planted mule hubs from ``src.datagen.stub_helper``.
TODO (Spec 7.3): Replace stub with sliding-window unique sender/recipient
counts, combined pass-through check, and merchant/salary false-positive guards.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.datagen.stub_helper import load_planted_stub
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "mule_hub"


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect fan-in / fan-out mule hubs (STUB implementation)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    detections: list[Detection] = []
    for pat in load_planted_stub():
        if pat.get("detector") != "mule_hub":
            continue
        evidence = dict(pat.get("evidence", {}))
        evidence["first_flag_ts"] = pat.get("first_flag_ts", "")
        evidence["stub"] = True
        detections.append(
            Detection(
                detector="mule_hub",
                accounts=list(pat["accounts"]),
                strength=float(pat["strength"]),
                group_id=str(pat["group_id"]),
                evidence=evidence,
                txn_ids=list(pat.get("txn_ids", [])),
            )
        )
    return detections

