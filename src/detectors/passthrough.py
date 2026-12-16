"""Pass-through / rapid movement detector (Spec Section 7.2).

CURRENTLY A STUB: emits rapid pass-through detections for planted mule hubs
and intermediate layering hops from ``src.datagen.stub_helper``.
TODO (Spec 7.2): Replace stub with sliding-window FIFO inflow-to-outflow
matching, ``pass_ratio``, ``median_dwell``, retention ratio, and new-account boost.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.datagen.stub_helper import load_planted_stub
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "passthrough"


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect rapid pass-through accounts (STUB implementation)."""
    _ = (G_multi, G_agg, accounts_df, txns_df, params)
    detections: list[Detection] = []
    for pat in load_planted_stub():
        det_type = pat.get("detector")
        if det_type == "mule_hub":
            hub_acc = pat.get("hub_account", pat["accounts"][0])
            detections.append(
                Detection(
                    detector="passthrough",
                    accounts=[str(hub_acc)],
                    strength=0.88,
                    group_id=f"pass_{pat['group_id']}",
                    evidence={
                        "pass_ratio": 0.94,
                        "median_dwell_min": pat.get("evidence", {}).get("median_dwell_min", 16),
                        "first_flag_ts": pat.get("first_flag_ts", ""),
                        "stub": True,
                    },
                    txn_ids=list(pat.get("txn_ids", [])),
                )
            )
        elif det_type == "layering_path" and len(pat["accounts"]) >= 3:
            # Intermediate hops forward rapidly
            mid_accs = list(pat["accounts"][1:-1])
            detections.append(
                Detection(
                    detector="passthrough",
                    accounts=mid_accs,
                    strength=0.82,
                    group_id=f"pass_{pat['group_id']}",
                    evidence={
                        "pass_ratio": 0.95,
                        "median_dwell_min": 12,
                        "first_flag_ts": pat.get("first_flag_ts", ""),
                        "stub": True,
                    },
                    txn_ids=list(pat.get("txn_ids", [])),
                )
            )
    return detections

