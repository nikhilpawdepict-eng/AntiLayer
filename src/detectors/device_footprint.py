"""Shared device and IP footprint detector (MuleHunter-inspired syndicate link).

Identifies clusters of accounts operating from the same ``device_id`` (and/or
shared non-household IP subnet) alongside flow velocity or inter-account transfers,
while guarding legitimate household/family sharing and business terminals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

import config
from src.detectors.base import Detection, register_detector

DETECTOR_NAME = "device_footprint"


def _load_devices_df(accounts_df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    if isinstance(params.get("devices_df"), pd.DataFrame):
        return params["devices_df"]
    dev_path = params.get("devices_path")
    if dev_path:
        target = Path(dev_path)
    else:
        target = config.DATA_DIR / "devices.csv"
        # Prevent cross-contamination if running on an isolated test graph without devices_path
        if not target.exists():
            return pd.DataFrame(columns=["account_id", "device_id", "ip_subnet", "device_os"])
        df_default = pd.read_csv(target)
        if not accounts_df.empty and len(df_default) != len(accounts_df):
            return pd.DataFrame(columns=["account_id", "device_id", "ip_subnet", "device_os"])
        return df_default
    if target.exists():
        df = pd.read_csv(target)
        if not accounts_df.empty and "account_id" in accounts_df.columns:
            valid_ids = set(accounts_df["account_id"].astype(str))
            df = df[df["account_id"].astype(str).isin(valid_ids)].copy()
        return df
    return pd.DataFrame(columns=["account_id", "device_id", "ip_subnet", "device_os"])


@register_detector(DETECTOR_NAME)
def detect(
    G_multi: nx.MultiDiGraph,
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    params: dict[str, Any],
) -> list[Detection]:
    """Detect shared-device mule syndicates with household/low-velocity guards."""
    _ = G_multi
    devices_df = _load_devices_df(accounts_df, params)
    if devices_df.empty or "device_id" not in devices_df.columns:
        return []

    acc_types: dict[str, str] = {}
    if accounts_df is not None and not accounts_df.empty:
        for row in accounts_df.itertuples(index=False):
            acc_types[str(row.account_id)] = str(getattr(row, "account_type", "individual"))

    # Per-account pass-through and activity stats from G_agg
    in_amt_map: dict[str, float] = {}
    out_amt_map: dict[str, float] = {}
    if G_agg is not None:
        for n, ndata in G_agg.nodes(data=True):
            sn = str(n)
            in_amt_map[sn] = float(ndata.get("in_amount", 0.0))
            out_amt_map[sn] = float(ndata.get("out_amount", 0.0))

    min_shared = int(params.get("device_min_accounts", 2))
    detections: list[Detection] = []
    idx = 0

    for dev_id, grp in devices_df.groupby("device_id"):
        dev_str = str(dev_id)
        accs = sorted(grp["account_id"].astype(str).unique().tolist())
        if len(accs) < min_shared:
            continue

        # Exclude protected merchant / salary employer nodes from syndicate clustering
        active_accs = [
            a for a in accs if acc_types.get(a, "individual") not in ("merchant", "salary_employer")
        ]
        if len(active_accs) < min_shared:
            continue

        # Check behavioural corroboration: inter-account transfers or rapid pass-through
        internal_tids: list[str] = []
        internal_edges = 0
        earliest_ts = ""
        if G_agg is not None:
            acc_set = set(active_accs)
            for u in active_accs:
                if u not in G_agg:
                    continue
                for v, edata in G_agg[u].items():
                    if str(v) in acc_set and str(v) != u:
                        internal_edges += 1
                        internal_tids.extend(edata.get("txn_ids", []))
                        fts = str(edata.get("first_ts", ""))
                        if fts and (not earliest_ts or fts < earliest_ts):
                            earliest_ts = fts

        pass_ratios = [
            min(1.0, out_amt_map.get(a, 0.0) / in_amt_map[a])
            for a in active_accs
            if in_amt_map.get(a, 0.0) > 0.0
        ]
        mean_pass = sum(pass_ratios) / len(pass_ratios) if pass_ratios else 0.0
        total_vol = sum(in_amt_map.get(a, 0.0) + out_amt_map.get(a, 0.0) for a in active_accs)

        # Household / family guard: require strong mule-level pass-through, not 1-way allowances or normal spending
        if mean_pass < 0.55:
            continue
        if len(active_accs) == 2 and mean_pass < 0.75:
            continue
        if len(active_accs) == 2 and internal_edges == 0 and mean_pass < 0.80:
            continue
        if len(active_accs) >= 2 and total_vol < 15000.0:
            continue
        if internal_edges == 0 and mean_pass < 0.65:
            continue

        # Collect related transaction IDs when internal edges are sparse (e.g., mule hub collectors)
        if not internal_tids and txns_df is not None and not txns_df.empty:
            acc_set = set(active_accs)
            rel = txns_df[txns_df["src"].isin(acc_set) | txns_df["dst"].isin(acc_set)]
            internal_tids = rel["txn_id"].astype(str).head(40).tolist()
            if not rel.empty and not earliest_ts:
                earliest_ts = str(rel["ts"].min())

        ip_vals = sorted(grp["ip_subnet"].astype(str).unique().tolist()) if "ip_subnet" in grp.columns else []
        strength = min(
            0.95,
            round(
                0.55
                + 0.10 * min(3, len(active_accs) - 1)
                + (0.12 if internal_edges > 0 else 0.0)
                + 0.12 * min(1.0, mean_pass),
                4,
            ),
        )

        idx += 1
        detections.append(
            Detection(
                detector=DETECTOR_NAME,
                accounts=active_accs,
                strength=strength,
                group_id=f"dev_{idx:04d}",
                evidence={
                    "device_id": dev_str,
                    "ip_subnets": ip_vals[:3],
                    "shared_accounts": len(active_accs),
                    "internal_links": internal_edges,
                    "mean_pass_ratio": round(mean_pass, 4),
                    "first_flag_ts": earliest_ts,
                },
                txn_ids=internal_tids,
            )
        )

    return detections
