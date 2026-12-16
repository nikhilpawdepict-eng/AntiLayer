"""Graph builder for AntiLayer (Spec Section 6).

Constructs:
- ``G_multi``: ``nx.MultiDiGraph`` with one edge per transaction.
- ``G_agg``: ``nx.DiGraph`` aggregated per ``(src, dst)`` pair.
- ``G_und``: undirected weighted projection for community detection.

TODO (Spec 6): Add incremental updates and benchmark caching on 60k-txn dataset.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

import config

logger = logging.getLogger(__name__)


def load_csvs(data_dir: Path | str = config.DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ``accounts.csv`` and ``transactions.csv`` (never ground-truth files)."""
    base = Path(data_dir)
    accounts_df = pd.read_csv(base / "accounts.csv")
    txns_df = pd.read_csv(base / "transactions.csv")
    txns_df["ts_dt"] = pd.to_datetime(txns_df["ts"])
    return accounts_df, txns_df


def build_graphs(
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
) -> tuple[nx.MultiDiGraph, nx.DiGraph, nx.Graph]:
    """Build ``G_multi``, ``G_agg``, and ``G_und`` from accounts and transactions."""
    G_multi = nx.MultiDiGraph()
    G_agg = nx.DiGraph()
    G_und = nx.Graph()

    # Precompute node flow stats
    in_stats = (
        txns_df.groupby("dst")
        .agg(in_amount=("amount", "sum"), in_deg=("txn_id", "count"), unique_in=("src", "nunique"))
        .to_dict("index")
    )
    out_stats = (
        txns_df.groupby("src")
        .agg(out_amount=("amount", "sum"), out_deg=("txn_id", "count"), unique_out=("dst", "nunique"))
        .to_dict("index")
    )

    for row in accounts_df.itertuples(index=False):
        acc_id = str(row.account_id)
        ins = in_stats.get(acc_id, {})
        outs = out_stats.get(acc_id, {})
        node_attrs: dict[str, Any] = {
            "account_type": str(row.account_type),
            "created_date": str(row.created_date),
            "bank": str(row.bank),
            "city": str(row.city),
            "kyc_tier": str(row.kyc_tier),
            "avg_balance": float(row.avg_balance),
            "in_amount": float(ins.get("in_amount", 0.0)),
            "out_amount": float(outs.get("out_amount", 0.0)),
            "in_deg": int(ins.get("in_deg", 0)),
            "out_deg": int(outs.get("out_deg", 0)),
            "unique_in": int(ins.get("unique_in", 0)),
            "unique_out": int(outs.get("unique_out", 0)),
        }
        G_multi.add_node(acc_id, **node_attrs)
        G_agg.add_node(acc_id, **node_attrs)
        G_und.add_node(acc_id, **node_attrs)

    for row in txns_df.itertuples(index=False):
        src = str(row.src)
        dst = str(row.dst)
        amt = float(row.amount)
        ts = str(row.ts)
        txn_id = str(row.txn_id)
        channel = str(row.channel)

        G_multi.add_edge(src, dst, txn_id=txn_id, ts=ts, amount=amt, channel=channel)

        if G_agg.has_edge(src, dst):
            edata = G_agg[src][dst]
            edata["total_amount"] += amt
            edata["txn_count"] += 1
            edata["first_ts"] = min(edata["first_ts"], ts)
            edata["last_ts"] = max(edata["last_ts"], ts)
            edata["txn_ids"].append(txn_id)
        else:
            G_agg.add_edge(
                src,
                dst,
                total_amount=amt,
                txn_count=1,
                first_ts=ts,
                last_ts=ts,
                txn_ids=[txn_id],
            )

        if G_und.has_edge(src, dst):
            G_und[src][dst]["total_amount"] += amt
            G_und[src][dst]["txn_count"] += 1
        else:
            G_und.add_edge(src, dst, total_amount=amt, txn_count=1)

    logger.info(
        "Built graphs: %d nodes, %d multi-edges, %d aggregated edges",
        G_agg.number_of_nodes(),
        G_multi.number_of_edges(),
        G_agg.number_of_edges(),
    )
    return G_multi, G_agg, G_und


def save_graph_cache(
    graphs: tuple[nx.MultiDiGraph, nx.DiGraph, nx.Graph],
    path: Path | None = None,
) -> Path:
    """Cache built graphs as a pickle in ``outputs/`` for fast dashboard loading."""
    target = path or (config.OUTPUTS_DIR / "graphs.pkl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        pickle.dump(graphs, fh)
    return target


def load_graph_cache(path: Path | None = None) -> tuple[nx.MultiDiGraph, nx.DiGraph, nx.Graph] | None:
    """Load cached graphs from ``outputs/graphs.pkl`` if present."""
    target = path or (config.OUTPUTS_DIR / "graphs.pkl")
    if not target.exists():
        return None
    with target.open("rb") as fh:
        return pickle.load(fh)

