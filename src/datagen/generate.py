"""Synthetic data generator CLI entrypoint (Spec Section 5.4).

Usage:
    python -m src.datagen.generate --seed 42 --out data/

Generates ``accounts.csv``, ``transactions.csv``, ``labels.csv``, and
``fraud_flows.csv`` matching the frozen schemas in Spec Section 4.1-4.3.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.datagen.devices import generate_device_footprints
from src.datagen.fraud import inject_fraud_patterns
from src.datagen.legit import generate_legit_accounts, generate_legit_transactions

logger = logging.getLogger(__name__)


def generate_dataset(
    seed: int = config.SEED,
    out_dir: Path | str = config.DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic accounts, transactions, ground-truth labels, and fraud flows.

    Args:
        seed: Random seed for full determinism.
        out_dir: Output directory where CSVs are written.

    Returns:
        Tuple of ``(accounts_df, transactions_df, labels_df)``.
    """
    rng = np.random.default_rng(seed)
    cfg = config.DATAGEN_CONFIG
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    window_start = datetime.fromisoformat(str(cfg["window_start_iso"]))
    window_days = int(cfg["window_days"])

    # Reserve slots for fraud accounts so total accounts stays near DATAGEN_CONFIG["n_accounts"]
    reserved_fraud = (
        int(cfg["n_rings"]) * 5
        + int(cfg["n_mule_hubs"]) * 3
        + int(cfg["n_layering_chains"]) * 6
        + int(cfg.get("n_structuring", 0)) * 9
    )
    n_legit = max(100, int(cfg["n_accounts"]) - reserved_fraud)

    legit_accounts, hard_negatives = generate_legit_accounts(
        rng=rng,
        n_total_accounts=n_legit,
        window_start=window_start,
        window_days=window_days,
    )
    accounts_df = pd.DataFrame(legit_accounts)

    # Reserve approximate fraud txn budget so total txns lands near target_txns
    fraud_txn_budget = 600 if int(cfg["n_accounts"]) >= 1000 else 100
    legit_txns = generate_legit_transactions(
        rng=rng,
        accounts_df=accounts_df,
        hard_negatives=hard_negatives,
        window_start=window_start,
        window_days=window_days,
        target_txns=max(200, int(cfg["target_txns"]) - fraud_txn_budget),
    )

    accounts_df, fraud_txns, fraud_labels, planted_patterns, fraud_flow_refs = inject_fraud_patterns(
        rng=rng,
        accounts_df=accounts_df,
        window_start=window_start,
        window_days=window_days,
    )

    # Track fraud txn indices across combine & sort for fraud_flows.csv and compatibility manifest
    for t in legit_txns:
        t["stub_ref"] = None
    for idx, t in enumerate(fraud_txns):
        t["stub_ref"] = idx

    all_txns = legit_txns + fraud_txns
    txns_df = pd.DataFrame(all_txns)
    txns_df = txns_df[txns_df["src"] != txns_df["dst"]].copy()
    txns_df = txns_df.sort_values("ts").reset_index(drop=True)
    txns_df.insert(0, "txn_id", [f"TXN{i + 1:06d}" for i in range(len(txns_df))])

    # Resolve fraud txn indices -> final txn_ids
    stub_ref_to_id: dict[int, str] = {}
    stub_ref_to_ts: dict[int, str] = {}
    stub_ref_to_amt: dict[int, float] = {}
    for row in txns_df[txns_df["stub_ref"].notna()].itertuples(index=False):
        ref = int(row.stub_ref)
        stub_ref_to_id[ref] = str(row.txn_id)
        stub_ref_to_ts[ref] = str(row.ts)
        stub_ref_to_amt[ref] = float(row.amount)

    flow_rows: list[dict[str, Any]] = []
    for ref_info in fraud_flow_refs:
        idx = int(ref_info["txn_index"])
        if idx in stub_ref_to_id:
            flow_rows.append(
                {
                    "txn_id": stub_ref_to_id[idx],
                    "group_id": str(ref_info["group_id"]),
                    "pattern": str(ref_info["pattern"]),
                    "amount": round(stub_ref_to_amt[idx], 2),
                }
            )
    fraud_flows_df = pd.DataFrame(flow_rows, columns=["txn_id", "group_id", "pattern", "amount"])

    for pat in planted_patterns:
        indices = pat.pop("txn_indices", [])
        txn_ids = [stub_ref_to_id[i] for i in indices if i in stub_ref_to_id]
        pat["txn_ids"] = txn_ids
        offset = int(pat.pop("first_flag_offset", 1))
        if indices:
            flag_idx = indices[min(offset, len(indices) - 1)]
            pat["first_flag_ts"] = stub_ref_to_ts.get(flag_idx, "")
        else:
            pat["first_flag_ts"] = ""

    txns_df = txns_df.drop(columns=["stub_ref"])
    txns_df = txns_df[["txn_id", "ts", "src", "dst", "amount", "channel", "status"]]

    # Build labels.csv covering every account
    hn_lookup: dict[str, tuple[str, str]] = {}
    for gid, info in hard_negatives.items():
        for acc_id in info["accounts"]:
            hn_lookup[acc_id] = (str(info["pattern"]), gid)

    label_rows: list[dict[str, Any]] = []
    for acc_id in accounts_df["account_id"].tolist():
        if acc_id in fraud_labels:
            label_rows.append(fraud_labels[acc_id])
        elif acc_id in hn_lookup:
            pat, gid = hn_lookup[acc_id]
            label_rows.append(
                {
                    "account_id": acc_id,
                    "is_fraud": 0,
                    "pattern": pat,
                    "group_id": gid,
                }
            )
        else:
            label_rows.append(
                {
                    "account_id": acc_id,
                    "is_fraud": 0,
                    "pattern": "normal",
                    "group_id": "",
                }
            )

    labels_df = pd.DataFrame(label_rows)[["account_id", "is_fraud", "pattern", "group_id"]]
    accounts_df = accounts_df[
        ["account_id", "account_type", "created_date", "bank", "city", "kyc_tier", "avg_balance"]
    ]
    devices_df = generate_device_footprints(rng=rng, accounts_df=accounts_df, labels_df=labels_df)

    accounts_df.to_csv(out_path / "accounts.csv", index=False)
    txns_df.to_csv(out_path / "transactions.csv", index=False)
    labels_df.to_csv(out_path / "labels.csv", index=False)
    fraud_flows_df.to_csv(out_path / "fraud_flows.csv", index=False)
    devices_df.to_csv(out_path / "devices.csv", index=False)

    return accounts_df, txns_df, labels_df


def main() -> None:
    """CLI entrypoint for generating synthetic data."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Generate synthetic AntiLayer UPI dataset.")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed")
    parser.add_argument("--out", type=Path, default=config.DATA_DIR, help="Output directory")
    args = parser.parse_args()

    accounts_df, txns_df, labels_df = generate_dataset(seed=args.seed, out_dir=args.out)
    summary = labels_df.groupby(["pattern", "is_fraud"], dropna=False).size().reset_index(name="accounts")
    logger.info(
        "Generated %d accounts, %d transactions in %s",
        len(accounts_df),
        len(txns_df),
        args.out,
    )
    print(f"\nGenerated {len(accounts_df)} accounts and {len(txns_df)} transactions -> {args.out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
