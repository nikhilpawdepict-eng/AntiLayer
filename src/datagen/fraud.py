"""Fraud pattern injectors for synthetic UPI-style transactions (Spec Section 5.3).

CURRENTLY A STUB (Day-1 tiny generator): injects 1 circular ring, 1 mule hub,
and 1 layering chain, and records planted metadata for Day-1 stub detectors.
TODO (Spec 5.3): Expand to full counts (5 rings, 4 hubs, 6 chains, 4 structuring
cases) plus overlapping hub/chain memberships and noise injection.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

import config


def inject_fraud_patterns(
    rng: np.random.Generator,
    accounts_df: pd.DataFrame,
    window_start: datetime,
    window_days: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Create fraud accounts and inject ring, mule hub, and layering chain patterns.

    Returns:
        Tuple of (updated accounts_df, fraud transactions, fraud label metadata,
        planted pattern manifest for Day-1 stub detectors).
    """
    cfg = config.DATAGEN_CONFIG
    next_idx = len(accounts_df) + 1
    new_accounts: list[dict[str, Any]] = []
    fraud_txns: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    planted_patterns: list[dict[str, Any]] = []

    window_end = window_start + timedelta(days=window_days)

    def _add_fraud_account(
        pattern: str,
        group_id: str,
        days_old: int = 8,
        acc_type: str = "new_individual",
    ) -> str:
        nonlocal next_idx
        acc_id = f"ACC{next_idx:05d}"
        next_idx += 1
        created = (window_end - timedelta(days=days_old)).date().isoformat()
        new_accounts.append(
            {
                "account_id": acc_id,
                "account_type": acc_type,
                "created_date": created,
                "bank": str(rng.choice(config.BANKS)),
                "city": str(rng.choice(config.CITIES)),
                "kyc_tier": "min",
                "avg_balance": round(float(rng.uniform(500, 5000)), 2),
            }
        )
        label_rows.append(
            {
                "account_id": acc_id,
                "is_fraud": 1,
                "pattern": pattern,
                "group_id": group_id,
            }
        )
        return acc_id

    normal_pool = accounts_df[accounts_df["account_type"] == "individual"]["account_id"].tolist()

    # 1. Circular ring (RING_01): 4 accounts, 3 laps within 48h, 2-4% leakage per hop
    if int(cfg["n_rings"]) >= 1:
        ring_id = "RING_01"
        ring_size = int(cfg["ring_size"])
        ring_laps = int(cfg["ring_laps"])
        ring_accs = [_add_fraud_account("ring", ring_id, days_old=int(rng.integers(5, 20))) for _ in range(ring_size)]

        base_ts = window_end - timedelta(days=4, hours=12)
        amt = 48000.0
        ring_txn_indices: list[int] = []
        cur_ts = base_ts
        for _lap in range(ring_laps):
            for hop in range(ring_size):
                src = ring_accs[hop]
                dst = ring_accs[(hop + 1) % ring_size]
                cur_ts = cur_ts + timedelta(minutes=int(rng.integers(45, 180)))
                amt = round(amt * float(rng.uniform(0.96, 0.985)), 2)
                ring_txn_indices.append(len(fraud_txns))
                fraud_txns.append(
                    {
                        "ts": cur_ts.isoformat(),
                        "src": src,
                        "dst": dst,
                        "amount": amt,
                        "channel": "UPI_P2P",
                        "status": "success",
                    }
                )
        planted_patterns.append(
            {
                "detector": "cycle",
                "group_id": ring_id,
                "accounts": ring_accs,
                "txn_indices": ring_txn_indices,
                "strength": 0.91,
                "first_flag_offset": 4,
                "evidence": {
                    "cycle_length": ring_size,
                    "laps": ring_laps,
                    "total_value": round(sum(fraud_txns[i]["amount"] for i in ring_txn_indices), 2),
                },
            }
        )

    # 2. Mule hub (HUB_01): 12 senders -> 1 hub -> 2 collectors (placed near end so stoppable > 0)
    if int(cfg["n_mule_hubs"]) >= 1:
        hub_id = "HUB_01"
        hub_acc = _add_fraud_account("mule_hub", hub_id, days_old=6, acc_type="new_individual")
        collectors = [
            _add_fraud_account("mule_hub", hub_id, days_old=12, acc_type="new_individual")
            for _ in range(int(cfg["mule_hub_collectors"]))
        ]
        n_senders = min(len(normal_pool), int(cfg["mule_hub_senders"]))
        senders = [str(s) for s in rng.choice(normal_pool, size=n_senders, replace=False)]

        start_ts = window_end - timedelta(hours=18)
        hub_txn_indices: list[int] = []
        total_in = 0.0
        for s_idx, sender in enumerate(senders):
            ts = start_ts + timedelta(minutes=s_idx * 35 + int(rng.integers(5, 25)))
            amt = round(float(rng.uniform(6000, 16000)), 2)
            total_in += amt
            hub_txn_indices.append(len(fraud_txns))
            fraud_txns.append(
                {
                    "ts": ts.isoformat(),
                    "src": sender,
                    "dst": hub_acc,
                    "amount": amt,
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )
            # Forward ~95% in batches for first 10 senders; leave last 2 inflows partially retained
            if s_idx < n_senders - 2:
                fwd_ts = ts + timedelta(minutes=int(rng.integers(8, 30)))
                fwd_amt = round(amt * float(rng.uniform(0.93, 0.97)), 2)
                collector = collectors[s_idx % len(collectors)]
                hub_txn_indices.append(len(fraud_txns))
                fraud_txns.append(
                    {
                        "ts": fwd_ts.isoformat(),
                        "src": hub_acc,
                        "dst": collector,
                        "amount": fwd_amt,
                        "channel": "IMPS",
                        "status": "success",
                    }
                )

        planted_patterns.append(
            {
                "detector": "mule_hub",
                "group_id": hub_id,
                "accounts": [hub_acc] + collectors,
                "hub_account": hub_acc,
                "collector_accounts": collectors,
                "sender_count": n_senders,
                "txn_indices": hub_txn_indices,
                "strength": 0.93,
                "first_flag_offset": 6,
                "evidence": {
                    "unique_senders": n_senders,
                    "total_inflow": round(total_in, 2),
                    "median_dwell_min": 16,
                },
            }
        )

    # 3. Layering chain (CHAIN_01): 5 accounts, 92-97% forwarded within 5-25 min
    if int(cfg["n_layering_chains"]) >= 1:
        chain_id = "CHAIN_01"
        chain_len = int(cfg["layering_chain_length"])
        chain_accs = [
            _add_fraud_account("layering", chain_id, days_old=int(rng.integers(4, 15)))
            for _ in range(chain_len)
        ]
        # Repeat 2 bursts; second burst ends near window_end so downstream hops have retained balance
        chain_txn_indices: list[int] = []
        for burst_idx, start_offset_hours in enumerate([72, 10]):
            cur_ts = window_end - timedelta(hours=start_offset_hours)
            amt = 95000.0 if burst_idx == 0 else 72000.0
            for hop in range(chain_len - 1):
                cur_ts = cur_ts + timedelta(minutes=int(rng.integers(5, 22)))
                amt = round(amt * float(rng.uniform(0.92, 0.97)), 2)
                chain_txn_indices.append(len(fraud_txns))
                fraud_txns.append(
                    {
                        "ts": cur_ts.isoformat(),
                        "src": chain_accs[hop],
                        "dst": chain_accs[hop + 1],
                        "amount": amt,
                        "channel": "IMPS",
                        "status": "success",
                    }
                )
        planted_patterns.append(
            {
                "detector": "layering_path",
                "group_id": chain_id,
                "accounts": chain_accs,
                "txn_indices": chain_txn_indices,
                "strength": 0.89,
                "first_flag_offset": 2,
                "evidence": {
                    "hops": chain_len - 1,
                    "path": chain_accs,
                    "cumulative_retention": 0.84,
                },
            }
        )

    # Small noise: add 1-2 normal merchant payments from fraud accounts
    merchants = accounts_df[accounts_df["account_type"] == "merchant"]["account_id"].tolist()
    if merchants:
        for row in label_rows[:4]:
            ts = window_end - timedelta(days=int(rng.integers(6, 20)), hours=13)
            fraud_txns.append(
                {
                    "ts": ts.isoformat(),
                    "src": row["account_id"],
                    "dst": str(rng.choice(merchants)),
                    "amount": round(float(rng.uniform(120, 850)), 2),
                    "channel": "UPI_P2M",
                    "status": "success",
                }
            )

    updated_accounts = pd.concat([accounts_df, pd.DataFrame(new_accounts)], ignore_index=True)
    return updated_accounts, fraud_txns, {r["account_id"]: r for r in label_rows}, planted_patterns

