"""Fraud pattern injectors for synthetic UPI-style transactions (Spec Section 5.3).

Injects all four fraud typologies with configurable counts:
1. Circular rings (3-6 accounts, 2-4 laps, 6-48h window, 2-5% hop leakage)
2. Mule hubs (15-40 senders -> new hub account -> 1-3 collectors within 5-60 min)
3. Layering chains (4-7 accounts, 90-98% per hop within 1-30 min, occasional fork/re-merge)
4. Structuring / smurfing (8-20 transfers in [0.9*T, T) across 1-2 days + consolidation)

Also creates deliberate overlap between a mule hub and a layering chain, injects
3-5% legitimate background noise transactions onto fraud accounts, and tracks
fraud transaction-to-group memberships for ``data/fraud_flows.csv``.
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
) -> tuple[
    pd.DataFrame,
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Create fraud accounts and inject ring, hub, layering, and structuring patterns.

    Returns:
        Tuple of:
        - updated ``accounts_df``
        - ``fraud_txns`` list
        - ``fraud_labels`` dict keyed by ``account_id``
        - ``planted_patterns`` manifest (kept for compatibility during migration)
        - ``fraud_flow_refs`` list mapping ``txn_index`` -> ``(group_id, pattern)``
    """
    cfg = config.DATAGEN_CONFIG
    next_idx = len(accounts_df) + 1
    new_accounts: list[dict[str, Any]] = []
    fraud_txns: list[dict[str, Any]] = []
    label_rows: dict[str, dict[str, Any]] = {}
    planted_patterns: list[dict[str, Any]] = []
    fraud_flow_refs: list[dict[str, Any]] = []

    window_end = window_start + timedelta(days=window_days)

    def _add_fraud_account(
        pattern: str,
        group_id: str,
        days_old: int = 8,
        acc_type: str | None = None,
    ) -> str:
        nonlocal next_idx
        acc_id = f"ACC{next_idx:05d}"
        next_idx += 1
        # Mix ~45% compromised/rented aged full-KYC accounts with new accounts so AI cannot shortcut on age/KYC
        if acc_type is None:
            is_compromised_aged = bool(rng.random() < 0.45)
        else:
            is_compromised_aged = acc_type != "new_individual"

        if is_compromised_aged:
            resolved_type = acc_type or "individual"
            resolved_days = int(rng.integers(120, 720))
            resolved_kyc = "full"
            resolved_bal = round(float(rng.uniform(8000, 45000)), 2)
        else:
            resolved_type = "new_individual"
            resolved_days = days_old
            resolved_kyc = "min"
            resolved_bal = round(float(rng.uniform(400, 4500)), 2)

        created = (window_end - timedelta(days=resolved_days)).date().isoformat()
        new_accounts.append(
            {
                "account_id": acc_id,
                "account_type": resolved_type,
                "created_date": created,
                "bank": str(rng.choice(config.BANKS)),
                "city": str(rng.choice(config.CITIES)),
                "kyc_tier": resolved_kyc,
                "avg_balance": resolved_bal,
            }
        )
        label_rows[acc_id] = {
            "account_id": acc_id,
            "is_fraud": 1,
            "pattern": pattern,
            "group_id": group_id,
        }
        return acc_id

    def _record_fraud_txn(
        ts: datetime,
        src: str,
        dst: str,
        amount: float,
        channel: str,
        group_id: str,
        pattern: str,
    ) -> int:
        idx = len(fraud_txns)
        fraud_txns.append(
            {
                "ts": ts.replace(microsecond=0).isoformat(),
                "src": src,
                "dst": dst,
                "amount": round(float(amount), 2),
                "channel": channel,
                "status": "success",
            }
        )
        fraud_flow_refs.append(
            {
                "txn_index": idx,
                "group_id": group_id,
                "pattern": pattern,
            }
        )
        return idx

    normal_pool = accounts_df[accounts_df["account_type"] == "individual"]["account_id"].tolist()

    # ------------------------------------------------------------------
    # 1. Circular rings (default 5 rings, size 3-6, 2-4 laps within 48h)
    # ------------------------------------------------------------------
    n_rings = int(cfg.get("n_rings", 5))
    ring_sizes = [4, 5, 3, 6, 5]
    ring_laps_list = [3, 3, 4, 2, 3]
    # Keep RING_01 ending inside the trailing 24h window with an unforwarded leg so stoppable > 0
    ring_end_offsets_days = [0.55, 6.0, 11.0, 16.0, 21.0]

    for r_idx in range(n_rings):
        ring_id = f"RING_{r_idx + 1:02d}"
        r_size = ring_sizes[r_idx % len(ring_sizes)]
        r_laps = ring_laps_list[r_idx % len(ring_laps_list)]
        ring_accs = [
            _add_fraud_account("ring", ring_id, days_old=int(rng.integers(4, 22)))
            for _ in range(r_size)
        ]

        offset_days = min(ring_end_offsets_days[r_idx % len(ring_end_offsets_days)], max(0.5, window_days - 3.0))
        cur_ts = window_end - timedelta(days=offset_days, hours=int(rng.integers(2, 8)))
        amt = float(rng.uniform(32000, 78000))
        ring_txn_indices: list[int] = []

        if r_idx == 0 and normal_pool:
            # Seed deposit into RING_01 entry account inside trailing 24h window
            seed_sender = str(rng.choice(normal_pool))
            ring_txn_indices.append(
                _record_fraud_txn(cur_ts - timedelta(minutes=25), seed_sender, ring_accs[0], round(amt * 1.03, 2), "UPI_P2P", ring_id, "ring")
            )

        for lap in range(r_laps):
            for hop in range(r_size):
                # On active RING_01's final hop, leave funds retained in the penultimate account
                if r_idx == 0 and lap == r_laps - 1 and hop == r_size - 1:
                    continue
                src = ring_accs[hop]
                dst = ring_accs[(hop + 1) % r_size]
                cur_ts = cur_ts + timedelta(minutes=int(rng.integers(25, 90) if r_idx == 0 else rng.integers(35, 165)))
                if cur_ts > window_end - timedelta(minutes=10):
                    cur_ts = window_end - timedelta(minutes=int(rng.integers(5, 30)))
                amt = round(amt * float(rng.uniform(0.955, 0.985)), 2)
                ring_txn_indices.append(
                    _record_fraud_txn(cur_ts, src, dst, amt, "UPI_P2P", ring_id, "ring")
                )

        planted_patterns.append(
            {
                "detector": "cycle",
                "group_id": ring_id,
                "accounts": ring_accs,
                "txn_indices": ring_txn_indices,
                "strength": 0.91,
                "first_flag_offset": r_size,
                "evidence": {
                    "cycle_length": r_size,
                    "laps": r_laps,
                    "total_value": round(sum(fraud_txns[i]["amount"] for i in ring_txn_indices), 2),
                },
            }
        )

    # ------------------------------------------------------------------
    # 2. Mule hubs (default 4 hubs, 15-40 senders -> hub -> 1-3 collectors)
    # ------------------------------------------------------------------
    n_hubs = int(cfg.get("n_mule_hubs", 4))
    hub_sender_counts = [18, 24, 30, 16]
    hub_collector_counts = [2, 2, 3, 2]
    hub_start_hours_ago = [16, 12, 120, 240]
    first_hub_collector: str | None = None

    for h_idx in range(n_hubs):
        hub_id = f"HUB_{h_idx + 1:02d}"
        hub_acc = _add_fraud_account("mule_hub", hub_id, days_old=int(rng.integers(4, 10)), acc_type="new_individual" if h_idx == 0 else None)
        n_coll = hub_collector_counts[h_idx % len(hub_collector_counts)]
        collectors = [
            _add_fraud_account("mule_hub", hub_id, days_old=int(rng.integers(6, 18)))
            for _ in range(n_coll)
        ]
        if h_idx == 0 and collectors:
            first_hub_collector = collectors[0]

        n_senders = min(len(normal_pool), hub_sender_counts[h_idx % len(hub_sender_counts)])
        senders = [str(s) for s in rng.choice(normal_pool, size=n_senders, replace=False)]

        hours_ago = min(hub_start_hours_ago[h_idx % len(hub_start_hours_ago)], max(12, (window_days - 2) * 24))
        start_ts = window_end - timedelta(hours=hours_ago)
        hub_txn_indices: list[int] = []
        total_in = 0.0

        for s_idx, sender in enumerate(senders):
            ts = start_ts + timedelta(minutes=s_idx * 25 + int(rng.integers(2, 18)))
            if ts > window_end - timedelta(minutes=30):
                ts = window_end - timedelta(minutes=30 - min(25, s_idx))
            amt = round(float(rng.uniform(3500, 18500)), 2)
            total_in += amt
            hub_txn_indices.append(
                _record_fraud_txn(ts, sender, hub_acc, amt, "UPI_P2P", hub_id, "mule_hub")
            )
            # Forward ~95% within 6-32 min; retain last 2 inflows on recent hubs so stoppable > 0
            retain_tail = h_idx < 2 and s_idx >= n_senders - 2
            if not retain_tail:
                fwd_ts = min(window_end - timedelta(minutes=2), ts + timedelta(minutes=int(rng.integers(6, 32))))
                fwd_amt = round(amt * float(rng.uniform(0.94, 0.97)), 2)
                collector = collectors[s_idx % len(collectors)]
                hub_txn_indices.append(
                    _record_fraud_txn(fwd_ts, hub_acc, collector, fwd_amt, "IMPS", hub_id, "mule_hub")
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
                "first_flag_offset": min(10, len(hub_txn_indices) - 1),
                "evidence": {
                    "unique_senders": n_senders,
                    "total_inflow": round(total_in, 2),
                    "median_dwell_min": 15,
                },
            }
        )

    # ------------------------------------------------------------------
    # 3. Layering chains (default 6 chains, 4-7 accounts, fork/re-merge,
    #    plus deliberate overlap with HUB_01 collector on CHAIN_01)
    # ------------------------------------------------------------------
    n_chains = int(cfg.get("n_layering_chains", 6))
    chain_lengths = [5, 6, 6, 7, 5, 6]
    chain_hours_ago = [14, 10, 84, 150, 220, 310]

    for c_idx in range(n_chains):
        chain_id = f"CHAIN_{c_idx + 1:02d}"
        c_len = chain_lengths[c_idx % len(chain_lengths)]
        chain_accs: list[str] = []

        # Deliberate overlap: HUB_01's first collector is also hop 0 of CHAIN_01
        if c_idx == 0 and first_hub_collector is not None:
            chain_accs.append(first_hub_collector)
            for _ in range(c_len - 1):
                chain_accs.append(_add_fraud_account("layering", chain_id, days_old=int(rng.integers(3, 14))))
        else:
            chain_accs = [
                _add_fraud_account("layering", chain_id, days_old=int(rng.integers(3, 14)))
                for _ in range(c_len)
            ]

        # Optional fork-and-remerge branch on CHAIN_03 and CHAIN_05
        fork_node: str | None = None
        if c_idx in (2, 4) and c_len >= 5:
            fork_node = _add_fraud_account("layering", chain_id, days_old=int(rng.integers(4, 12)))

        chain_txn_indices: list[int] = []
        base_h = min(chain_hours_ago[c_idx % len(chain_hours_ago)], max(10, (window_days - 2) * 24))

        for burst_idx, start_h in enumerate([base_h + 48, base_h]):
            start_h_clamped = min(start_h, (window_days - 1) * 24)
            cur_ts = window_end - timedelta(hours=start_h_clamped)
            amt = float(rng.uniform(68000, 135000)) if burst_idx == 0 else float(rng.uniform(52000, 96000))

            if c_idx in (0, 1) and burst_idx == 1 and normal_pool:
                # Seed deposit into chain origin so stoppable value reflects active chain liquidity
                chain_txn_indices.append(
                    _record_fraud_txn(
                        cur_ts - timedelta(minutes=10),
                        str(rng.choice(normal_pool)),
                        chain_accs[0],
                        round(amt * 1.03, 2),
                        "IMPS",
                        chain_id,
                        "layering",
                    )
                )

            for hop in range(c_len - 1):
                cur_ts = min(window_end - timedelta(minutes=5), cur_ts + timedelta(minutes=int(rng.integers(4, 22))))
                amt = round(amt * float(rng.uniform(0.92, 0.97)), 2)
                chain_txn_indices.append(
                    _record_fraud_txn(cur_ts, chain_accs[hop], chain_accs[hop + 1], amt, "IMPS", chain_id, "layering")
                )
                if fork_node is not None and hop == 0 and c_len >= 3:
                    # Auxiliary parallel fork leg from hop 0 -> fork_node -> hop 2
                    side_amt = round(amt * 0.48, 2)
                    chain_txn_indices.append(
                        _record_fraud_txn(cur_ts + timedelta(minutes=2), chain_accs[0], fork_node, side_amt, "IMPS", chain_id, "layering")
                    )
                    remerge_ts = min(window_end - timedelta(minutes=3), cur_ts + timedelta(minutes=int(rng.integers(8, 16))))
                    chain_txn_indices.append(
                        _record_fraud_txn(remerge_ts, fork_node, chain_accs[2], round(side_amt * 0.95, 2), "IMPS", chain_id, "layering")
                    )

        all_chain_accs = chain_accs + ([fork_node] if fork_node else [])
        planted_patterns.append(
            {
                "detector": "layering_path",
                "group_id": chain_id,
                "accounts": all_chain_accs,
                "txn_indices": chain_txn_indices,
                "strength": 0.89,
                "first_flag_offset": 3,
                "evidence": {
                    "hops": c_len - 1,
                    "path": chain_accs,
                    "cumulative_retention": 0.82,
                },
            }
        )

    # ------------------------------------------------------------------
    # 4. Structuring / smurfing (default 4 cases: 8-20 transfers in [45k, 50k)
    #    within 48h to several recipients who consolidate to one account)
    # ------------------------------------------------------------------
    n_struct = int(cfg.get("n_structuring", 4))
    struct_txn_counts = [10, 12, 14, 9]
    struct_recip_counts = [7, 8, 9, 6]
    # Keep STRUCT_01 inside the trailing 24h window with partial consolidation so stoppable > 0
    struct_hours_ago = [16, 168, 312, 456]
    thresh = float(config.THRESHOLDS["struct_threshold"])

    for s_idx in range(n_struct):
        struct_id = f"STRUCT_{s_idx + 1:02d}"
        source_acc = _add_fraud_account("structuring", struct_id, days_old=int(rng.integers(8, 25)))
        n_recips = struct_recip_counts[s_idx % len(struct_recip_counts)]
        recips = [
            _add_fraud_account("structuring", struct_id, days_old=int(rng.integers(5, 20)))
            for _ in range(n_recips)
        ]
        consolidator = _add_fraud_account("structuring", struct_id, days_old=int(rng.integers(10, 30)))

        n_splits = struct_txn_counts[s_idx % len(struct_txn_counts)]
        h_ago = min(struct_hours_ago[s_idx % len(struct_hours_ago)], max(12, (window_days - 3) * 24))
        start_ts = window_end - timedelta(hours=h_ago)
        base_amt = float(rng.uniform(thresh * 0.93, thresh * 0.985))  # e.g. ₹46,500 - ₹49,250
        struct_txn_indices: list[int] = []
        recip_totals: dict[str, float] = {r: 0.0 for r in recips}

        if s_idx == 0 and normal_pool:
            total_seed = round(n_splits * base_amt * 1.04, 2)
            struct_txn_indices.append(
                _record_fraud_txn(start_ts - timedelta(minutes=20), str(rng.choice(normal_pool)), source_acc, total_seed, "IMPS", struct_id, "structuring")
            )

        step_min = 42 if s_idx == 0 else 108
        for k in range(n_splits):
            ts = start_ts + timedelta(minutes=int(k * step_min + rng.integers(4, 25)))
            if ts > window_end - timedelta(hours=3):
                ts = window_end - timedelta(hours=3, minutes=k * 5)
            amt = round(min(thresh - 150.0, max(thresh * 0.91, base_amt + float(rng.uniform(-450, 450)))), 2)
            recip = recips[k % len(recips)]
            recip_totals[recip] += amt
            struct_txn_indices.append(
                _record_fraud_txn(ts, source_acc, recip, amt, "IMPS", struct_id, "structuring")
            )

        # Consolidation leg from recipients to single consolidator within 1-4 hours
        consol_base = start_ts + timedelta(hours=(n_splits * step_min) / 60.0 + 1.0)
        for r_i, recip in enumerate(recips):
            if recip_totals[recip] <= 0:
                continue
            # Leave last 2 recipients un-consolidated on STRUCT_01 so stoppable rupees remain
            if s_idx == 0 and r_i >= len(recips) - 2:
                continue
            c_ts = min(window_end - timedelta(minutes=15), consol_base + timedelta(minutes=r_i * 15))
            c_amt = round(recip_totals[recip] * float(rng.uniform(0.93, 0.97)), 2)
            struct_txn_indices.append(
                _record_fraud_txn(c_ts, recip, consolidator, c_amt, "IMPS", struct_id, "structuring")
            )

        planted_patterns.append(
            {
                "detector": "structuring",
                "group_id": struct_id,
                "accounts": [source_acc] + recips + [consolidator],
                "txn_indices": struct_txn_indices,
                "strength": 0.87,
                "first_flag_offset": min(6, len(struct_txn_indices) - 1),
                "evidence": {
                    "source": source_acc,
                    "txn_count": n_splits,
                    "consolidator": consolidator,
                },
            }
        )

    # ------------------------------------------------------------------
    # 5. Legitimate background noise on fraud accounts (3-5% of fraud txns)
    # ------------------------------------------------------------------
    merchants = accounts_df[accounts_df["account_type"] == "merchant"]["account_id"].tolist()
    fraud_acc_ids = list(label_rows.keys())
    noise_ratio = float(cfg.get("fraud_noise_ratio", 0.04))
    n_noise_target = max(len(fraud_acc_ids), int(round(len(fraud_txns) * noise_ratio)))

    if merchants or normal_pool:
        for i in range(n_noise_target):
            f_acc = fraud_acc_ids[i % len(fraud_acc_ids)]
            ts = window_start + timedelta(
                days=int(rng.integers(1, max(2, window_days - 4))),
                hours=int(rng.integers(9, 21)),
                minutes=int(rng.integers(0, 60)),
            )
            if merchants and (i % 2 == 0 or not normal_pool):
                dst = str(rng.choice(merchants))
                channel = "UPI_P2M"
                amt = round(float(rng.uniform(90, 950)), 2)
            else:
                dst = str(rng.choice(normal_pool))
                channel = "UPI_P2P"
                amt = round(float(rng.uniform(150, 1600)), 2)
            fraud_txns.append(
                {
                    "ts": ts.isoformat(),
                    "src": f_acc,
                    "dst": dst,
                    "amount": amt,
                    "channel": channel,
                    "status": "success",
                }
            )

    updated_accounts = pd.concat([accounts_df, pd.DataFrame(new_accounts)], ignore_index=True)
    return updated_accounts, fraud_txns, label_rows, planted_patterns, fraud_flow_refs
