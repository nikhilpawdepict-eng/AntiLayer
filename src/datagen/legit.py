"""Legitimate behaviour and hard-negative generators (Spec Section 5.1, 5.2).

Generates legitimate accounts (individuals, merchants, salary employers and
employees, landlords, new individuals) and all five hard-negative typologies:
1. Busy merchants (200-600 unique payers, low pass-through)
2. Salary accounts (regular fixed-date fan-out)
3. Friend bill-splitting (small cycles spread over days)
4. Family transfers (repeated same-amount transfers between 2-3 accounts)
5. Large legitimate one-offs (single big payment, no onward movement)
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

import config


def generate_legit_accounts(
    rng: np.random.Generator,
    n_total_accounts: int,
    window_start: datetime,
    window_days: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Create legitimate accounts and assign all five hard-negative cohorts.

    Returns:
        Tuple of ``(account rows, hard-negative metadata keyed by group_id)``.
    """
    cfg = config.DATAGEN_CONFIG
    n_busy_merchants = int(cfg["n_busy_merchants"])
    n_salary_employers = int(cfg["n_salary_employers"])
    n_sal_emp = int(cfg["salary_employees_per_employer"])
    n_merchants = int(cfg["n_merchants"])
    n_landlords = int(cfg["n_landlords"])
    n_bill_split = int(cfg.get("n_bill_split_groups", 10))
    n_family = int(cfg.get("n_family_groups", 12))
    n_oneoff = int(cfg.get("n_large_oneoff", 12))

    total_sal_employees = n_salary_employers * n_sal_emp
    n_individuals = max(
        50,
        n_total_accounts
        - (n_busy_merchants + n_salary_employers + total_sal_employees + n_merchants + n_landlords),
    )

    accounts: list[dict[str, Any]] = []
    hard_negatives: dict[str, dict[str, Any]] = {}
    idx = 1

    def _make_account(
        acc_type: str,
        created_days_ago_min: int = 90,
        created_days_ago_max: int = 1200,
        kyc_tier: str = "full",
        avg_balance: float = 25000.0,
    ) -> dict[str, Any]:
        nonlocal idx
        acc_id = f"ACC{idx:05d}"
        idx += 1
        days_ago = int(rng.integers(created_days_ago_min, created_days_ago_max + 1))
        created_dt = (window_start - timedelta(days=days_ago)).date().isoformat()
        return {
            "account_id": acc_id,
            "account_type": acc_type,
            "created_date": created_dt,
            "bank": str(rng.choice(config.BANKS)),
            "city": str(rng.choice(config.CITIES)),
            "kyc_tier": kyc_tier,
            "avg_balance": round(float(avg_balance), 2),
        }

    # 1. Busy merchant hard negatives
    for m in range(n_busy_merchants):
        acc = _make_account("merchant", 365, 1800, "full", float(rng.uniform(180000, 500000)))
        accounts.append(acc)
        hard_negatives[f"HN_MERCH_{m + 1:02d}"] = {
            "pattern": "hard_negative_merchant",
            "accounts": [acc["account_id"]],
        }

    # 2. Salary employers + employees hard negatives
    for s in range(n_salary_employers):
        emp = _make_account("salary_employer", 500, 2000, "full", float(rng.uniform(900000, 3000000)))
        accounts.append(emp)
        emp_ids: list[str] = []
        for _ in range(n_sal_emp):
            ee = _make_account("salary_employee", 180, 1500, "full", float(rng.uniform(15000, 95000)))
            accounts.append(ee)
            emp_ids.append(ee["account_id"])
        hard_negatives[f"HN_SAL_{s + 1:02d}"] = {
            "pattern": "hard_negative_salary",
            "employer": emp["account_id"],
            "employees": emp_ids,
            "accounts": [emp["account_id"]],
        }

    # 3. Normal merchants
    for _ in range(n_merchants):
        accounts.append(_make_account("merchant", 180, 1500, "full", float(rng.uniform(40000, 200000))))

    # 4. Landlords
    for _ in range(n_landlords):
        accounts.append(_make_account("landlord", 365, 2000, "full", float(rng.uniform(60000, 250000))))

    # 5. Normal individuals (plus a small share of new_individual legit accounts)
    individual_ids: list[str] = []
    for i in range(n_individuals):
        if i % 15 == 0:
            acc = _make_account("new_individual", 5, 28, "min", float(rng.uniform(2500, 18000)))
        else:
            acc = _make_account(
                "individual",
                60,
                1500,
                "full" if rng.random() > 0.15 else "min",
                float(rng.uniform(5000, 90000)),
            )
            individual_ids.append(acc["account_id"])
        accounts.append(acc)

    # Disjoint pool allocation for bill-splitting, family, and one-off hard negatives
    shuffled = list(rng.permutation(individual_ids))
    cursor = 0

    for b in range(n_bill_split):
        g_size = int(rng.integers(3, 6))
        if cursor + g_size > len(shuffled):
            break
        members = [str(x) for x in shuffled[cursor : cursor + g_size]]
        cursor += g_size
        hard_negatives[f"HN_SPLIT_{b + 1:02d}"] = {
            "pattern": "hard_negative_split",
            "accounts": members,
        }

    for f_idx in range(n_family):
        f_size = int(rng.integers(2, 4))
        if cursor + f_size > len(shuffled):
            break
        members = [str(x) for x in shuffled[cursor : cursor + f_size]]
        cursor += f_size
        hard_negatives[f"HN_FAM_{f_idx + 1:02d}"] = {
            "pattern": "hard_negative_family",
            "accounts": members,
        }

    for o_idx in range(n_oneoff):
        if cursor + 2 > len(shuffled):
            break
        payer = str(shuffled[cursor])
        payee = str(shuffled[cursor + 1])
        cursor += 2
        hard_negatives[f"HN_ONEOFF_{o_idx + 1:02d}"] = {
            "pattern": "hard_negative_oneoff",
            "payer": payer,
            "payee": payee,
            "accounts": [payer, payee],
        }

    _ = window_days
    return accounts, hard_negatives


def generate_legit_transactions(
    rng: np.random.Generator,
    accounts_df: pd.DataFrame,
    hard_negatives: dict[str, dict[str, Any]],
    window_start: datetime,
    window_days: int,
    target_txns: int,
) -> list[dict[str, Any]]:
    """Generate legitimate P2P, merchant, salary, landlord, and hard-negative transactions."""
    txns: list[dict[str, Any]] = []
    window_seconds = window_days * 24 * 3600

    individuals = accounts_df[
        accounts_df["account_type"].isin(["individual", "new_individual", "salary_employee"])
    ]["account_id"].tolist()
    merchants = accounts_df[accounts_df["account_type"] == "merchant"]["account_id"].tolist()
    landlords = accounts_df[accounts_df["account_type"] == "landlord"]["account_id"].tolist()

    busy_merchant_ids = {
        acc
        for info in hard_negatives.values()
        if info["pattern"] == "hard_negative_merchant"
        for acc in info["accounts"]
    }
    regular_merchants = [m for m in merchants if m not in busy_merchant_ids]
    oneoff_protected = {
        acc
        for info in hard_negatives.values()
        if info["pattern"] == "hard_negative_oneoff"
        for acc in info["accounts"]
    }

    def _daytime_ts(day_offset: int | None = None) -> datetime:
        if day_offset is None:
            day_offset = int(rng.integers(0, window_days))
        hour = int(np.clip(rng.normal(14.5, 4.0), 7, 22))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        return window_start + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)

    # 1. Busy merchants: 200-600 unique payers, low pass-through (<10% occasional supplier payouts)
    for merch_id in sorted(busy_merchant_ids):
        payers = [a for a in individuals if a != merch_id]
        n_shoppers = min(len(payers), int(rng.integers(240, 560)))
        chosen_payers = rng.choice(payers, size=n_shoppers, replace=False)
        total_merch_inflow = 0.0
        for payer in chosen_payers:
            n_visits = int(rng.integers(1, 4))
            for _ in range(n_visits):
                amt = round(float(np.clip(rng.lognormal(5.7, 0.7), 50.0, 4200.0)), 2)
                total_merch_inflow += amt
                txns.append(
                    {
                        "ts": _daytime_ts().isoformat(),
                        "src": str(payer),
                        "dst": merch_id,
                        "amount": amt,
                        "channel": "UPI_P2M",
                        "status": "success",
                    }
                )
        # Occasional supplier payouts (<12% of total inflow, spaced days apart)
        if regular_merchants:
            for day in (8, 17, 26):
                supplier = str(rng.choice(regular_merchants))
                if supplier != merch_id:
                    payout = round(total_merch_inflow * float(rng.uniform(0.02, 0.035)), 2)
                    txns.append(
                        {
                            "ts": _daytime_ts(min(day, window_days - 1)).isoformat(),
                            "src": merch_id,
                            "dst": supplier,
                            "amount": max(5000.0, payout),
                            "channel": "NEFT",
                            "status": "success",
                        }
                    )

    # 2. Salary employers: regular fan-out on fixed payroll day (1st of month -> day 16 in Nov 15-Dec 15)
    for info in hard_negatives.values():
        if info["pattern"] != "hard_negative_salary":
            continue
        employer = info["employer"]
        salary_day = min(16, window_days - 2)
        base_band = float(rng.uniform(35000, 65000))
        for emp_id in info["employees"]:
            amt = round(base_band * float(rng.uniform(0.92, 1.08)), 2)
            ts = window_start + timedelta(
                days=salary_day,
                hours=10,
                minutes=int(rng.integers(0, 12)),
                seconds=int(rng.integers(0, 60)),
            )
            txns.append(
                {
                    "ts": ts.isoformat(),
                    "src": employer,
                    "dst": emp_id,
                    "amount": amt,
                    "channel": "NEFT",
                    "status": "success",
                }
            )

    # 3. Landlords: monthly same-amount rent inflow from steady tenants
    tenant_pool = [a for a in individuals if a not in oneoff_protected]
    for i, ll in enumerate(landlords):
        if i < len(tenant_pool):
            tenant = tenant_pool[i]
            rent_amt = round(float(rng.choice([12000, 15000, 18000, 22000, 28000, 35000])), 2)
            txns.append(
                {
                    "ts": _daytime_ts(min(17 + (i % 4), window_days - 1)).isoformat(),
                    "src": tenant,
                    "dst": ll,
                    "amount": rent_amt,
                    "channel": "IMPS",
                    "status": "success",
                }
            )

    # 4. Friend bill-splitting (small ₹100-₹1,800 cycles spread across 3-9 days)
    for info in hard_negatives.values():
        if info["pattern"] != "hard_negative_split":
            continue
        members = info["accounts"]
        anchor = members[0]
        start_day = int(rng.integers(2, max(3, window_days - 10)))
        if regular_merchants:
            txns.append(
                {
                    "ts": _daytime_ts(start_day).isoformat(),
                    "src": anchor,
                    "dst": str(rng.choice(regular_merchants)),
                    "amount": round(float(rng.uniform(1200, 3600)), 2),
                    "channel": "UPI_P2M",
                    "status": "success",
                }
            )
        # Small reimbursements & reciprocal splits over multiple days (not rapid high-value ring)
        for offset, peer in enumerate(members[1:], start=1):
            pay_amt = round(float(rng.uniform(220, 880)), 2)
            txns.append(
                {
                    "ts": _daytime_ts(min(start_day + offset * 2, window_days - 1)).isoformat(),
                    "src": peer,
                    "dst": anchor,
                    "amount": pay_amt,
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )
        # Small reverse hop forming a multi-day low-value cycle
        if len(members) >= 3:
            txns.append(
                {
                    "ts": _daytime_ts(min(start_day + 5, window_days - 1)).isoformat(),
                    "src": anchor,
                    "dst": members[1],
                    "amount": round(float(rng.uniform(180, 650)), 2),
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )
            txns.append(
                {
                    "ts": _daytime_ts(min(start_day + 8, window_days - 1)).isoformat(),
                    "src": members[1],
                    "dst": members[2],
                    "amount": round(float(rng.uniform(160, 580)), 2),
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )

    # 5. Family transfers (repeated same-amount transfers between 2-3 accounts)
    for info in hard_negatives.values():
        if info["pattern"] != "hard_negative_family":
            continue
        members = info["accounts"]
        fixed_amt = round(float(rng.choice([5000, 8000, 10000, 15000, 20000])), 2)
        for week_day in (3, 10, 17, 24):
            if week_day >= window_days:
                continue
            txns.append(
                {
                    "ts": _daytime_ts(week_day).isoformat(),
                    "src": members[0],
                    "dst": members[1],
                    "amount": fixed_amt,
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )
        if len(members) == 3:
            txns.append(
                {
                    "ts": _daytime_ts(min(14, window_days - 1)).isoformat(),
                    "src": members[1],
                    "dst": members[2],
                    "amount": round(fixed_amt * 0.5, 2),
                    "channel": "UPI_P2P",
                    "status": "success",
                }
            )

    # 6. Large legitimate one-offs (rent deposit / vehicle purchase, no onward movement)
    for info in hard_negatives.values():
        if info["pattern"] != "hard_negative_oneoff":
            continue
        oneoff_amt = round(float(rng.uniform(75000, 240000)), 2)
        day = int(rng.integers(2, max(3, window_days - 3)))
        txns.append(
            {
                "ts": _daytime_ts(day).isoformat(),
                "src": info["payer"],
                "dst": info["payee"],
                "amount": oneoff_amt,
                "channel": "NEFT",
                "status": "success",
            }
        )

    # 7. Normal P2P and P2M background traffic to reach target_txns
    remaining = max(200, target_txns - len(txns))
    bg_pool = [a for a in individuals if a not in oneoff_protected]
    circles: dict[str, list[str]] = {}
    for acc in bg_pool:
        k = int(rng.integers(3, 8))
        # Fast random sampling without replacing full list scan
        picks = rng.choice(len(bg_pool), size=min(len(bg_pool), k + 1), replace=False)
        peers = [bg_pool[p] for p in picks if bg_pool[p] != acc][:k]
        circles[acc] = peers

    # Vectorized generation of background txns for speed (~55k txns in <0.5s)
    src_choices = rng.choice(bg_pool, size=remaining)
    is_merch = rng.random(remaining) < 0.36
    is_imps = rng.random(remaining) >= 0.88
    sec_offsets = rng.integers(0, window_seconds, size=remaining)
    merch_amts = np.round(np.clip(rng.lognormal(5.5, 0.8, size=remaining), 40.0, 5500.0), 2)
    p2p_amts = np.round(np.clip(rng.lognormal(6.2, 0.85, size=remaining), 50.0, 10000.0), 2)
    merch_picks = rng.choice(regular_merchants, size=remaining) if regular_merchants else None

    for i in range(remaining):
        src = str(src_choices[i])
        if merch_picks is not None and bool(is_merch[i]):
            dst = str(merch_picks[i])
            channel = "UPI_P2M"
            amt = float(merch_amts[i])
        else:
            peer_list = circles[src]
            dst = peer_list[int(rng.integers(0, len(peer_list)))] if peer_list else src
            if dst == src:
                continue
            channel = "IMPS" if bool(is_imps[i]) else "UPI_P2P"
            amt = float(p2p_amts[i])

        ts = window_start + timedelta(seconds=int(sec_offsets[i]))
        txns.append(
            {
                "ts": ts.isoformat(),
                "src": src,
                "dst": dst,
                "amount": amt,
                "channel": channel,
                "status": "success",
            }
        )

    return txns
