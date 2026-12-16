"""Legitimate behaviour and hard-negative generators (Spec Section 5.1, 5.2).

CURRENTLY A STUB (Day-1 tiny generator): ~188 legit accounts + 2 hard negatives.

TODO (Spec 5.1, 5.2): Expand to full scale (~2,500 accounts, ~60,000 txns)
including friend bill-splitting, family transfers, and large legitimate one-offs.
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
    """Create legitimate accounts including 1 busy merchant and 1 salary employer.

    Returns:
        Tuple of (account rows, hard-negative metadata keyed by group_id).
    """
    cfg = config.DATAGEN_CONFIG
    n_busy_merchants = int(cfg["n_busy_merchants"])
    n_salary_employers = int(cfg["n_salary_employers"])
    n_sal_emp = int(cfg["salary_employees_per_employer"])
    n_merchants = int(cfg["n_merchants"])
    n_landlords = int(cfg["n_landlords"])

    n_individuals = max(
        10,
        n_total_accounts
        - (n_busy_merchants + n_salary_employers + n_sal_emp + n_merchants + n_landlords),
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

    # 1. Busy merchant hard negative(s)
    for m in range(n_busy_merchants):
        acc = _make_account("merchant", 365, 1800, "full", float(rng.uniform(150000, 400000)))
        accounts.append(acc)
        hard_negatives[f"HN_MERCH_{m + 1:02d}"] = {
            "pattern": "hard_negative_merchant",
            "accounts": [acc["account_id"]],
        }

    # 2. Salary employer + employees hard negative(s)
    for s in range(n_salary_employers):
        emp = _make_account("salary_employer", 500, 2000, "full", float(rng.uniform(800000, 2500000)))
        accounts.append(emp)
        emp_ids: list[str] = []
        for _ in range(n_sal_emp):
            ee = _make_account("salary_employee", 180, 1500, "full", float(rng.uniform(15000, 90000)))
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
        accounts.append(_make_account("merchant", 180, 1500, "full", float(rng.uniform(40000, 180000))))

    # 4. Landlords
    for _ in range(n_landlords):
        accounts.append(_make_account("landlord", 365, 2000, "full", float(rng.uniform(60000, 250000))))

    # 5. Normal individuals (plus a small share of new_individual legit accounts)
    for i in range(n_individuals):
        if i % 15 == 0:
            acc = _make_account("new_individual", 5, 25, "min", float(rng.uniform(2000, 15000)))
        else:
            acc = _make_account("individual", 60, 1500, "full" if rng.random() > 0.15 else "min", float(rng.uniform(5000, 80000)))
        accounts.append(acc)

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
    """Generate legitimate P2P, merchant, salary, and landlord transactions."""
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

    def _daytime_ts(day_offset: int | None = None) -> datetime:
        if day_offset is None:
            day_offset = int(rng.integers(0, window_days))
        hour = int(np.clip(rng.normal(14.5, 4.0), 7, 22))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        return window_start + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)

    # 1. Busy merchant: high fan-in (many unique payers), low pass-through
    for merch_id in busy_merchant_ids:
        payers = [a for a in individuals if a != merch_id]
        n_shoppers = min(len(payers), max(90, int(len(payers) * 0.75)))
        chosen_payers = rng.choice(payers, size=n_shoppers, replace=False)
        for payer in chosen_payers:
            n_visits = int(rng.integers(2, 5))
            for _ in range(n_visits):
                amt = round(float(np.clip(rng.lognormal(5.8, 0.7), 60.0, 4500.0)), 2)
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
        # Only 2 occasional supplier payouts (low forward ratio, kept funds)
        if regular_merchants:
            for day in (10, 24):
                supplier = str(rng.choice(regular_merchants))
                if supplier != merch_id:
                    txns.append(
                        {
                            "ts": _daytime_ts(day).isoformat(),
                            "src": merch_id,
                            "dst": supplier,
                            "amount": round(float(rng.uniform(12000, 25000)), 2),
                            "channel": "NEFT",
                            "status": "success",
                        }
                    )

    # 2. Salary employer: regular fan-out on fixed day of month
    for info in hard_negatives.values():
        if info["pattern"] != "hard_negative_salary":
            continue
        employer = info["employer"]
        salary_day = min(16, window_days - 2)  # Dec 1 inside Nov 15 - Dec 15 window
        for emp_id in info["employees"]:
            base_sal = float(rng.uniform(32000, 68000))
            amt = round(base_sal, 2)
            ts = window_start + timedelta(
                days=salary_day,
                hours=10,
                minutes=int(rng.integers(0, 15)),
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

    # 3. Landlord monthly rent payments
    for i, ll in enumerate(landlords):
        if i < len(individuals):
            tenant = individuals[i]
            rent_amt = round(float(rng.choice([12000, 15000, 18000, 22000, 28000])), 2)
            txns.append(
                {
                    "ts": _daytime_ts(min(18, window_days - 1)).isoformat(),
                    "src": tenant,
                    "dst": ll,
                    "amount": rent_amt,
                    "channel": "IMPS",
                    "status": "success",
                }
            )

    # 4. Normal P2P and P2M background traffic to reach target_txns
    remaining = max(100, target_txns - len(txns))
    circles: dict[str, list[str]] = {}
    for acc in individuals:
        peers = [p for p in individuals if p != acc]
        k = min(len(peers), int(rng.integers(3, 8)))
        circles[acc] = [str(x) for x in rng.choice(peers, size=k, replace=False)]

    for _ in range(remaining):
        src = str(rng.choice(individuals))
        if regular_merchants and rng.random() < 0.35:
            dst = str(rng.choice(regular_merchants))
            channel = "UPI_P2M"
            amt = round(float(np.clip(rng.lognormal(5.6, 0.8), 40.0, 6000.0)), 2)
        else:
            dst = str(rng.choice(circles[src]))
            channel = "UPI_P2P" if rng.random() < 0.88 else "IMPS"
            amt = round(float(np.clip(rng.lognormal(6.3, 0.9), 50.0, 12000.0)), 2)

        sec_offset = int(rng.integers(0, window_seconds))
        ts = window_start + timedelta(seconds=sec_offset)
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

