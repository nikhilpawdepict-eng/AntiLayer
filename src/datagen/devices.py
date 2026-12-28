"""Synthetic device and IP footprint generator (MuleHunter-inspired companion table).

Generates ``data/devices.csv`` without altering the frozen schemas of
``accounts.csv`` or ``transactions.csv``. Models both:
- Syndicate shared burner/operator devices & IP subnets across subsets of fraud groups.
- Innocent shared household devices / home Wi-Fi subnets on family groups and normal noise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_CITY_IP_PREFIX: dict[str, str] = {
    "Mumbai": "103.21",
    "Bengaluru": "103.48",
    "Delhi": "103.72",
    "Hyderabad": "103.89",
    "Pune": "103.114",
    "Chennai": "103.132",
    "Kolkata": "103.151",
    "Ahmedabad": "103.168",
    "Jaipur": "103.184",
    "Kochi": "103.204",
}


def generate_device_footprints(
    rng: np.random.Generator,
    accounts_df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create ``device_id``, ``ip_subnet``, and ``device_os`` per account."""
    label_lookup = labels_df.set_index("account_id").to_dict("index") if not labels_df.empty else {}
    acc_rows = accounts_df.to_dict("records")

    # Group fraud accounts and family accounts by group_id
    fraud_groups: dict[str, list[str]] = {}
    family_groups: dict[str, list[str]] = {}
    for aid, info in label_lookup.items():
        gid = str(info.get("group_id", ""))
        if not gid:
            continue
        if int(info.get("is_fraud", 0)) == 1:
            fraud_groups.setdefault(gid, []).append(str(aid))
        elif str(info.get("pattern", "")) == "hard_negative_family":
            family_groups.setdefault(gid, []).append(str(aid))

    assigned_device: dict[str, str] = {}
    assigned_ip: dict[str, str] = {}
    assigned_os: dict[str, str] = {}

    # 1. Assign shared operator devices to ~60% of members in most fraud groups
    op_counter = 1
    for gid in sorted(fraud_groups):
        members = sorted(fraud_groups[gid])
        if len(members) < 2:
            continue
        # Leave 1 group with distinct devices so detection isn't trivially 100% device-driven
        if gid.endswith("04"):
            continue
        n_shared = max(2, min(4, int(round(len(members) * 0.60))))
        shared_dev = f"DEV_OP_{op_counter:03d}"
        shared_ip = f"103.99.{10 + (op_counter % 200)}.0/24"
        op_counter += 1
        for aid in members[:n_shared]:
            assigned_device[aid] = shared_dev
            assigned_ip[aid] = shared_ip
            assigned_os[aid] = "Android"

    # 2. Innocent hard-negative families: share home Wi-Fi IP or a family tablet (~50% of groups)
    fam_counter = 1
    for gid in sorted(family_groups):
        members = sorted(family_groups[gid])
        if len(members) >= 2 and fam_counter % 2 == 1:
            fam_ip = f"192.168.{fam_counter}.0/24"
            fam_dev = f"DEV_FAM_{fam_counter:03d}"
            for idx, aid in enumerate(members):
                assigned_ip[aid] = fam_ip
                if idx < 2:
                    assigned_device[aid] = fam_dev
                    assigned_os[aid] = "Android"
        fam_counter += 1

    # 3. Assign unique devices & city-based IPs to all remaining accounts
    dev_idx = 1
    records: list[dict[str, Any]] = []
    for row in acc_rows:
        aid = str(row["account_id"])
        acc_type = str(row.get("account_type", "individual"))
        city = str(row.get("city", "Mumbai"))
        prefix = _CITY_IP_PREFIX.get(city, "103.55")

        if aid in assigned_device:
            dev_id = assigned_device[aid]
        elif acc_type == "merchant":
            dev_id = f"DEV_POS_{dev_idx:05d}"
            dev_idx += 1
        elif acc_type == "salary_employer":
            dev_id = f"DEV_CORP_{dev_idx:05d}"
            dev_idx += 1
        else:
            dev_id = f"DEV_{dev_idx:05d}"
            dev_idx += 1

        ip_sub = assigned_ip.get(aid, f"{prefix}.{int(rng.integers(1, 250))}.0/24")
        os_name = assigned_os.get(
            aid,
            "POS_Terminal" if acc_type == "merchant" else ("Web_ERP" if acc_type == "salary_employer" else str(rng.choice(["Android", "Android", "iOS"]))),
        )
        records.append(
            {
                "account_id": aid,
                "device_id": dev_id,
                "ip_subnet": ip_sub,
                "device_os": os_name,
            }
        )

    return pd.DataFrame(records, columns=["account_id", "device_id", "ip_subnet", "device_os"])
