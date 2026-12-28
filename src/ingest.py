"""Custom CSV Ingestion & Live Transaction / Pattern Injector.

Allows investigators or hackathon judges to:
1. Upload a custom transactions CSV (and optional accounts CSV), validate &
   normalise schemas, and run the full AntiLayer detection + Hybrid ML pipeline.
2. Inject live transfers or synthetic mule rings / layering bursts into the active
   dataset and observe the before-vs-after detections and risk score deltas.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.pipeline import run_pipeline

REQUIRED_TXN_ALIASES: dict[str, tuple[str, ...]] = {
    "src": ("src", "sender", "from", "from_account", "source", "payer"),
    "dst": ("dst", "receiver", "to", "to_account", "target", "payee"),
    "amount": ("amount", "amt", "value", "inr", "txn_amount"),
}


def normalize_uploaded_transactions(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalise an uploaded CSV into AntiLayer's ``transactions.csv`` schema."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded transactions CSV is empty.")

    df = raw_df.copy()
    lower_map = {str(c).strip().lower(): c for c in df.columns}

    rename_map: dict[str, str] = {}
    for canonical, aliases in REQUIRED_TXN_ALIASES.items():
        found = next((lower_map[a] for a in aliases if a in lower_map), None)
        if found is None:
            raise ValueError(
                f"Missing required column '{canonical}' (accepted aliases: {', '.join(aliases)})."
            )
        rename_map[str(found)] = canonical

    # Optional columns
    for opt, aliases in {
        "txn_id": ("txn_id", "id", "transaction_id", "utr"),
        "ts": ("ts", "timestamp", "date", "datetime", "time"),
        "channel": ("channel", "mode", "payment_mode", "type"),
        "status": ("status", "txn_status"),
    }.items():
        found = next((lower_map[a] for a in aliases if a in lower_map), None)
        if found is not None and found not in rename_map:
            rename_map[str(found)] = opt

    df = df.rename(columns=rename_map)
    df["src"] = df["src"].astype(str).str.strip()
    df["dst"] = df["dst"].astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["src", "dst", "amount"])
    df = df[(df["src"] != "") & (df["dst"] != "") & (df["src"] != df["dst"]) & (df["amount"] > 0)].copy()

    if df.empty:
        raise ValueError("No valid positive transfers (src != dst, amount > 0) found in uploaded CSV.")

    if "ts" not in df.columns:
        base_t = datetime(2026, 12, 14, 9, 0, 0)
        df["ts"] = [(base_t + timedelta(minutes=i * 5)).isoformat() for i in range(len(df))]
    else:
        parsed_ts = pd.to_datetime(df["ts"], errors="coerce")
        if parsed_ts.isna().all():
            raise ValueError("Could not parse timestamps in 'ts' column.")
        df = df.loc[parsed_ts.notna()].copy()
        df["ts"] = parsed_ts.loc[df.index].dt.strftime("%Y-%m-%dT%H:%M:%S")

    if "channel" not in df.columns:
        df["channel"] = "UPI_P2P"
    else:
        df["channel"] = df["channel"].fillna("UPI_P2P").astype(str)

    if "status" not in df.columns:
        df["status"] = "success"
    else:
        df["status"] = df["status"].fillna("success").astype(str)
        succ = df[df["status"].str.lower() == "success"]
        if not succ.empty:
            df = succ.copy()

    df = df.sort_values("ts").reset_index(drop=True)
    if "txn_id" not in df.columns:
        df["txn_id"] = [f"UP{i + 1:06d}" for i in range(len(df))]
    else:
        df["txn_id"] = df["txn_id"].astype(str)

    return df[["txn_id", "ts", "src", "dst", "amount", "channel", "status"]]


def normalize_or_infer_accounts(
    txns_df: pd.DataFrame,
    raw_accounts_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Validate uploaded accounts CSV or infer missing accounts from ``txns_df``."""
    all_ids = sorted(set(txns_df["src"].astype(str)) | set(txns_df["dst"].astype(str)))
    existing_map: dict[str, dict[str, Any]] = {}

    if raw_accounts_df is not None and not raw_accounts_df.empty and "account_id" in raw_accounts_df.columns:
        for row in raw_accounts_df.to_dict("records"):
            existing_map[str(row["account_id"]).strip()] = row

    rows: list[dict[str, Any]] = []
    for aid in all_ids:
        rec = existing_map.get(aid, {})
        rows.append(
            {
                "account_id": aid,
                "account_type": str(rec.get("account_type", "individual") or "individual"),
                "created_date": str(rec.get("created_date", "2025-06-01") or "2025-06-01"),
                "bank": str(rec.get("bank", "UPI_BANK") or "UPI_BANK"),
                "city": str(rec.get("city", "Pune") or "Pune"),
                "kyc_tier": str(rec.get("kyc_tier", "full") or "full"),
                "avg_balance": float(rec.get("avg_balance", 25000.0) or 25000.0),
            }
        )
    return pd.DataFrame(rows)


def ingest_custom_dataset(
    raw_txns_df: pd.DataFrame,
    raw_accounts_df: pd.DataFrame | None = None,
    data_dir: Path | str = config.DATA_DIR,
    outputs_dir: Path | str = config.OUTPUTS_DIR,
) -> dict[str, Any]:
    """Write normalised custom CSVs (removing stale ground truth) and run pipeline."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    txns_df = normalize_uploaded_transactions(raw_txns_df)
    accounts_df = normalize_or_infer_accounts(txns_df, raw_accounts_df)

    # Remove old synthetic labels/flows/devices so uploaded data isn't mismatched
    for stale in ("labels.csv", "fraud_flows.csv", "devices.csv"):
        p = data_path / stale
        if p.exists():
            p.unlink()

    accounts_df.to_csv(data_path / "accounts.csv", index=False)
    txns_df.to_csv(data_path / "transactions.csv", index=False)

    summary = run_pipeline(data_dir=data_path, outputs_dir=outputs_dir)
    summary["source"] = "custom_upload"
    return summary


def inject_live_pattern(
    pattern_type: str,
    amount: float = 48000.0,
    custom_src: str | None = None,
    custom_dst: str | None = None,
    shared_device_id: str | None = None,
    data_dir: Path | str = config.DATA_DIR,
    outputs_dir: Path | str = config.OUTPUTS_DIR,
) -> dict[str, Any]:
    """Inject a live transfer, mule ring, or layering chain into active data and re-score."""
    data_path = Path(data_dir)
    accounts_df = pd.read_csv(data_path / "accounts.csv")
    txns_df = pd.read_csv(data_path / "transactions.csv")
    devices_path = data_path / "devices.csv"
    devices_df = (
        pd.read_csv(devices_path)
        if devices_path.exists()
        else pd.DataFrame(columns=["account_id", "device_id", "ip_subnet", "device_os"])
    )

    max_ts = pd.to_datetime(txns_df["ts"]).max().to_pydatetime() if not txns_df.empty else datetime(2026, 12, 14, 18, 0, 0)
    next_txn_num = len(txns_df) + 1
    next_acc_num = len(accounts_df) + 1

    new_accs: list[dict[str, Any]] = []
    new_txns: list[dict[str, Any]] = []
    new_devs: list[dict[str, Any]] = []
    injected_accounts: list[str] = []

    def _new_acc(acc_type: str = "individual", dev_id: str | None = None) -> str:
        nonlocal next_acc_num
        aid = f"ACC{next_acc_num:05d}"
        next_acc_num += 1
        new_accs.append(
            {
                "account_id": aid,
                "account_type": acc_type,
                "created_date": (max_ts - timedelta(days=15 if acc_type == "new_individual" else 220)).date().isoformat(),
                "bank": "HDFC_SIM",
                "city": "Pune",
                "kyc_tier": "min" if acc_type == "new_individual" else "full",
                "avg_balance": 3200.0,
            }
        )
        new_devs.append(
            {
                "account_id": aid,
                "device_id": dev_id or f"DEV_INJ_{aid}",
                "ip_subnet": "103.99.250.0/24" if dev_id else "103.114.44.0/24",
                "device_os": "Android",
            }
        )
        injected_accounts.append(aid)
        return aid

    def _add_txn(ts: datetime, s: str, d: str, amt: float, chan: str = "IMPS") -> None:
        nonlocal next_txn_num
        new_txns.append(
            {
                "txn_id": f"INJ{next_txn_num:06d}",
                "ts": ts.replace(microsecond=0).isoformat(),
                "src": s,
                "dst": d,
                "amount": round(float(amt), 2),
                "channel": chan,
                "status": "success",
            }
        )
        next_txn_num += 1

    if pattern_type == "Mule Ring (4 Accounts + Shared Device)":
        dev_tag = shared_device_id or f"DEV_INJ_RING_{len(txns_df) % 100:02d}"
        ring = [_new_acc("individual" if i % 2 == 0 else "new_individual", dev_tag) for i in range(4)]
        cur_t = max_ts - timedelta(hours=8)
        cur_amt = max(15000.0, float(amount))
        for _lap in range(3):
            for hop in range(4):
                cur_t += timedelta(minutes=22)
                cur_amt = round(cur_amt * 0.97, 2)
                _add_txn(cur_t, ring[hop], ring[(hop + 1) % 4], cur_amt, "UPI_P2P")
    elif pattern_type == "Rapid Layering Chain (5 Accounts)":
        chain = [_new_acc("new_individual" if i in (1, 2) else "individual") for i in range(5)]
        cur_t = max_ts - timedelta(hours=5)
        cur_amt = max(25000.0, float(amount))
        for hop in range(4):
            cur_t += timedelta(minutes=11)
            cur_amt = round(cur_amt * 0.95, 2)
            _add_txn(cur_t, chain[hop], chain[hop + 1], cur_amt, "IMPS")
    elif pattern_type == "Structuring Burst (7 Splits < INR 50k)":
        src_acc = custom_src or _new_acc("individual")
        if src_acc not in injected_accounts:
            injected_accounts.append(src_acc)
        recips = [_new_acc("individual") for _ in range(7)]
        split_amt = min(49500.0, max(45500.0, float(amount)))
        cur_t = max_ts - timedelta(hours=6)
        for r in recips:
            cur_t += timedelta(minutes=18)
            _add_txn(cur_t, src_acc, r, split_amt, "IMPS")
    else:
        # Single custom transfer
        s = custom_src or accounts_df["account_id"].iloc[0]
        d = custom_dst or accounts_df["account_id"].iloc[min(1, len(accounts_df) - 1)]
        if s == d:
            raise ValueError("Sender and receiver must be different accounts.")
        _add_txn(max_ts - timedelta(minutes=5), str(s), str(d), float(amount), "IMPS")
        injected_accounts.extend([str(s), str(d)])

    if new_accs:
        accounts_df = pd.concat([accounts_df, pd.DataFrame(new_accs)], ignore_index=True)
    if new_txns:
        txns_df = pd.concat([txns_df, pd.DataFrame(new_txns)], ignore_index=True)
    if new_devs and not devices_df.empty:
        devices_df = pd.concat([devices_df, pd.DataFrame(new_devs)], ignore_index=True)
        devices_df.to_csv(devices_path, index=False)

    # Keep labels.csv in sync if present so Evaluation page never crashes on missing IDs
    labels_path = data_path / "labels.csv"
    if labels_path.exists() and new_accs:
        labels_df = pd.read_csv(labels_path, keep_default_na=False)
        extra_lbl = pd.DataFrame(
            [
                {
                    "account_id": a["account_id"],
                    "is_fraud": 1,
                    "pattern": "injected_live",
                    "group_id": "LIVE_INJECT",
                }
                for a in new_accs
            ]
        )
        pd.concat([labels_df, extra_lbl], ignore_index=True).to_csv(labels_path, index=False)

    accounts_df.to_csv(data_path / "accounts.csv", index=False)
    txns_df.to_csv(data_path / "transactions.csv", index=False)

    summary = run_pipeline(data_dir=data_path, outputs_dir=outputs_dir)
    summary["injected_accounts"] = list(dict.fromkeys(injected_accounts))
    summary["injected_txns"] = len(new_txns)
    return summary
