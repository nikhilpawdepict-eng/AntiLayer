"""Freeze Priority and stoppable-value simulation (SPEC_ADDENDUM.md Section A).

All rupee figures are estimates on synthetic data where account balances are
inferred from recent transaction flows.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

import config
from src.detectors.base import Detection


def _ensure_ts_dt(txns_df: pd.DataFrame) -> pd.DataFrame:
    if "ts_dt" in txns_df.columns:
        return txns_df
    out = txns_df.copy()
    out["ts_dt"] = pd.to_datetime(out["ts"])
    return out


def retained_estimate(
    account_id: str,
    txns_df: pd.DataFrame,
    as_of: datetime | pd.Timestamp | str | None = None,
    retention_window_hours: int = int(config.THRESHOLDS["retention_window_hours"]),
) -> float:
    """Estimate rupees plausibly still sitting in ``account_id`` at ``as_of``.

    Formula (Addendum A): ``max(0, inflow - outflow)`` over the last
    ``retention_window_hours`` before ``as_of``.
    """
    df = _ensure_ts_dt(txns_df)
    if df.empty:
        return 0.0
    as_of_ts = pd.Timestamp(as_of) if as_of is not None else df["ts_dt"].max()
    win_start = as_of_ts - timedelta(hours=retention_window_hours)

    window_df = df[(df["ts_dt"] > win_start) & (df["ts_dt"] <= as_of_ts)]
    inflow = float(window_df.loc[window_df["dst"] == account_id, "amount"].sum())
    outflow = float(window_df.loc[window_df["src"] == account_id, "amount"].sum())
    return round(max(0.0, inflow - outflow), 2)


def compute_freeze_metrics(
    scores_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    detections: list[Detection],
    as_of: datetime | pd.Timestamp | str | None = None,
    retention_window_hours: int = int(config.THRESHOLDS["retention_window_hours"]),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach ``retained_estimate``, ``stoppable_value``, ``freeze_priority``, ``case_id``.

    Returns:
        Tuple of ``(updated_scores_df, cases_df)`` where ``cases_df`` ranks
        detected fraud cases by ``case_stoppable_value``.
    """
    df = _ensure_ts_dt(txns_df)
    as_of_ts = pd.Timestamp(as_of) if as_of is not None else (df["ts_dt"].max() if not df.empty else pd.Timestamp.now())
    win_start = as_of_ts - timedelta(hours=retention_window_hours)

    window_df = df[(df["ts_dt"] > win_start) & (df["ts_dt"] <= as_of_ts)]
    in_by_acc = window_df.groupby("dst")["amount"].sum().to_dict()
    out_by_acc = window_df.groupby("src")["amount"].sum().to_dict()

    # Map each account to its primary fraud case (ring / hub / chain / structuring)
    case_detectors = {"cycle", "mule_hub", "layering_path", "structuring"}
    acc_to_case: dict[str, tuple[float, str]] = {}
    case_members: dict[str, set[str]] = {}
    case_type: dict[str, str] = {}
    case_strength: dict[str, float] = {}

    for det in detections:
        if det.detector not in case_detectors:
            continue
        case_members.setdefault(det.group_id, set()).update(det.accounts)
        case_type[det.group_id] = det.detector
        case_strength[det.group_id] = max(case_strength.get(det.group_id, 0.0), float(det.strength))
        for acc in det.accounts:
            prev = acc_to_case.get(acc)
            if prev is None or det.strength > prev[0]:
                acc_to_case[acc] = (float(det.strength), det.group_id)

    out_scores = scores_df.copy()
    retained_vals: list[float] = []
    stoppable_vals: list[float] = []
    freeze_priorities: list[float] = []
    case_ids: list[str] = []

    for row in out_scores.itertuples(index=False):
        acc_id = str(row.account_id)
        ret = round(max(0.0, float(in_by_acc.get(acc_id, 0.0)) - float(out_by_acc.get(acc_id, 0.0))), 2)
        band = str(row.band)
        stop = ret if band in ("Medium", "High") else 0.0
        prio = round((float(row.risk_score) / 100.0) * stop, 2)

        retained_vals.append(ret)
        stoppable_vals.append(stop)
        freeze_priorities.append(prio)
        case_ids.append(acc_to_case[acc_id][1] if acc_id in acc_to_case else "")

    out_scores["retained_estimate"] = retained_vals
    out_scores["stoppable_value"] = stoppable_vals
    out_scores["freeze_priority"] = freeze_priorities
    out_scores["case_id"] = case_ids

    score_lookup = out_scores.set_index("account_id").to_dict("index")
    case_rows: list[dict[str, Any]] = []
    for cid, members in case_members.items():
        member_list = sorted(members)
        case_stop = round(sum(float(score_lookup.get(a, {}).get("stoppable_value", 0.0)) for a in member_list), 2)
        case_prio = round(sum(float(score_lookup.get(a, {}).get("freeze_priority", 0.0)) for a in member_list), 2)
        top_acc = max(
            member_list,
            key=lambda a: float(score_lookup.get(a, {}).get("freeze_priority", 0.0)),
            default="",
        )
        case_rows.append(
            {
                "case_id": cid,
                "case_type": case_type[cid],
                "member_count": len(member_list),
                "members": ";".join(member_list),
                "strength": round(case_strength[cid], 3),
                "case_stoppable_value": case_stop,
                "case_freeze_priority": case_prio,
                "top_freeze_account": top_acc,
            }
        )

    cases_df = pd.DataFrame(case_rows)
    if not cases_df.empty:
        cases_df = cases_df.sort_values("case_stoppable_value", ascending=False).reset_index(drop=True)
    return out_scores, cases_df


def simulate_freeze(
    account_id: str,
    case_accounts: set[str] | list[str],
    txns_df: pd.DataFrame,
    freeze_time: datetime | pd.Timestamp | str,
) -> dict[str, Any]:
    """Simulate freezing ``account_id`` at ``freeze_time`` (Addendum A).

    Returns separate ``prevented_first_hop`` (conservative headline figure) and
    ``downstream_exposure`` (upper bound where the same rupees may be counted
    across multiple hops), plus cumulative outflow curves with/without freeze.
    """
    df = _ensure_ts_dt(txns_df).sort_values("ts_dt")
    t_freeze = pd.Timestamp(freeze_time)
    case_set = set(case_accounts) | {account_id}

    after_df = df[df["ts_dt"] > t_freeze]
    first_hop_df = after_df[after_df["src"] == account_id]
    prevented_first_hop = round(float(first_hop_df["amount"].sum()), 2)

    # Time-respecting reachability from account_id after t_freeze
    earliest_arrival: dict[str, pd.Timestamp] = {account_id: t_freeze}
    reachable_txns: list[dict[str, Any]] = []
    seen_txn_ids: set[str] = set()

    for row in after_df.itertuples(index=False):
        src = str(row.src)
        dst = str(row.dst)
        t_row = row.ts_dt
        tid = str(row.txn_id)
        if src not in earliest_arrival:
            continue
        if t_row < earliest_arrival[src]:
            continue
        # Count direct first-hop outflows and downstream hops inside the case
        if src == account_id or (src in case_set and dst in case_set):
            if tid not in seen_txn_ids:
                seen_txn_ids.add(tid)
                reachable_txns.append({"ts": t_row, "amount": float(row.amount), "txn_id": tid})
            if dst in case_set and (dst not in earliest_arrival or t_row < earliest_arrival[dst]):
                earliest_arrival[dst] = t_row

    downstream_exposure = round(sum(item["amount"] for item in reachable_txns), 2)
    downstream_exposure = max(downstream_exposure, prevented_first_hop)

    # Mini before/after cumulative outflow timeline for the case
    case_txns = df[df["src"].isin(case_set)].copy()
    if case_txns.empty:
        timeline_df = pd.DataFrame(columns=["ts", "without_freeze", "with_freeze"])
    else:
        case_txns["without_freeze"] = case_txns["amount"].cumsum()
        kept_amt = case_txns.apply(
            lambda r: 0.0 if r["txn_id"] in seen_txn_ids else float(r["amount"]),
            axis=1,
        )
        case_txns["with_freeze"] = kept_amt.cumsum()
        timeline_df = case_txns[["ts", "without_freeze", "with_freeze"]].reset_index(drop=True)

    return {
        "account_id": account_id,
        "freeze_time": t_freeze.isoformat(),
        "prevented_first_hop": prevented_first_hop,
        "downstream_exposure": downstream_exposure,
        "affected_txn_count": len(seen_txn_ids),
        "timeline": timeline_df,
    }

