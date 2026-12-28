"""Real-Time Pre-Settlement Transfer Risk Check (Live Guard).

Evaluates a proposed transfer ``(src -> dst, amount, channel)`` before
settlement in milliseconds, combining:
- Sender & receiver graph risk scores and active case memberships
- Shared device / IP footprint correlation
- Structuring near-threshold & rapid pass-through velocity checks
- Short-hop cycle completion check on ``G_agg``
- Legitimate merchant / salary employer protection guards
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

import config


def evaluate_live_transfer(
    src: str,
    dst: str,
    amount: float,
    channel: str,
    scores_df: pd.DataFrame,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    peer_df: pd.DataFrame,
    G_agg: nx.DiGraph | None = None,
    devices_df: pd.DataFrame | None = None,
    override_src_device: str | None = None,
) -> dict[str, Any]:
    """Score a proposed transfer before settlement and return ALLOW / HOLD / BLOCK."""
    if src == dst or amount <= 0:
        return {
            "decision": "HOLD FOR REVIEW",
            "transfer_risk_score": 50,
            "reasons": ["Sender and receiver must be distinct accounts with a positive rupee amount."],
            "innocent_checks": [],
            "device_match": {"shared_device": False, "shared_ip": False, "src_device": "", "dst_device": ""},
            "src_score": 0,
            "dst_score": 0,
            "estimated_exposure_inr": float(max(0.0, amount)),
        }

    score_map = scores_df.set_index("account_id").to_dict("index") if not scores_df.empty else {}
    acc_map = accounts_df.set_index("account_id").to_dict("index") if not accounts_df.empty else {}
    peer_map = peer_df.set_index("account_id").to_dict("index") if not peer_df.empty else {}
    dev_map = (
        devices_df.set_index("account_id").to_dict("index")
        if devices_df is not None and not devices_df.empty and "account_id" in devices_df.columns
        else {}
    )

    src_info = score_map.get(src, {})
    dst_info = score_map.get(dst, {})
    src_acc = acc_map.get(src, {})
    dst_acc = acc_map.get(dst, {})
    src_peer = peer_map.get(src, {})
    dst_peer = peer_map.get(dst, {})

    src_score = int(src_info.get("risk_score", 0))
    dst_score = int(dst_info.get("risk_score", 0))
    src_type = str(src_acc.get("account_type", "individual"))
    dst_type = str(dst_acc.get("account_type", "individual"))
    dst_pass = float(dst_peer.get("pass_ratio", 0.0))
    dst_dwell = float(dst_peer.get("median_dwell_min", 43200.0))

    reasons: list[str] = []
    innocent_checks: list[str] = []
    risk = max(int(0.65 * dst_score), int(0.45 * src_score))

    # 1. Existing case / network risk
    if dst_info.get("case_id"):
        risk = max(risk, dst_score)
        reasons.append(
            f"Receiver `{dst}` is already linked to active case `{dst_info['case_id']}` "
            f"(score {dst_score}/100, {dst_info.get('band', 'Low')})."
        )
    if src_info.get("case_id"):
        reasons.append(
            f"Sender `{src}` is linked to case `{src_info['case_id']}` (score {src_score}/100)."
        )

    # 2. Shared device / IP footprint check
    src_dev = (override_src_device or str(dev_map.get(src, {}).get("device_id", ""))).strip()
    dst_dev = str(dev_map.get(dst, {}).get("device_id", "")).strip()
    src_ip = str(dev_map.get(src, {}).get("ip_subnet", "")).strip()
    dst_ip = str(dev_map.get(dst, {}).get("ip_subnet", "")).strip()

    shared_device = bool(src_dev and dst_dev and src_dev == dst_dev)
    shared_ip = bool(src_ip and dst_ip and src_ip == dst_ip)
    if shared_device:
        risk += 28
        reasons.append(
            f"Shared device alert: sender and receiver both operate on `{src_dev}`."
        )
    elif shared_ip and (dst_pass >= 0.60 or dst_score >= 35):
        risk += 14
        reasons.append(f"Shared IP subnet `{src_ip}` with elevated pass-through.")

    # 3. Rapid pass-through receiver check
    if dst_pass >= 0.75 and dst_dwell <= 90.0 and dst_type != "merchant":
        risk += 22
        reasons.append(
            f"Receiver `{dst}` rapidly forwards {dst_pass:.0%} of funds (median dwell {dst_dwell:.0f} min)."
        )

    # 4. Near-threshold structuring check
    thresh = float(config.THRESHOLDS.get("struct_threshold", 50000.0))
    lower = float(config.THRESHOLDS.get("struct_lower_frac", 0.90)) * thresh
    if lower <= amount < thresh and src_type != "salary_employer":
        near_cnt = 0
        if txns_df is not None and not txns_df.empty:
            near_cnt = int(
                ((txns_df["src"] == src) & (txns_df["amount"] >= lower) & (txns_df["amount"] < thresh)).sum()
            )
        if near_cnt >= 2:
            risk += 24
            reasons.append(
                f"Structuring signal: ₹{amount:,.0f} sits just below ₹{thresh:,.0f} "
                f"({near_cnt} prior near-threshold transfers from `{src}`)."
            )
        else:
            risk += 8
            reasons.append(f"Transfer amount ₹{amount:,.0f} falls in the ₹45k–₹50k structuring band.")

    # 5. Cycle completion check (does a path dst -> ... -> src already exist within 3 hops?)
    if G_agg is not None and dst in G_agg and src in G_agg:
        try:
            dist = nx.shortest_path_length(G_agg, source=dst, target=src)
            if 1 <= dist <= 4:
                risk += 26
                reasons.append(
                    f"Circular flow warning: a {dist}-hop return path `{dst} → ... → {src}` already exists in the graph."
                )
        except nx.NetworkXNoPath:
            pass

    # 6. Legitimate protections (merchants & salary employers)
    if dst_type == "merchant" and dst_pass < float(config.THRESHOLDS.get("merchant_forward_cap", 0.30)) and not shared_device:
        risk = round(risk * 0.45)
        innocent_checks.append(
            f"Receiver `{dst}` is a verified merchant with low forwarding ({dst_pass:.0%}); retail protection applied."
        )
    if src_type == "salary_employer" and not shared_device:
        risk = round(risk * 0.50)
        innocent_checks.append(f"Sender `{src}` is a declared salary employer; payroll protection applied.")

    if not reasons:
        reasons.append(
            f"No high-risk graph, device, or structuring triggers fired for `{src} → {dst}` ({channel})."
        )
    if not innocent_checks and risk < 40:
        innocent_checks.append(
            f"Both accounts sit within normal {src_type}/{dst_type} peer behaviour."
        )

    final_score = int(max(0, min(100, risk)))
    if final_score >= 70:
        decision = "BLOCK & ESCALATE"
    elif final_score >= 40:
        decision = "HOLD FOR REVIEW"
    else:
        decision = "ALLOW"

    dst_stop = float(dst_info.get("stoppable_value", 0.0))
    return {
        "decision": decision,
        "transfer_risk_score": final_score,
        "reasons": reasons,
        "innocent_checks": innocent_checks,
        "device_match": {
            "shared_device": shared_device,
            "shared_ip": shared_ip,
            "src_device": src_dev,
            "dst_device": dst_dev,
        },
        "src_score": src_score,
        "dst_score": dst_score,
        "estimated_exposure_inr": round(float(amount) + dst_stop, 2),
    }
