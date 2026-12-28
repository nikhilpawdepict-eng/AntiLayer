"""Plain-English both-sides explanation generator (Spec Section 8; Addendum D).

Produces deterministic, template-based explanations with concrete numbers,
never claiming guilt, and always providing both a suspicious summary and an
innocent-explanation check.
"""

from __future__ import annotations

from typing import Any

import config
from src.detectors.base import Detection


def build_both_sides_explanation(
    account_id: str,
    account_type: str,
    risk_score: int,
    band: str,
    signals: dict[str, float],
    account_detections: list[Detection],
    peer_row: dict[str, Any],
    dampener_applied: float = 0.0,
) -> tuple[str, str, str]:
    """Generate ``(explanation_suspicious, explanation_innocent, explanation)``.

    Args:
        account_id: Target account ID.
        account_type: KYC-declared account type.
        risk_score: Final integer score in ``0..100``.
        band: ``Low``, ``Medium``, or ``High``.
        signals: Normalised signal strengths keyed by signal name.
        account_detections: Detections involving ``account_id``.
        peer_row: Peer baseline metrics and percentiles for this account.
        dampener_applied: Fraction by which score was damped by legit guards.

    Returns:
        Tuple of ``(explanation_suspicious, explanation_innocent, joined)``.
    """
    susp_parts: list[str] = [f"{band} risk ({risk_score}/100) for {account_id}."]

    # Keep the highest-strength detection per detector type
    by_det: dict[str, Detection] = {}
    for det in sorted(account_detections, key=lambda d: d.strength):
        by_det[det.detector] = det

    if "mule_hub" in by_det:
        ev = by_det["mule_hub"].evidence
        n_send = int(ev.get("unique_senders", peer_row.get("unique_senders", 0)))
        fwd_pct = round(float(ev.get("forward_ratio", peer_row.get("pass_ratio", 0.0))) * 100.0, 1)
        dwell = ev.get("median_dwell_min", peer_row.get("median_dwell_min", 0))
        susp_parts.append(
            f"Shows patterns consistent with a mule hub: received funds from {n_send} unique senders "
            f"and forwarded {fwd_pct}% onward (median holding time {dwell} min)."
        )
    if "cycle" in by_det:
        ev = by_det["cycle"].evidence
        c_len = int(ev.get("cycle_length", len(by_det["cycle"].accounts)))
        laps = int(ev.get("laps", 1))
        val = float(ev.get("total_value", 0.0))
        susp_parts.append(
            f"Participates in a {c_len}-account circular flow ({by_det['cycle'].group_id}) "
            f"across {laps} laps totalling ₹{val:,.0f}."
        )
    if "layering_path" in by_det:
        ev = by_det["layering_path"].evidence
        hops = int(ev.get("hops", max(1, len(by_det["layering_path"].accounts) - 1)))
        ret_pct = round(float(ev.get("cumulative_retention", 0.85)) * 100.0, 1)
        dur = ev.get("duration_min")
        dur_txt = f" in {dur:.0f} min" if isinstance(dur, (int, float)) else ""
        susp_parts.append(
            f"Linked to a {hops}-hop rapid layering chain ({by_det['layering_path'].group_id}) "
            f"retaining {ret_pct}% of value{dur_txt}."
        )
    if "structuring" in by_det and len(susp_parts) < 3:
        ev = by_det["structuring"].evidence
        cnt = int(ev.get("txn_count", 0))
        mean_amt = float(ev.get("mean_amount", 0.0))
        n_rec = int(ev.get("unique_recipients", 0))
        susp_parts.append(
            f"Matches structuring pattern ({by_det['structuring'].group_id}): {cnt} near-threshold "
            f"transfers averaging ₹{mean_amt:,.0f} across {n_rec} recipients."
        )
    if "passthrough" in by_det and len(susp_parts) < 3:
        ev = by_det["passthrough"].evidence
        pr = round(float(ev.get("pass_ratio", 0.9)) * 100.0, 1)
        dwell = ev.get("median_dwell_min", peer_row.get("median_dwell_min", 0))
        susp_parts.append(
            f"Rapid pass-through of {pr}% observed within a {dwell} min median holding window."
        )
    if "fan_in" in by_det and len(susp_parts) < 3:
        ev = by_det["fan_in"].evidence
        n_send = int(ev.get("unique_senders", peer_row.get("unique_senders", 0)))
        susp_parts.append(f"High fan-in of {n_send} unique senders inside a 24h window.")
    if "fan_out" in by_det and len(susp_parts) < 3:
        ev = by_det["fan_out"].evidence
        n_rec = int(ev.get("unique_recipients", peer_row.get("unique_recipients", 0)))
        susp_parts.append(f"High fan-out to {n_rec} unique recipients inside a 24h window.")
    if "community" in by_det and len(susp_parts) < 3:
        ev = by_det["community"].evidence
        c_size = int(ev.get("size", len(by_det["community"].accounts)))
        ifr = round(float(ev.get("internal_flow_ratio", 0.0)) * 100.0, 1)
        susp_parts.append(
            f"Member of a tight {c_size}-account Louvain cluster ({by_det['community'].group_id}) "
            f"with {ifr}% internal flow."
        )
    if "device_footprint" in by_det and len(susp_parts) < 3:
        ev = by_det["device_footprint"].evidence
        dev_id = str(ev.get("device_id", "unknown"))
        n_acc = int(ev.get("shared_accounts", len(by_det["device_footprint"].accounts)))
        mp = round(float(ev.get("mean_pass_ratio", 0.0)) * 100.0, 1)
        susp_parts.append(
            f"Shares device `{dev_id}` across {n_acc} accounts with {mp}% mean onward pass-through."
        )

    if len(susp_parts) == 1:
        pct_in = float(peer_row.get("pct_unique_senders", 50.0))
        tx_day = float(peer_row.get("txns_per_day", 0.0))
        ml_prob = float(signals.get("ml_prob", 0.0))
        if ml_prob >= 0.65:
            susp_parts.append(
                f"Inductive graph-ML classifier flagged elevated mule similarity ({ml_prob:.0%}) "
                f"across neighbourhood flow and velocity metrics ({tx_day:.2f} txns/day)."
            )
        elif signals.get("propagation", 0.0) > 0:
            susp_parts.append(
                f"Connected to a high-risk neighbour (propagated risk {signals['propagation']:.2f}); "
                f"activity averages {tx_day:.2f} txns/day ({pct_in:.0f}th percentile among {account_type}s)."
            )
        else:
            susp_parts.append(
                f"Activity averages {tx_day:.2f} txns/day and sits at the {pct_in:.0f}th fan-in "
                f"percentile among {account_type} accounts."
            )

    explanation_suspicious = " ".join(susp_parts[:3])

    # Innocent-side check (Addendum D)
    pass_ratio = float(peer_row.get("pass_ratio", 0.0))
    merch_cap = float(config.THRESHOLDS["merchant_forward_cap"])
    if account_type == "merchant" and pass_ratio < merch_cap:
        explanation_innocent = (
            f"Why it could still be innocent: Account is a declared merchant with low onward "
            f"forwarding ({pass_ratio:.0%}), typical of retail collections."
        )
    elif account_type == "salary_employer":
        explanation_innocent = (
            "Why it could still be innocent: Outflows match a declared salary employer "
            "disbursing regular payroll amounts."
        )
    elif dampener_applied > 0:
        explanation_innocent = (
            f"Why it could still be innocent: Legitimate-behaviour guards damped this score by "
            f"{dampener_applied:.0%} based on account type and retention."
        )
    elif band == "Low":
        explanation_innocent = (
            f"Why it could still be innocent: Observed metrics remain within normal bounds for "
            f"{account_type} peers (peer deviation {signals.get('peer_anomaly', 0.0):.2f})."
        )
    else:
        explanation_innocent = "No innocent explanation found among the checks we run."

    joined = f"{explanation_suspicious} {explanation_innocent}"
    return explanation_suspicious, explanation_innocent, joined
