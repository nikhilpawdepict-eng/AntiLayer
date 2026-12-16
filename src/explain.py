"""Plain-English both-sides explanation generator (Spec Section 8; Addendum D).

Produces deterministic, template-based explanations with concrete numbers,
never claiming guilt, and always providing both a suspicious summary and an
innocent-explanation check.

TODO (Spec 8, Addendum D): Enrich templates for all real detector evidence
fields (structuring bursts, fan-out intervals, exact counterparty counts).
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

    by_det = {d.detector: d for d in account_detections}
    if "mule_hub" in by_det:
        ev = by_det["mule_hub"].evidence
        n_send = int(ev.get("unique_senders", peer_row.get("unique_senders", 0)))
        dwell = ev.get("median_dwell_min", peer_row.get("median_dwell_min", 0))
        susp_parts.append(
            f"Shows patterns consistent with a mule hub: received funds from {n_send} senders "
            f"with a median holding time of {dwell} min."
        )
    if "cycle" in by_det:
        ev = by_det["cycle"].evidence
        c_len = ev.get("cycle_length", len(by_det["cycle"].accounts))
        laps = ev.get("laps", 1)
        val = float(ev.get("total_value", 0.0))
        susp_parts.append(
            f"Participates in a {c_len}-account circular flow ({by_det['cycle'].group_id}) "
            f"across {laps} laps totalling ₹{val:,.0f}."
        )
    if "layering_path" in by_det:
        ev = by_det["layering_path"].evidence
        hops = ev.get("hops", max(1, len(by_det["layering_path"].accounts) - 1))
        ret_pct = round(float(ev.get("cumulative_retention", 0.85)) * 100.0, 1)
        susp_parts.append(
            f"Linked to a {hops}-hop rapid layering chain ({by_det['layering_path'].group_id}) "
            f"retaining {ret_pct}% of transferred value."
        )
    if "passthrough" in by_det and len(susp_parts) < 3:
        ev = by_det["passthrough"].evidence
        pr = round(float(ev.get("pass_ratio", 0.9)) * 100.0, 1)
        susp_parts.append(f"Rapid pass-through ratio of {pr}% observed across short holding windows.")

    if len(susp_parts) == 1:
        pct_in = float(peer_row.get("pct_unique_senders", 50.0))
        tx_day = float(peer_row.get("txns_per_day", 0.0))
        if signals.get("propagation", 0.0) > 0:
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
