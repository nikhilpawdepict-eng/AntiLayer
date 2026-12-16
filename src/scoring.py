"""Account risk scoring engine (Spec Section 8; SPEC_ADDENDUM.md Section E).

Combines detector strengths, community risk, propagated risk, and peer anomaly
into a 0-100 risk score, Low/Medium/High band, and both-sides explanations.
Never reads ground-truth files.

TODO (Spec 8): Refine normaliser and merchant/salary dampeners on full 60k-txn
dataset once all real detectors are wired up.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

import config
from src.detectors.base import Detection
from src.detectors.propagation import compute_propagated_risk
from src.explain import build_both_sides_explanation
from src.peers import compute_peer_baselines

SIGNAL_KEYS: tuple[str, ...] = (
    "cycle",
    "passthrough",
    "mule_hub",
    "layering_path",
    "structuring",
    "community",
    "propagation",
    "peer_anomaly",
)


def assign_band(score: int, cutoffs: dict[str, tuple[int, int]] | None = None) -> str:
    """Map numeric risk score ``0..100`` to ``Low``, ``Medium``, or ``High``."""
    bands = cutoffs or config.BAND_CUTOFFS
    if score >= int(bands["High"][0]):
        return "High"
    if score >= int(bands["Medium"][0]):
        return "Medium"
    return "Low"


def _map_detector_to_signal(detector_name: str) -> str:
    if detector_name in {"fan", "fan_in", "fan_out", "mule_hub"}:
        return "mule_hub"
    return detector_name


def score_accounts(
    G_agg: nx.DiGraph,
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    detections: list[Detection],
    weights: dict[str, float] | None = None,
    params: dict[str, Any] | None = None,
    band_cutoffs: dict[str, tuple[int, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score every account from ``detections``, peer baselines, and propagation.

    Returns:
        Tuple of ``(scores_df, signals_df, peer_df)``.
    """
    w = weights or config.WEIGHTS
    cfg = params or config.THRESHOLDS
    cutoffs = band_cutoffs or config.BAND_CUTOFFS

    peer_df, _type_stats = compute_peer_baselines(accounts_df, txns_df, params=cfg)
    peer_lookup = peer_df.set_index("account_id").to_dict("index")

    # Group detections per account
    acc_detections: dict[str, list[Detection]] = {str(a): [] for a in accounts_df["account_id"]}
    acc_signal_max: dict[str, dict[str, float]] = {
        str(a): {k: 0.0 for k in SIGNAL_KEYS} for a in accounts_df["account_id"]
    }
    acc_communities: dict[str, list[str]] = {str(a): [] for a in accounts_df["account_id"]}
    acc_rings: dict[str, list[str]] = {str(a): [] for a in accounts_df["account_id"]}
    acc_chains: dict[str, list[str]] = {str(a): [] for a in accounts_df["account_id"]}

    for det in detections:
        sig_key = _map_detector_to_signal(det.detector)
        for acc in det.accounts:
            acc_id = str(acc)
            if acc_id not in acc_signal_max:
                continue
            acc_detections[acc_id].append(det)
            if sig_key in acc_signal_max[acc_id]:
                acc_signal_max[acc_id][sig_key] = max(
                    acc_signal_max[acc_id][sig_key], float(det.strength)
                )
            if det.detector == "community":
                acc_communities[acc_id].append(det.group_id)
            elif det.detector == "cycle":
                acc_rings[acc_id].append(det.group_id)
            elif det.detector == "layering_path":
                acc_chains[acc_id].append(det.group_id)

    # Seed strengths for propagation = max direct detector strength
    direct_keys = ("cycle", "passthrough", "mule_hub", "layering_path", "structuring")
    seed_strengths = {
        acc: max(acc_signal_max[acc][k] for k in direct_keys)
        for acc in acc_signal_max
    }
    propagated_map = compute_propagated_risk(G_agg, seed_strengths, accounts_df, cfg)

    normaliser = float(cfg.get("score_normaliser", 0.40))
    corrob_cap = int(cfg.get("corroboration_cap", 49))
    strong_thresh = float(cfg.get("corroboration_strong_threshold", 0.90))
    sig_min = float(cfg.get("corroboration_signal_min", 0.25))
    top_sig_min = float(cfg.get("top_signal_display_min", 0.05))
    damp_max = float(cfg.get("legit_dampener_max", 0.40))

    score_rows: list[dict[str, Any]] = []
    signal_rows: list[dict[str, Any]] = []

    for row in accounts_df.itertuples(index=False):
        acc_id = str(row.account_id)
        acc_type = str(row.account_type)
        p_info = peer_lookup.get(acc_id, {})

        sigs = acc_signal_max[acc_id]
        sigs["propagation"] = float(propagated_map.get(acc_id, 0.0))
        sigs["peer_anomaly"] = float(p_info.get("peer_anomaly", 0.0))

        raw = sum(float(w.get(k, 0.0)) * float(sigs[k]) for k in SIGNAL_KEYS)
        score = round(100.0 * min(1.0, raw / max(normaliser, 1e-6)))

        # Corroboration rule (Spec 8): single non-strong signal capped at 49
        active_sigs = [
            sigs[k]
            for k in ("cycle", "passthrough", "mule_hub", "layering_path", "structuring", "community")
            if sigs[k] > sig_min
        ]
        max_direct = max([sigs[k] for k in direct_keys], default=0.0)
        if len(active_sigs) <= 1 and max_direct < strong_thresh:
            score = min(score, corrob_cap)

        # Legitimate dampeners (Spec 8)
        dampener = 0.0
        pass_ratio = float(p_info.get("pass_ratio", 0.0))
        if acc_type == "merchant" and pass_ratio < float(cfg.get("merchant_forward_cap", 0.30)):
            dampener = damp_max
        elif acc_type == "salary_employer" and max_direct == 0.0:
            dampener = damp_max

        if dampener > 0.0:
            score = round(score * (1.0 - dampener))

        score = int(max(0, min(100, score)))
        band = assign_band(score, cutoffs)

        ranked_sigs = sorted(
            ((k, sigs[k]) for k in SIGNAL_KEYS if sigs[k] > top_sig_min),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_signals = ";".join(f"{k}:{val:.2f}" for k, val in ranked_sigs[:4])

        exp_susp, exp_inn, exp_joined = build_both_sides_explanation(
            account_id=acc_id,
            account_type=acc_type,
            risk_score=score,
            band=band,
            signals=sigs,
            account_detections=acc_detections[acc_id],
            peer_row=p_info,
            dampener_applied=dampener,
        )

        comm_str = ";".join(sorted(set(acc_communities[acc_id])))
        ring_str = ";".join(sorted(set(acc_rings[acc_id])))
        chain_str = ";".join(sorted(set(acc_chains[acc_id])))

        score_rows.append(
            {
                "account_id": acc_id,
                "risk_score": score,
                "band": band,
                "top_signals": top_signals,
                "explanation": exp_joined,
                "explanation_suspicious": exp_susp,
                "explanation_innocent": exp_inn,
                "community_id": comm_str,
                "ring_ids": ring_str,
                "chain_ids": chain_str,
            }
        )
        signal_rows.append({"account_id": acc_id, **{k: round(sigs[k], 4) for k in SIGNAL_KEYS}})

    scores_df = pd.DataFrame(score_rows)
    signals_df = pd.DataFrame(signal_rows)
    return scores_df, signals_df, peer_df
