"""Account risk scoring engine (Spec Section 8; SPEC_ADDENDUM.md Section E).

Combines detector strengths, community risk, propagated risk, and peer anomaly
into a 0-100 risk score, Low/Medium/High band, and both-sides explanations.
Never reads ground-truth files.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

import config
from src.detectors.base import Detection
from src.detectors.propagation import compute_propagated_risk
from src.explain import build_both_sides_explanation
from src.ml_model import predict_ml_risk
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

    use_ml = bool(cfg.get("enable_ml_hybrid", True))
    if use_ml:
        ml_df = predict_ml_risk(G_agg=G_agg, accounts_df=accounts_df, txns_df=txns_df, peer_df=peer_df)
        ml_lookup = ml_df.set_index("account_id").to_dict("index")
    else:
        ml_lookup = {}

    # Group detections per account
    acc_detections: dict[str, list[Detection]] = {str(a): [] for a in accounts_df["account_id"]}
    acc_signal_max: dict[str, dict[str, float]] = {
        str(a): {k: 0.0 for k in SIGNAL_KEYS} for a in accounts_df["account_id"]
    }
    acc_communities: dict[str, list[str]] = {str(a): [] for a in accounts_df["account_id"]}
    acc_rings: dict[str, list[str]] = {str(a): [] for a in accounts_df["account_id"]}
    acc_chains: dict[str, list[str]] = {str(a): [] for a in accounts_df["account_id"]}
    acc_device_max: dict[str, float] = {str(a): 0.0 for a in accounts_df["account_id"]}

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
            if det.detector == "device_footprint":
                acc_device_max[acc_id] = max(acc_device_max[acc_id], float(det.strength))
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
    ml_blend = float(cfg.get("ml_blend_weight", 0.20)) if use_ml else 0.0
    ml_surface_prob = float(cfg.get("ml_surface_prob_threshold", 0.75))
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
        ml_info = ml_lookup.get(acc_id, {})

        sigs = acc_signal_max[acc_id]
        sigs["propagation"] = float(propagated_map.get(acc_id, 0.0))
        sigs["peer_anomaly"] = float(p_info.get("peer_anomaly", 0.0))

        raw = sum(float(w.get(k, 0.0)) * float(sigs[k]) for k in SIGNAL_KEYS)
        dev_strength = float(acc_device_max.get(acc_id, 0.0))
        rule_score = round(100.0 * min(1.0, raw / max(normaliser, 1e-6)))
        ml_prob = float(ml_info.get("ml_prob", 0.0))
        ml_score = round(100.0 * ml_prob)

        # Hybrid blend of graph rules and inductive ML classifier
        active_sigs = [
            sigs[k]
            for k in ("cycle", "passthrough", "mule_hub", "layering_path", "structuring", "community")
            if sigs[k] > sig_min
        ]
        if dev_strength > sig_min:
            active_sigs.append(dev_strength)
        max_direct = max([sigs[k] for k in direct_keys] + [dev_strength], default=0.0)
        if use_ml and len(active_sigs) >= 2 and ml_prob >= 0.85:
            # Stronger ML blend when 2+ independent graph/device detectors already corroborate
            eff_blend = max(ml_blend, 0.40)
            score = round((1.0 - eff_blend) * rule_score + eff_blend * ml_score)
        else:
            score = round((1.0 - ml_blend) * rule_score + ml_blend * ml_score)

        if dev_strength > 0.0:
            score = min(100, score + round(12.0 * dev_strength))

        pass_ratio = float(p_info.get("pass_ratio", 0.0))
        tx_day = float(p_info.get("txns_per_day", 0.0))
        is_low_forward_oneoff = (
            max_direct == 0.0
            and sigs["community"] == 0.0
            and sigs["propagation"] < 0.15
            and pass_ratio < 0.20
            and tx_day < 0.30
        )

        # On realistic graphs (>= 50 accounts), surface strong ML leads into Medium review band
        if (
            use_ml
            and len(accounts_df) >= 50
            and ml_prob >= ml_surface_prob
            and max_direct == 0.0
            and not is_low_forward_oneoff
        ):
            score = max(score, 38)

        if len(active_sigs) <= 1 and max_direct < strong_thresh:
            score = min(score, corrob_cap)

        # Legitimate dampeners (Spec 8 + low-activity zero-forwarding one-off guard)
        dampener = 0.0
        if acc_type == "merchant" and pass_ratio < float(cfg.get("merchant_forward_cap", 0.30)):
            dampener = damp_max
        elif acc_type == "salary_employer" and max_direct == 0.0:
            dampener = damp_max
        elif is_low_forward_oneoff:
            dampener = damp_max

        if dampener > 0.0:
            score = round(score * (1.0 - dampener))
        if is_low_forward_oneoff:
            score = min(score, 24)

        score = int(max(0, min(100, score)))
        band = assign_band(score, cutoffs)

        ranked_sigs = sorted(
            (
                [(k, sigs[k]) for k in SIGNAL_KEYS if sigs[k] > top_sig_min]
                + ([("device_footprint", dev_strength)] if dev_strength > top_sig_min else [])
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_signals = ";".join(f"{k}:{val:.2f}" for k, val in ranked_sigs[:4])

        sigs_with_ml = dict(sigs)
        sigs_with_ml["ml_prob"] = ml_prob
        sigs_with_ml["device_footprint"] = dev_strength

        exp_susp, exp_inn, exp_joined = build_both_sides_explanation(
            account_id=acc_id,
            account_type=acc_type,
            risk_score=score,
            band=band,
            signals=sigs_with_ml,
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
        signal_rows.append(
            {
                "account_id": acc_id,
                **{k: round(sigs[k], 4) for k in SIGNAL_KEYS},
                "device_footprint": round(dev_strength, 4),
                "rule_score": int(rule_score),
                "ml_prob": round(ml_prob, 4),
            }
        )

    scores_df = pd.DataFrame(score_rows)
    signals_df = pd.DataFrame(signal_rows)
    return scores_df, signals_df, peer_df
