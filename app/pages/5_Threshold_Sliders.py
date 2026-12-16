"""Page 5: Live Threshold Sliders (Spec Section 9)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import streamlit as st

import config
from app.ui_helpers import (
    check_outputs_ready,
    format_inr,
    load_detections,
    load_metrics,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    rerun_live_pipeline,
    setup_page,
)

setup_page("Threshold Sliders", icon="🎛️")
st.title("5. Threshold Sliders")
st.caption(
    "Adjust detector thresholds, scoring weights, and band cutoffs, then re-run detection and scoring live. "
    "Synthetic data only."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
base_detections = load_detections()
base_metrics = load_metrics()
render_sidebar_filters(scores_df, txns_df)


def _reset_sliders() -> None:
    st.session_state.pop("live_slider_result", None)
    for k in list(st.session_state.keys()):
        if str(k).startswith("tsl_"):
            st.session_state.pop(k, None)


col_t, col_w = st.columns(2)

with col_t:
    st.subheader("Detector Thresholds")
    cycle_win = st.slider(
        "Cycle window (hours)", 6, 96, int(config.THRESHOLDS["cycle_window_hours"]), step=6, key="tsl_cycle_win"
    )
    pass_ratio = st.slider(
        "Pass-through ratio", 0.50, 1.00, float(config.THRESHOLDS["pass_ratio"]), step=0.05, key="tsl_pass_ratio"
    )
    dwell_min = st.slider(
        "Dwell window (minutes)", 15, 180, int(config.THRESHOLDS["dwell_minutes"]), step=15, key="tsl_dwell_min"
    )
    fan_in_min = st.slider(
        "Fan-in minimum unique senders", 3, 50, int(config.THRESHOLDS["fan_in_min"]), step=1, key="tsl_fan_in"
    )
    hop_win = st.slider(
        "Layering hop window (minutes)", 10, 180, int(config.THRESHOLDS["hop_window_minutes"]), step=10, key="tsl_hop_win"
    )
    ret_win = st.slider(
        "Retention window for Freeze Priority (hours)",
        6,
        72,
        int(config.THRESHOLDS["retention_window_hours"]),
        step=6,
        key="tsl_ret_win",
    )

with col_w:
    st.subheader("Scoring Weights & Band Cutoffs")
    custom_weights: dict[str, float] = {}
    for k, val in config.WEIGHTS.items():
        custom_weights[k] = st.slider(f"Weight: {k}", 0.0, 0.50, float(val), step=0.02, key=f"tsl_w_{k}")
    med_cut = st.slider("Medium band cutoff", 20, 60, int(config.BAND_CUTOFFS["Medium"][0]), step=5, key="tsl_med_cut")
    high_cut = st.slider("High band cutoff", 55, 95, int(config.BAND_CUTOFFS["High"][0]), step=5, key="tsl_high_cut")

b1, b2, _b3 = st.columns([1.4, 1.4, 4.0])
run_clicked = b1.button("Re-run detection", type="primary")
b2.button("Reset to default", on_click=_reset_sliders)

if run_clicked:
    custom_params = dict(config.THRESHOLDS)
    custom_params.update(
        {
            "cycle_window_hours": cycle_win,
            "pass_ratio": pass_ratio,
            "dwell_minutes": dwell_min,
            "fan_in_min": fan_in_min,
            "hop_window_minutes": hop_win,
            "retention_window_hours": ret_win,
        }
    )
    safe_high = max(med_cut + 5, high_cut)
    custom_cutoffs = {
        "Low": (0, med_cut - 1),
        "Medium": (med_cut, safe_high - 1),
        "High": (safe_high, 100),
    }
    with st.spinner("Re-running detectors and scoring on the graph..."):
        t0 = time.perf_counter()
        res = rerun_live_pipeline(custom_params, custom_weights, custom_cutoffs)
        elapsed = time.perf_counter() - t0
    res["elapsed_s"] = round(elapsed, 2)
    st.session_state["live_slider_result"] = res

before_counts = scores_df["band"].value_counts().to_dict()
live_res = st.session_state.get("live_slider_result")

if live_res is None:
    st.subheader("Band Counts Preview (Cutoff Change Only)")
    after_bands = scores_df["risk_score"].apply(
        lambda s: "High" if s >= high_cut else ("Medium" if s >= med_cut else "Low")
    )
    after_counts = after_bands.value_counts().to_dict()
    c1, c2, c3 = st.columns(3)
    c1.metric("High accounts", after_counts.get("High", 0), delta=after_counts.get("High", 0) - before_counts.get("High", 0))
    c2.metric("Medium accounts", after_counts.get("Medium", 0), delta=after_counts.get("Medium", 0) - before_counts.get("Medium", 0))
    c3.metric("Low accounts", after_counts.get("Low", 0), delta=after_counts.get("Low", 0) - before_counts.get("Low", 0))
    st.info("Click **Re-run detection** to execute all detectors with the adjusted thresholds.")
else:
    new_scores = live_res["scores_df"]
    new_dets = live_res["detections"]
    new_metrics = live_res["metrics"]
    after_counts = new_scores["band"].value_counts().to_dict()

    st.success(
        f"Live re-detection & scoring completed in **{live_res['elapsed_s']:.2f}s** "
        f"({len(new_dets)} detections, {len(live_res['cases_df'])} cases)."
    )

    st.subheader("Before vs After Risk Bands")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("High accounts", after_counts.get("High", 0), delta=after_counts.get("High", 0) - before_counts.get("High", 0))
    c2.metric("Medium accounts", after_counts.get("Medium", 0), delta=after_counts.get("Medium", 0) - before_counts.get("Medium", 0))
    c3.metric("Low accounts", after_counts.get("Low", 0), delta=after_counts.get("Low", 0) - before_counts.get("Low", 0))
    c4.metric(
        "Stoppable Value (est.)",
        format_inr(float(new_scores["stoppable_value"].sum())),
        delta=format_inr(float(new_scores["stoppable_value"].sum()) - float(scores_df["stoppable_value"].sum())),
    )

    if new_metrics and base_metrics:
        st.subheader("Evaluation Change (with Ground Truth)")
        old_med = base_metrics.get("account_level_med_plus", {})
        new_med = new_metrics.get("account_level_med_plus", {})
        old_high = base_metrics.get("account_level_high", {})
        new_high = new_metrics.get("account_level_high", {})

        e1, e2, e3, e4 = st.columns(4)
        e1.metric(
            "F1 (Med+ flagged)",
            f"{new_med.get('f1', 0.0):.3f}",
            delta=f"{new_med.get('f1', 0.0) - old_med.get('f1', 0.0):+.3f}",
        )
        e2.metric(
            "Precision (Med+)",
            f"{new_med.get('precision', 0.0):.3f}",
            delta=f"{new_med.get('precision', 0.0) - old_med.get('precision', 0.0):+.3f}",
        )
        e3.metric(
            "Recall (Med+)",
            f"{new_med.get('recall', 0.0):.3f}",
            delta=f"{new_med.get('recall', 0.0) - old_med.get('recall', 0.0):+.3f}",
        )
        e4.metric(
            "F1 (High only)",
            f"{new_high.get('f1', 0.0):.3f}",
            delta=f"{new_high.get('f1', 0.0) - old_high.get('f1', 0.0):+.3f}",
        )

    # Detector comparison table
    before_det_counts = pd.Series([d.detector for d in base_detections]).value_counts().to_dict()
    after_det_counts = pd.Series([d.detector for d in new_dets]).value_counts().to_dict()
    all_det_names = sorted(set(before_det_counts) | set(after_det_counts))
    det_comp = pd.DataFrame(
        [
            {
                "Detector": name,
                "Before": int(before_det_counts.get(name, 0)),
                "After": int(after_det_counts.get(name, 0)),
                "Delta": int(after_det_counts.get(name, 0)) - int(before_det_counts.get(name, 0)),
            }
            for name in all_det_names
        ]
    )
    st.subheader("Detections Before vs After")
    st.dataframe(det_comp, width="stretch", hide_index=True)
