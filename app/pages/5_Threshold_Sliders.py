"""Page 5: Threshold Sliders (Spec Section 9)."""

from __future__ import annotations

import streamlit as st

import config
from app.ui_helpers import (
    check_outputs_ready,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)

setup_page("Threshold Sliders", icon="🎛️")
st.title("5. Threshold Sliders")
st.info(
    "Live detector re-execution is **wired up in the next phase** once all real detectors replace "
    "the Day-1 stubs. This layout previews the tunable `config.py` controls and before/after comparison."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
render_sidebar_filters(scores_df, txns_df)

col_t, col_w = st.columns(2)

with col_t:
    st.subheader("Detector Thresholds")
    st.slider("Cycle window (hours)", 6, 96, int(config.THRESHOLDS["cycle_window_hours"]), step=6)
    st.slider("Pass-through ratio", 0.50, 1.00, float(config.THRESHOLDS["pass_ratio"]), step=0.05)
    st.slider("Dwell window (minutes)", 15, 180, int(config.THRESHOLDS["dwell_minutes"]), step=15)
    st.slider("Fan-in minimum unique senders", 3, 50, int(config.THRESHOLDS["fan_in_min"]), step=1)
    st.slider("Layering hop window (minutes)", 10, 180, int(config.THRESHOLDS["hop_window_minutes"]), step=10)
    st.slider("Retention window for Freeze Priority (hours)", 6, 72, int(config.THRESHOLDS["retention_window_hours"]), step=6)

with col_w:
    st.subheader("Scoring Weights & Band Cutoffs")
    for k, val in config.WEIGHTS.items():
        st.slider(f"Weight: {k}", 0.0, 0.50, float(val), step=0.02)
    med_cut = st.slider("Medium band cutoff", 20, 60, int(config.BAND_CUTOFFS["Medium"][0]), step=5)
    high_cut = st.slider("High band cutoff", 55, 95, int(config.BAND_CUTOFFS["High"][0]), step=5)

b1, b2 = st.columns([1, 5])
if b1.button("Re-run detection", type="primary"):
    st.warning("Stub mode active: full live re-detection will be wired up in the next phase.")
if b2.button("Reset to default"):
    st.rerun()

st.subheader("Band Counts Preview (under adjusted cutoffs)")
before_counts = scores_df["band"].value_counts().to_dict()
after_bands = scores_df["risk_score"].apply(
    lambda s: "High" if s >= high_cut else ("Medium" if s >= med_cut else "Low")
)
after_counts = after_bands.value_counts().to_dict()

c1, c2, c3 = st.columns(3)
c1.metric("High accounts", after_counts.get("High", 0), delta=after_counts.get("High", 0) - before_counts.get("High", 0))
c2.metric("Medium accounts", after_counts.get("Medium", 0), delta=after_counts.get("Medium", 0) - before_counts.get("Medium", 0))
c3.metric("Low accounts", after_counts.get("Low", 0), delta=after_counts.get("Low", 0) - before_counts.get("Low", 0))

