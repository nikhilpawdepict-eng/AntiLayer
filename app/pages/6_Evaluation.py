"""Page 6: Evaluation against Synthetic Ground Truth (Spec Section 9, 10; Addendum A)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from app.ui_helpers import (
    check_outputs_ready,
    format_inr,
    load_accounts,
    load_metrics,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)
from src.evaluate import run_seed_robustness

setup_page("Evaluation", icon="📊")
st.title("6. Evaluation")
st.warning(
    "**Synthetic data; results are optimistic and are not production accuracy.** "
    "All rupee figures and detection rates below are evaluated on self-generated synthetic UPI-style transactions."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
accounts_df = load_accounts()
metrics = load_metrics()
render_sidebar_filters(scores_df, txns_df)

if not metrics:
    st.info("No `outputs/metrics.json` found. Run `python -m src.pipeline` with `data/labels.csv` present.")
    st.stop()

med_m = metrics.get("account_level_med_plus", {})
high_m = metrics.get("account_level_high", {})
base_m = metrics.get("baseline", {})

c1, c2, c3, c4 = st.columns(4)
c1.metric("F1 (Med+ flagged)", f"{med_m.get('f1', 0.0):.3f}", f"P={med_m.get('precision', 0):.3f} · R={med_m.get('recall', 0):.3f}")
c2.metric("F1 (High only)", f"{high_m.get('f1', 0.0):.3f}", f"P={high_m.get('precision', 0):.3f} · R={high_m.get('recall', 0):.3f}")
c3.metric("Ring/Group Recall (≥70% members)", f"{metrics.get('ring_level_recall', 0.0):.0%}")
c4.metric("Naive Baseline F1", f"{base_m.get('f1', 0.0):.3f}", f"P={base_m.get('precision', 0):.3f} · FP={base_m.get('fp', 0)}")

col_cm, col_pr = st.columns(2)
with col_cm:
    st.subheader("Confusion Matrix (Medium or High)")
    cm_z = [[med_m.get("tn", 0), med_m.get("fp", 0)], [med_m.get("fn", 0), med_m.get("tp", 0)]]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm_z,
            x=["Pred Legit", "Pred Flagged"],
            y=["True Legit", "True Fraud"],
            text=cm_z,
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )
    fig_cm.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_cm, width="stretch")

with col_pr:
    st.subheader("Precision-Recall Curve")
    pr = metrics.get("pr_curve", {})
    if pr.get("recall") and pr.get("precision"):
        fig_pr = px.area(
            x=pr["recall"],
            y=pr["precision"],
            labels={"x": "Recall", "y": "Precision"},
        )
        fig_pr.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 1.05], xaxis_range=[0, 1.05])
        st.plotly_chart(fig_pr, width="stretch")

col_pat, col_hn = st.columns(2)
with col_pat:
    st.subheader("Per-Pattern Recall")
    pat_rows = [{"pattern": k, **v} for k, v in metrics.get("per_pattern_recall", {}).items()]
    if pat_rows:
        st.dataframe(pd.DataFrame(pat_rows), width="stretch", hide_index=True)
    else:
        st.info("No fraud pattern recall rows available.")

with col_hn:
    st.subheader("Hard-Negative False Positive Breakdown")
    hn_rows = [{"hard_negative": k, **v} for k, v in metrics.get("hard_negative_fp", {}).items()]
    if hn_rows:
        st.dataframe(pd.DataFrame(hn_rows), width="stretch", hide_index=True)
    else:
        st.info("No hard-negative rows available.")

# Ablation table & chart (Spec Section 10)
st.subheader("Detector Ablation (Leave-One-Signal-Out Impact on F1)")
ablation = metrics.get("ablation", [])
if ablation:
    ab_df = pd.DataFrame(ablation).sort_values("f1_drop_med_plus", ascending=False)
    ab1, ab2 = st.columns([1.2, 1.0])
    with ab1:
        st.dataframe(ab_df, width="stretch", hide_index=True)
    with ab2:
        fig_ab = px.bar(
            ab_df,
            x="disabled_signal",
            y="f1_drop_med_plus",
            color_discrete_sequence=["#0F4C81"],
            labels={"disabled_signal": "Disabled Signal", "f1_drop_med_plus": "F1 Drop (Med+)"},
        )
        fig_ab.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_ab, width="stretch")
else:
    st.info("Run `python -m src.pipeline` to populate detector ablation metrics.")

# False Positives List (Spec Section 9: Evaluation page is permitted to read labels.csv)
st.subheader("False Positives Inspector (Legitimate Accounts Flagged Medium/High)")
labels_path = config.DATA_DIR / "labels.csv"
if labels_path.exists():
    labels_df = pd.read_csv(labels_path, keep_default_na=False)
    merged = scores_df.merge(labels_df, on="account_id", how="inner")
    if not accounts_df.empty:
        merged = merged.merge(accounts_df[["account_id", "account_type"]], on="account_id", how="left")
    fps = merged[(merged["is_fraud"] == 0) & (merged["band"].isin(["Medium", "High"]))].sort_values(
        "risk_score", ascending=False
    )
    if fps.empty:
        st.success("0 legitimate accounts flagged Medium or High at current thresholds.")
    else:
        st.caption(f"{len(fps)} false positive account(s) flagged Medium or High:")
        st.dataframe(
            fps[["account_id", "account_type", "pattern", "risk_score", "band", "top_signals", "explanation_innocent"]],
            width="stretch",
            hide_index=True,
        )

# Stoppable fraud value curve across as_of times (Addendum A)
st.subheader("Stoppable Fraud Value Across `as_of` Times (Estimate)")
stop_curve = metrics.get("stoppable_as_of_curve", [])
if stop_curve:
    sc_df = pd.DataFrame(stop_curve)
    fig_sc = go.Figure()
    fig_sc.add_trace(
        go.Scatter(
            x=sc_df["as_of"],
            y=sc_df["fraud_stoppable_estimate"],
            mode="lines+markers",
            name="Stoppable Fraud Balance (24h window est.)",
            line=dict(color="#16A34A", width=2.5),
        )
    )
    if "true_fraud_remaining_flow" in sc_df.columns and sc_df["true_fraud_remaining_flow"].sum() > 0:
        fig_sc.add_trace(
            go.Scatter(
                x=sc_df["as_of"],
                y=sc_df["true_fraud_remaining_flow"],
                mode="lines+markers",
                name="Remaining Planted Fraud Flows (fraud_flows.csv)",
                line=dict(color="#DC2626", width=2.0, dash="dash"),
            )
        )
    fig_sc.update_layout(
        xaxis_title="Intervention Time (as_of)",
        yaxis_title="INR (Synthetic Estimate)",
        height=300,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_sc, width="stretch")

# 3-Seed Robustness (Spec Section 10)
st.subheader("3-Seed Robustness")
rob = metrics.get("seed_robustness") or st.session_state.get("seed_robustness")
if rob:
    r1, r2, r3 = st.columns(3)
    r1.metric("Mean F1 (Med+)", f"{rob['f1_med_plus_mean']:.4f}")
    r2.metric("F1 Range", f"{rob['f1_med_plus_min']:.4f} – {rob['f1_med_plus_max']:.4f}")
    r3.metric("Mean Ring Recall", f"{rob['ring_level_recall_mean']:.1%}")
    st.dataframe(pd.DataFrame(rob["per_seed"]), width="stretch", hide_index=True)
else:
    if st.button("Run 3-seed robustness check"):
        with st.spinner("Running 3-seed generation, detection, and evaluation..."):
            rob = run_seed_robustness()
            st.session_state["seed_robustness"] = rob
        st.rerun()

st.caption(
    f"Baseline comparison flags any account with > {config.BASELINE_THRESHOLDS['txns_per_day']} txns/day "
    f"or single txn > {format_inr(config.BASELINE_THRESHOLDS['single_txn_amount'])}."
)
