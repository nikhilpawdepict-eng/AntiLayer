"""Page 6: Evaluation against Synthetic Ground Truth (Spec Section 9, 10; Addendum A)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from app.ui_helpers import (
    check_outputs_ready,
    format_inr,
    load_metrics,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)

setup_page("Evaluation", icon="📊")
st.title("6. Evaluation")
st.warning(
    "**Synthetic data; results are optimistic and are not production accuracy.** "
    "Note: Stub detectors are currently active — real detector F1, ablation, and 3-seed robustness "
    "will be wired up in the next phase."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
metrics = load_metrics()
render_sidebar_filters(scores_df, txns_df)

if not metrics:
    st.info("No `outputs/metrics.json` found. Run `python -m src.pipeline` with `data/labels.csv` present.")
    st.stop()

med_m = metrics.get("account_level_med_plus", {})
high_m = metrics.get("account_level_high", {})
base_m = metrics.get("baseline", {})

c1, c2, c3, c4 = st.columns(4)
c1.metric("F1 (Med+ flagged)", f"{med_m.get('f1', 0.0):.2f}", f"P={med_m.get('precision', 0):.2f} · R={med_m.get('recall', 0):.2f}")
c2.metric("F1 (High only)", f"{high_m.get('f1', 0.0):.2f}", f"P={high_m.get('precision', 0):.2f} · R={high_m.get('recall', 0):.2f}")
c3.metric("Ring/Group Recall (≥70% members)", f"{metrics.get('ring_level_recall', 0.0):.0%}")
c4.metric("Naive Baseline F1", f"{base_m.get('f1', 0.0):.2f}", f"FP={base_m.get('fp', 0)}")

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
    st.dataframe(pd.DataFrame(pat_rows), width="stretch", hide_index=True)

with col_hn:
    st.subheader("Hard-Negative False Positive Breakdown")
    hn_rows = [{"hard_negative": k, **v} for k, v in metrics.get("hard_negative_fp", {}).items()]
    st.dataframe(pd.DataFrame(hn_rows), width="stretch", hide_index=True)

st.subheader("Stoppable Fraud Value Across `as_of` Times (Estimate)")
stop_curve = metrics.get("stoppable_as_of_curve", [])
if stop_curve:
    sc_df = pd.DataFrame(stop_curve)
    fig_sc = px.line(
        sc_df,
        x="as_of",
        y="fraud_stoppable_estimate",
        markers=True,
        labels={"as_of": "Intervention Time (as_of)", "fraud_stoppable_estimate": "Stoppable Fraud Value (INR est.)"},
    )
    fig_sc.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_sc, width="stretch")

st.info("Ablation table (detector leave-one-out) and 3-seed robustness checks will be wired up in the next phase.")

# Verify labels.csv path is readable only here if needed
if (config.DATA_DIR / "labels.csv").exists():
    labels_df = pd.read_csv(config.DATA_DIR / "labels.csv")
    fp_list = scores_df.merge(labels_df, on="account_id")
    fp_only = fp_list[(fp_list["is_fraud"] == 0) & (fp_list["band"].isin(["Medium", "High"]))]
    st.subheader(f"False Positives Inspector ({len(fp_only)})")
    if fp_only.empty:
        st.success("Zero false positives under current stub detections (hard negatives stayed Low).")
    else:
        st.dataframe(fp_only[["account_id", "pattern", "risk_score", "band", "explanation"]], width="stretch", hide_index=True)

