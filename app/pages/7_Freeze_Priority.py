"""Page 7: Freeze Priority — Money Still Stoppable (SPEC_ADDENDUM.md Section A)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from app.ui_helpers import (
    check_outputs_ready,
    format_inr,
    load_detections,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)
from src.freeze import compute_freeze_metrics, simulate_freeze

setup_page("Freeze Priority", icon="🧊")
st.title("7. Freeze Priority — Money Still Stoppable")
st.caption(
    "Rank cases by estimated rupees still stoppable, choose an intervention time, and simulate freezing an account. "
    "All rupee figures are synthetic flow-based estimates."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
detections = load_detections()
render_sidebar_filters(scores_df, txns_df)

if txns_df.empty:
    st.info("No transactions available.")
    st.stop()

txns_dt = pd.to_datetime(txns_df["ts"])
min_t = txns_dt.min().to_pydatetime()
max_t = txns_dt.max().to_pydatetime()

as_of_dt = st.slider(
    "Evaluation time (`as_of`)",
    min_value=min_t,
    max_value=max_t,
    value=max_t,
    format="YYYY-MM-DD HH:mm",
)

live_scores, live_cases = compute_freeze_metrics(
    scores_df=scores_df,
    txns_df=txns_df,
    detections=detections,
    as_of=as_of_dt,
    retention_window_hours=int(config.THRESHOLDS["retention_window_hours"]),
)

total_stop = float(live_scores["stoppable_value"].sum())
st.metric(
    f"Total Stoppable Value at {as_of_dt.strftime('%d %b %H:%M')} (estimate)",
    format_inr(total_stop),
    help="Sum of retained_estimate over Medium/High accounts in the last retention window.",
)

col_cases, col_order = st.columns([1.3, 1.1])

with col_cases:
    st.subheader("Cases Ranked by Stoppable Value")
    if live_cases.empty:
        st.info("No multi-account cases found.")
    else:
        disp_cases = live_cases.copy()
        disp_cases["case_stoppable_value"] = disp_cases["case_stoppable_value"].map(format_inr)
        disp_cases["case_freeze_priority"] = disp_cases["case_freeze_priority"].map(format_inr)
        disp_cases = disp_cases.rename(
            columns={
                "case_stoppable_value": "case_stoppable_value (est.)",
                "case_freeze_priority": "case_freeze_priority (est.)",
            }
        )
        st.dataframe(disp_cases, width="stretch", hide_index=True)

with col_order:
    st.subheader("Recommended Freeze Order (Accounts)")
    flagged = live_scores[live_scores["band"].isin(["Medium", "High"])].sort_values(
        ["freeze_priority", "risk_score"], ascending=False
    )
    if flagged.empty:
        st.info("No Medium/High accounts found.")
    else:
        disp_ord = flagged[
            ["account_id", "case_id", "risk_score", "band", "stoppable_value", "freeze_priority"]
        ].copy()
        disp_ord["stoppable_value"] = disp_ord["stoppable_value"].map(format_inr)
        disp_ord["freeze_priority"] = disp_ord["freeze_priority"].map(format_inr)
        disp_ord = disp_ord.rename(
            columns={
                "stoppable_value": "stoppable_value (est.)",
                "freeze_priority": "freeze_priority (est.)",
            }
        )
        st.dataframe(disp_ord, width="stretch", hide_index=True)

# Freeze simulation panel (Addendum A)
st.divider()
st.subheader("Freeze Simulation: What if we freeze Account X at time t?")

sim_candidates = live_scores[live_scores["case_id"] != ""]["account_id"].tolist()
if not sim_candidates:
    sim_candidates = live_scores["account_id"].head(10).tolist()

s1, s2 = st.columns([1, 2])
target_acc = s1.selectbox("Account to freeze", sim_candidates)
acc_case_id = str(live_scores.loc[live_scores["account_id"] == target_acc, "case_id"].iloc[0])

case_members = [target_acc]
if not live_cases.empty and acc_case_id:
    match_c = live_cases[live_cases["case_id"] == acc_case_id]
    if not match_c.empty:
        case_members = str(match_c.iloc[0]["members"]).split(";")

# Default freeze time to earliest txn of this case so simulation is immediately illustrative
case_txns = txns_df[txns_df["src"].isin(case_members) | txns_df["dst"].isin(case_members)]
if not case_txns.empty:
    c_min = pd.to_datetime(case_txns["ts"]).min().to_pydatetime()
    c_max = pd.to_datetime(case_txns["ts"]).max().to_pydatetime()
    c_mid = c_min + (c_max - c_min) * 0.35
else:
    c_min, c_max, c_mid = min_t, max_t, min_t

freeze_t = s2.slider(
    "Freeze timestamp (t)",
    min_value=c_min,
    max_value=c_max,
    value=c_mid,
    format="YYYY-MM-DD HH:mm",
)

sim = simulate_freeze(target_acc, case_members, txns_df, freeze_t)

m1, m2, m3 = st.columns(3)
m1.metric(
    "Prevented First-Hop Outflows (Conservative Est.)",
    format_inr(sim["prevented_first_hop"]),
    help="Direct outflows leaving the frozen account after t (synthetic estimate).",
)
m2.metric(
    "Downstream Exposure (Upper Bound Est.)",
    format_inr(sim["downstream_exposure"]),
    help="Upper bound: same money may be counted at several hops along time-respecting paths.",
)
m3.metric("Reachable Downstream Txns", f"{sim['affected_txn_count']}")

st.caption(
    "Note: **Prevented first-hop** is the conservative headline figure. **Downstream exposure** is shown "
    "separately as an upper bound because the same rupees may be counted at several hops; never add the two together."
)

tl_df = sim["timeline"]
if not tl_df.empty:
    fig_sim = go.Figure()
    fig_sim.add_trace(
        go.Scatter(x=tl_df["ts"], y=tl_df["without_freeze"], mode="lines+markers", name="Without freeze", line=dict(color="#DC2626"))
    )
    fig_sim.add_trace(
        go.Scatter(x=tl_df["ts"], y=tl_df["with_freeze"], mode="lines+markers", name="With freeze at t", line=dict(color="#16A34A"))
    )
    fig_sim.update_layout(
        title=f"Cumulative Case Outflow With vs Without Freezing {target_acc}",
        xaxis_title="Timestamp",
        yaxis_title="Cumulative Outflow (INR est.)",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_sim, width="stretch")

