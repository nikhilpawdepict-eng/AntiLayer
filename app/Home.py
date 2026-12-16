"""AntiLayer Dashboard — Home / Overview page (Spec Section 9; Addendum A).

Run with:
    streamlit run app/Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from app.ui_helpers import (
    BAND_COLORS,
    apply_score_filters,
    check_outputs_ready,
    format_inr,
    kpi_card,
    load_cases,
    load_detections,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)

setup_page("Overview", icon="🛡️")

st.title("AntiLayer — Suspicious Transaction Network Overview")
st.markdown(
    '<div class="al-disclaimer">'
    "<strong>Synthetic Data Notice:</strong> All transactions, accounts, and rupee figures shown here "
    "are estimates on synthetic UPI-style data. Risk flags are investigative leads for human analysts, "
    "never proof of guilt."
    "</div>",
    unsafe_allow_html=True,
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
detections = load_detections()
cases_df = load_cases()

filters = render_sidebar_filters(scores_df, txns_df)
filtered_scores = apply_score_filters(scores_df, filters)

with st.expander("How to read this dashboard", expanded=False):
    st.markdown(
        """
        - **Risk Score (0–100) & Bands:** Accounts are scored from graph structure, rapid pass-through,
          fan-in/fan-out, community density, risk propagation, and peer baselines within their own
          `account_type`. Bands: **Low (0–34)**, **Medium (35–69)**, **High (70–100)**.
        - **Both-sides Explanations:** Every account explains both *why it looks suspicious* (with numbers)
          and *why it could still be innocent* (such as merchant or salary guards).
        - **Total Stoppable Value (Estimate):** Estimated rupees plausibly still sitting in Medium/High
          accounts over the last 24h retention window. Use **Freeze Priority** to simulate freezing an
          account before funds move further, and **Money Replay** to watch flows step by step.
        """
    )

# Top KPI Row
n_accounts = len(scores_df)
n_txns = len(txns_df)
total_val = float(txns_df["amount"].sum()) if not txns_df.empty else 0.0
n_high = int((scores_df["band"] == "High").sum())
n_med = int((scores_df["band"] == "Medium").sum())
n_low = int((scores_df["band"] == "Low").sum())
total_stoppable = float(scores_df["stoppable_value"].sum())
n_rings = int((cases_df["case_type"] == "cycle").sum()) if not cases_df.empty else 0
n_chains = int((cases_df["case_type"] == "layering_path").sum()) if not cases_df.empty else 0
n_hubs = int((cases_df["case_type"] == "mule_hub").sum()) if not cases_df.empty else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(
    kpi_card("Accounts & Txns", f"{n_accounts:,}", f"{n_txns:,} txns · {format_inr(total_val)}"),
    unsafe_allow_html=True,
)
c2.markdown(
    kpi_card("High / Med / Low", f"{n_high} / {n_med} / {n_low}", "Corroborated risk bands"),
    unsafe_allow_html=True,
)
c3.markdown(
    kpi_card("Detected Cases", f"{len(cases_df)}", f"{n_rings} rings · {n_chains} chains · {n_hubs} hubs"),
    unsafe_allow_html=True,
)
c4.markdown(
    kpi_card(
        "Total stoppable value (estimate)",
        format_inr(total_stoppable),
        f"Last {config.THRESHOLDS['retention_window_hours']}h retained in Med/High",
    ),
    unsafe_allow_html=True,
)
c5.markdown(
    kpi_card(
        "Filtered View",
        f"{len(filtered_scores):,} accts",
        f"Score ≥ {filters['min_score']}",
    ),
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)

# Charts Row 1
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Risk Score Distribution")
    if filtered_scores.empty:
        st.info("No accounts match the active sidebar filters.")
    else:
        fig_hist = px.histogram(
            filtered_scores,
            x="risk_score",
            color="band",
            nbins=20,
            color_discrete_map=BAND_COLORS,
            category_orders={"band": ["Low", "Medium", "High"]},
            labels={"risk_score": "Risk Score (0–100)", "count": "Accounts"},
        )
        fig_hist.update_layout(
            margin=dict(l=10, r=10, t=20, b=10),
            height=300,
            legend_title="Band",
            bargap=0.08,
        )
        st.plotly_chart(fig_hist, width="stretch")

with col_right:
    st.subheader("Flagged Accounts per Detector")
    det_rows = []
    for det in detections:
        if det.detector == "community":
            continue
        for acc in det.accounts:
            det_rows.append({"detector": det.detector, "account_id": acc})
    if not det_rows:
        st.info("No detector flags present.")
    else:
        det_df = pd.DataFrame(det_rows).drop_duplicates()
        counts = det_df.groupby("detector")["account_id"].nunique().reset_index(name="accounts")
        fig_det = px.bar(
            counts.sort_values("accounts", ascending=False),
            x="detector",
            y="accounts",
            color_discrete_sequence=["#0F4C81"],
            labels={"detector": "Detector", "accounts": "Unique Accounts Flagged"},
        )
        fig_det.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=300)
        st.plotly_chart(fig_det, width="stretch")

# Chart Row 2: Suspicious value over time (Spec Section 9)
st.subheader("Suspicious Value Over Time (Estimate)")
flagged_ids = set(filtered_scores[filtered_scores["band"].isin(["Medium", "High"])]["account_id"].tolist())
if txns_df.empty or not flagged_ids:
    st.info("No flagged-account transactions in the active filter view.")
else:
    sus_txns = txns_df[txns_df["src"].isin(flagged_ids) | txns_df["dst"].isin(flagged_ids)].copy()
    sus_txns["date"] = pd.to_datetime(sus_txns["ts"]).dt.date
    dr = filters.get("date_range")
    if isinstance(dr, (list, tuple)) and len(dr) == 2:
        sus_txns = sus_txns[(sus_txns["date"] >= dr[0]) & (sus_txns["date"] <= dr[1])]
    if sus_txns.empty:
        st.info("No suspicious transactions within the selected date window.")
    else:
        daily = sus_txns.groupby("date")["amount"].sum().reset_index(name="suspicious_value")
        fig_time = px.area(
            daily,
            x="date",
            y="suspicious_value",
            color_discrete_sequence=["#DC2626"],
            labels={"date": "Date", "suspicious_value": "Suspicious Flow Volume (INR est.)"},
        )
        fig_time.update_layout(margin=dict(l=10, r=10, t=15, b=10), height=260)
        st.plotly_chart(fig_time, width="stretch")

# Top 10 riskiest accounts
st.subheader("Top 10 Riskiest Accounts")
top10 = filtered_scores.sort_values(["risk_score", "freeze_priority"], ascending=False).head(10)
if top10.empty:
    st.info("No accounts to display for current filters.")
else:
    display_cols = [
        "account_id",
        "risk_score",
        "band",
        "case_id",
        "stoppable_value",
        "freeze_priority",
        "top_signals",
        "explanation_suspicious",
    ]
    view = top10[display_cols].copy()
    view["stoppable_value"] = view["stoppable_value"].map(format_inr)
    view["freeze_priority"] = view["freeze_priority"].map(format_inr)
    view = view.rename(
        columns={
            "stoppable_value": "stoppable_value (est.)",
            "freeze_priority": "freeze_priority (est.)",
        }
    )
    st.dataframe(view, width="stretch", hide_index=True)
