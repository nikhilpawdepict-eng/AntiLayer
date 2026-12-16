"""Page 3: Account Investigation (Spec Section 9; Addendum C, D)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.ui_helpers import (
    BAND_COLORS,
    band_badge_html,
    check_outputs_ready,
    format_inr,
    load_accounts,
    load_detections,
    load_graphs,
    load_peers,
    load_scores,
    load_signals,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)

setup_page("Account Investigation", icon="🔍")
st.title("3. Account Investigation")
st.caption(
    "Single-account deep dive: gauge, both-sides reasoning, peer percentiles, timeline, and 1–2 hop ego-network. "
    "Synthetic data only; rupee figures are estimates and flags are leads."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
signals_df = load_signals()
peers_df = load_peers()
accounts_df = load_accounts()
txns_df = load_transactions()
detections = load_detections()
_G_multi, G_agg, _G_und = load_graphs()

render_sidebar_filters(scores_df, txns_df)

account_ids = scores_df["account_id"].tolist()
preselected = st.session_state.get("investigate_account") or st.query_params.get("account")
default_idx = account_ids.index(preselected) if preselected in account_ids else 0
selected_acc = st.selectbox("Select Account to Investigate", account_ids, index=default_idx)

row = scores_df[scores_df["account_id"] == selected_acc].iloc[0]
acc_meta = accounts_df[accounts_df["account_id"] == selected_acc].iloc[0]
band = str(row["band"])
score = int(row["risk_score"])

# Header strip: Gauge + Metadata + Both-sides explanation
col_g, col_info = st.columns([1.1, 2.2])

with col_g:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": f"Risk Score ({band})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": BAND_COLORS.get(band, "#0F4C81")},
                "steps": [
                    {"range": [0, 34], "color": "#DCFCE7"},
                    {"range": [35, 69], "color": "#FEF3C7"},
                    {"range": [70, 100], "color": "#FEE2E2"},
                ],
            },
        )
    )
    fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=45, b=10))
    st.plotly_chart(fig_gauge, width="stretch")

with col_info:
    st.markdown(
        f"### `{selected_acc}` &nbsp; {band_badge_html(band)}",
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Account Type", str(acc_meta["account_type"]))
    m2.metric("KYC / Created", f"{acc_meta['kyc_tier']} · {acc_meta['created_date']}")
    m3.metric("Stoppable (est.)", format_inr(float(row["stoppable_value"])))
    m4.metric("Freeze Priority (est.)", format_inr(float(row["freeze_priority"])))

    st.info(f"**Why suspicious:** {row['explanation_suspicious']}")
    st.success(f"**Innocent-explanation check:** {row['explanation_innocent']}")

# Row 2: Signal breakdown bar chart + Peer percentile table (Addendum C)
c_sig, c_peer = st.columns(2)

with c_sig:
    st.subheader("Signal Breakdown")
    sig_row = signals_df[signals_df["account_id"] == selected_acc]
    if sig_row.empty:
        st.info("No signal breakdown available.")
    else:
        sig_cols = [c for c in sig_row.columns if c != "account_id"]
        sig_melt = pd.DataFrame(
            {"Signal": sig_cols, "Strength": [float(sig_row.iloc[0][c]) for c in sig_cols]}
        ).sort_values("Strength", ascending=True)
        fig_sig = px.bar(
            sig_melt,
            x="Strength",
            y="Signal",
            orientation="h",
            range_x=[0, 1],
            color="Strength",
            color_continuous_scale=["#94A3B8", "#D97706", "#DC2626"],
        )
        fig_sig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_sig, width="stretch")

with c_peer:
    st.subheader("Peer Baseline Percentiles")
    p_row = peers_df[peers_df["account_id"] == selected_acc]
    if p_row.empty:
        st.info("No peer baseline computed.")
    else:
        pr = p_row.iloc[0]
        acc_type = str(pr["account_type"])
        peer_table = pd.DataFrame(
            [
                {
                    "Feature": "Unique Senders (Fan-in)",
                    "Value": f"{int(pr['unique_senders'])}",
                    f"Percentile ({acc_type})": f"{pr['pct_unique_senders']:.0f}th",
                    "Percentile (individuals)": f"{pr['ind_pct_unique_senders']:.0f}th",
                },
                {
                    "Feature": "Unique Recipients (Fan-out)",
                    "Value": f"{int(pr['unique_recipients'])}",
                    f"Percentile ({acc_type})": f"{pr['pct_unique_recipients']:.0f}th",
                    "Percentile (individuals)": f"{pr['ind_pct_unique_recipients']:.0f}th",
                },
                {
                    "Feature": "Pass-through Ratio",
                    "Value": f"{pr['pass_ratio']:.2f}",
                    f"Percentile ({acc_type})": f"{pr['pct_pass_ratio']:.0f}th",
                    "Percentile (individuals)": f"{pr['ind_pct_pass_ratio']:.0f}th",
                },
                {
                    "Feature": "Median Dwell (min)",
                    "Value": f"{pr['median_dwell_min']:.1f}",
                    f"Percentile ({acc_type})": f"{pr['pct_median_dwell_min']:.0f}th",
                    "Percentile (individuals)": f"{pr['ind_pct_median_dwell_min']:.0f}th",
                },
                {
                    "Feature": "Txns / Day",
                    "Value": f"{pr['txns_per_day']:.2f}",
                    f"Percentile ({acc_type})": f"{pr['pct_txns_per_day']:.0f}th",
                    "Percentile (individuals)": f"{pr['ind_pct_txns_per_day']:.0f}th",
                },
                {
                    "Feature": "Avg Amount (INR)",
                    "Value": format_inr(float(pr["avg_amount"])),
                    f"Percentile ({acc_type})": f"{pr['pct_avg_amount']:.0f}th",
                    "Percentile (individuals)": f"{pr['ind_pct_avg_amount']:.0f}th",
                },
            ]
        )
        st.dataframe(peer_table, width="stretch", hide_index=True, height=260)
        st.caption(f"Overall peer deviation score: **{pr['peer_deviation']:.2f}** (0 = typical for {acc_type}, 1 = extreme outlier).")

# Row 3: In/Out Timeline + 1-2 Hop Ego Network
c_time, c_ego = st.columns(2)

with c_time:
    st.subheader("Inflow / Outflow Timeline")
    acc_txns = txns_df[(txns_df["src"] == selected_acc) | (txns_df["dst"] == selected_acc)].copy()
    if acc_txns.empty:
        st.info("No transactions recorded for this account.")
    else:
        acc_txns["direction"] = acc_txns["src"].apply(lambda s: "Outflow" if s == selected_acc else "Inflow")
        acc_txns["signed_amount"] = acc_txns.apply(
            lambda r: -float(r["amount"]) if r["direction"] == "Outflow" else float(r["amount"]),
            axis=1,
        )
        fig_tl = px.scatter(
            acc_txns,
            x="ts",
            y="signed_amount",
            color="direction",
            size="amount",
            hover_data=["txn_id", "src", "dst", "channel", "amount"],
            color_discrete_map={"Inflow": "#16A34A", "Outflow": "#DC2626"},
            labels={"ts": "Timestamp", "signed_amount": "Amount (+In / -Out INR)"},
        )
        fig_tl.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
        fig_tl.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_tl, width="stretch")

with c_ego:
    st.subheader("Ego Network (1–2 Hops)")
    if selected_acc not in G_agg:
        st.info("Account not present in graph.")
    else:
        radius = st.radio("Ego radius", options=[1, 2], horizontal=True, index=0)
        ego_g = nx.ego_graph(G_agg.to_undirected(), selected_acc, radius=radius)
        ego_nodes = [selected_acc] + [n for n in sorted(ego_g.nodes()) if n != selected_acc][:39]
        sub = G_agg.subgraph(ego_nodes)
        pos = nx.spring_layout(sub, seed=42)
        score_map = scores_df.set_index("account_id")["band"].to_dict()

        edge_x, edge_y = [], []
        for u, v in sub.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        fig_ego = go.Figure()
        fig_ego.add_trace(
            go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.2, color="#94A3B8"), hoverinfo="none")
        )
        node_x = [pos[n][0] for n in sub.nodes()]
        node_y = [pos[n][1] for n in sub.nodes()]
        node_colors = [BAND_COLORS.get(score_map.get(n, "Low"), "#64748B") for n in sub.nodes()]
        node_sizes = [22 if n == selected_acc else 13 for n in sub.nodes()]
        fig_ego.add_trace(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=list(sub.nodes()),
                textposition="top center",
                textfont=dict(size=9),
                marker=dict(size=node_sizes, color=node_colors, line=dict(width=1.5, color="#0F172A")),
            )
        )
        fig_ego.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        st.plotly_chart(fig_ego, width="stretch")

# Row 4: Counterparties & Detections
c_cp, c_det = st.columns(2)
with c_cp:
    st.subheader("Top Counterparties")
    if not acc_txns.empty:
        cp_df = acc_txns.copy()
        cp_df["counterparty"] = cp_df.apply(
            lambda r: r["dst"] if r["src"] == selected_acc else r["src"], axis=1
        )
        summary_cp = (
            cp_df.groupby(["counterparty", "direction"])
            .agg(txns=("txn_id", "count"), total_inr=("amount", "sum"))
            .reset_index()
            .sort_values("total_inr", ascending=False)
            .head(10)
        )
        summary_cp["total_inr"] = summary_cp["total_inr"].map(format_inr)
        st.dataframe(summary_cp, width="stretch", hide_index=True)

with c_det:
    st.subheader("Detections Involving Account")
    my_dets = [d for d in detections if selected_acc in d.accounts]
    if not my_dets:
        st.info("No specific pattern detections attached to this account.")
    else:
        det_tbl = pd.DataFrame(
            [
                {
                    "Detector": d.detector,
                    "Group ID": d.group_id,
                    "Strength": round(d.strength, 2),
                    "Members": len(d.accounts),
                    "Txns": len(d.txn_ids),
                }
                for d in my_dets
            ]
        )
        st.dataframe(det_tbl, width="stretch", hide_index=True)
