"""Page 2: Account Investigation, Directory & Freeze Priority Simulator."""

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

import config
from app.ui_helpers import (
    BAND_COLORS,
    apply_score_filters,
    band_badge_html,
    build_enriched_accounts_view,
    check_outputs_ready,
    format_inr,
    format_str_brief,
    load_accounts,
    load_detections,
    load_devices,
    load_graphs,
    load_peers,
    load_scores,
    load_signals,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)
from src.freeze import compute_freeze_metrics, simulate_freeze

setup_page("Investigate and Freeze")
st.title("Account Investigation & Freeze Simulator")
st.caption("Filter accounts by KYC account_type or risk band, inspect both-sides evidence, export an STR brief, and simulate freeze timing.")

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
signals_df = load_signals()
peers_df = load_peers()
accounts_df = load_accounts()
txns_df = load_transactions()
devices_df = load_devices()
detections = load_detections()
_G_multi, G_agg, _G_und = load_graphs()

filters = render_sidebar_filters(scores_df, txns_df)
enriched = build_enriched_accounts_view(scores_df, accounts_df, devices_df)
filtered = apply_score_filters(enriched, filters)

# ------------------------------------------------------------------
# 1. Account Directory with account_type Filter & Quick Compare Presets
# ------------------------------------------------------------------
with st.expander("Account Directory & Account-Type Filter (Merchants, Salary Employers, Mules)", expanded=True):
    d1, d2, d3 = st.columns([1.6, 1.0, 1.0])
    search_q = d1.text_input("Search account, case, device ID, or signal", placeholder="e.g. ACC00001, DEV_OP_001, hub_0001")
    type_options = ["All"] + sorted(enriched["account_type"].unique().tolist())
    chosen_type = d2.selectbox("Filter by Account Type", type_options)
    sort_col = d3.selectbox("Sort by", ["risk_score", "freeze_priority", "stoppable_value", "account_id"])

    dir_df = filtered.copy()
    if chosen_type != "All":
        dir_df = dir_df[dir_df["account_type"] == chosen_type]
    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            dir_df["account_id"].str.lower().str.contains(q, na=False)
            | dir_df["case_id"].str.lower().str.contains(q, na=False)
            | dir_df["device_id"].str.lower().str.contains(q, na=False)
            | dir_df["top_signals"].str.lower().str.contains(q, na=False)
        )
        dir_df = dir_df[mask]
    dir_df = dir_df.sort_values(sort_col, ascending=(sort_col == "account_id")).reset_index(drop=True)

    st.caption(f"Showing {len(dir_df):,} accounts.")
    if not dir_df.empty:
        disp_dir = dir_df[
            ["account_id", "account_type", "kyc_tier", "device_id", "risk_score", "band", "case_id", "stoppable_value", "top_signals"]
        ].copy()
        disp_dir["stoppable_value"] = disp_dir["stoppable_value"].map(format_inr)
        disp_dir = disp_dir.rename(columns={"stoppable_value": "stoppable (est.)"})
        st.dataframe(disp_dir.head(200), use_container_width=True, hide_index=True, height=230)

        st.download_button(
            label="Export Filtered Account Register (CSV)",
            data=dir_df.to_csv(index=False).encode("utf-8"),
            file_name="antilayer_account_register.csv",
            mime="text/csv",
        )

# Quick comparison buttons (Mule vs Merchant vs Salary Employer)
top_mule_id = str(scores_df.iloc[0]["account_id"]) if not scores_df.empty else ""
merch_ids = accounts_df[accounts_df["account_type"] == "merchant"]["account_id"].tolist()
sal_ids = accounts_df[accounts_df["account_type"] == "salary_employer"]["account_id"].tolist()

qb1, qb2, qb3, _qb4 = st.columns([1.2, 1.3, 1.3, 1.6])
if top_mule_id and qb1.button(f"Inspect Top Mule ({top_mule_id})", use_container_width=True):
    st.session_state["investigate_account"] = top_mule_id
if merch_ids and qb2.button(f"Inspect Busy Merchant ({merch_ids[0]})", use_container_width=True):
    st.session_state["investigate_account"] = str(merch_ids[0])
if sal_ids and qb3.button(f"Inspect Salary Employer ({sal_ids[0]})", use_container_width=True):
    st.session_state["investigate_account"] = str(sal_ids[0])

account_ids = scores_df["account_id"].tolist()
preselected = st.session_state.get("investigate_account") or st.query_params.get("account")
default_idx = account_ids.index(preselected) if preselected in account_ids else 0
selected_acc = st.selectbox("Selected Account for Deep-Dive", account_ids, index=default_idx)

row = scores_df[scores_df["account_id"] == selected_acc].iloc[0]
acc_meta = accounts_df[accounts_df["account_id"] == selected_acc].iloc[0]
dev_rows = devices_df[devices_df["account_id"] == selected_acc] if not devices_df.empty else pd.DataFrame()
dev_meta = dev_rows.iloc[0].to_dict() if not dev_rows.empty else {}
band = str(row["band"])
score = int(row["risk_score"])

# ------------------------------------------------------------------
# 2. Account Deep-Dive + Both-Sides Explanation + STR Brief Export
# ------------------------------------------------------------------
col_g, col_info = st.columns([1.05, 2.25])

with col_g:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": f"Risk Score ({band})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": BAND_COLORS.get(band, "#0B2545")},
                "steps": [
                    {"range": [0, 34], "color": "#DCFCE7"},
                    {"range": [35, 69], "color": "#FEF3C7"},
                    {"range": [70, 100], "color": "#FEE2E2"},
                ],
            },
        )
    )
    fig_gauge.update_layout(height=235, margin=dict(l=20, r=20, t=40, b=10))
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_info:
    h_left, h_right = st.columns([2.2, 1.0])
    with h_left:
        st.markdown(f"### `{selected_acc}` &nbsp; {band_badge_html(band)}", unsafe_allow_html=True)
    with h_right:
        str_text = format_str_brief(selected_acc, row.to_dict(), acc_meta.to_dict(), dev_meta, detections)
        st.download_button(
            label="Download STR Brief (.txt)",
            data=str_text.encode("utf-8"),
            file_name=f"STR_Brief_{selected_acc}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Account Type", str(acc_meta["account_type"]))
    m2.metric("KYC / Created", f"{acc_meta['kyc_tier']} · {acc_meta['created_date']}")
    m3.metric("Device ID", str(dev_meta.get("device_id", "N/A")))
    m4.metric("Stoppable (est.)", format_inr(float(row["stoppable_value"])))
    m5.metric("Freeze Priority (est.)", format_inr(float(row["freeze_priority"])))

    st.info(f"**Why suspicious:** {row['explanation_suspicious']}")
    st.success(f"**Innocent-explanation check:** {row['explanation_innocent']}")

c_sig, c_peer = st.columns(2)
with c_sig:
    st.subheader("Signal & ML Breakdown")
    sig_row = signals_df[signals_df["account_id"] == selected_acc]
    if sig_row.empty:
        st.info("No signal breakdown available.")
    else:
        sig_cols = [c for c in sig_row.columns if c not in ("account_id", "rule_score")]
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
        fig_sig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_sig, use_container_width=True)
        if "ml_prob" in sig_row.columns and "rule_score" in sig_row.columns:
            st.caption(
                f"Graph Rules: **{int(sig_row.iloc[0]['rule_score'])}/100** · "
                f"Inductive ML Probability: **{float(sig_row.iloc[0]['ml_prob']):.1%}** · "
                f"Final Hybrid Score: **{score}/100**"
            )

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
                {"Feature": "Unique Senders", "Value": f"{int(pr['unique_senders'])}", f"Pct ({acc_type})": f"{pr['pct_unique_senders']:.0f}th", "Pct (individuals)": f"{pr['ind_pct_unique_senders']:.0f}th"},
                {"Feature": "Unique Recipients", "Value": f"{int(pr['unique_recipients'])}", f"Pct ({acc_type})": f"{pr['pct_unique_recipients']:.0f}th", "Pct (individuals)": f"{pr['ind_pct_unique_recipients']:.0f}th"},
                {"Feature": "Pass-through Ratio", "Value": f"{pr['pass_ratio']:.2f}", f"Pct ({acc_type})": f"{pr['pct_pass_ratio']:.0f}th", "Pct (individuals)": f"{pr['ind_pct_pass_ratio']:.0f}th"},
                {"Feature": "Median Dwell (min)", "Value": f"{pr['median_dwell_min']:.1f}", f"Pct ({acc_type})": f"{pr['pct_median_dwell_min']:.0f}th", "Pct (individuals)": f"{pr['ind_pct_median_dwell_min']:.0f}th"},
                {"Feature": "Txns / Day", "Value": f"{pr['txns_per_day']:.2f}", f"Pct ({acc_type})": f"{pr['pct_txns_per_day']:.0f}th", "Pct (individuals)": f"{pr['ind_pct_txns_per_day']:.0f}th"},
                {"Feature": "Avg Amount", "Value": format_inr(float(pr["avg_amount"])), f"Pct ({acc_type})": f"{pr['pct_avg_amount']:.0f}th", "Pct (individuals)": f"{pr['ind_pct_avg_amount']:.0f}th"},
            ]
        )
        st.dataframe(peer_table, use_container_width=True, hide_index=True, height=250)
        st.caption(f"Overall peer deviation: **{pr['peer_deviation']:.2f}** (0 = typical for {acc_type}, 1 = extreme outlier).")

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
        fig_tl.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_tl, use_container_width=True)

with c_ego:
    st.subheader("Local Ego Network")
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
        fig_ego.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.2, color="#94A3B8"), hoverinfo="none"))
        node_x = [pos[n][0] for n in sub.nodes()]
        node_y = [pos[n][1] for n in sub.nodes()]
        fig_ego.add_trace(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=list(sub.nodes()),
                textposition="top center",
                textfont=dict(size=9),
                marker=dict(
                    size=[22 if n == selected_acc else 13 for n in sub.nodes()],
                    color=[BAND_COLORS.get(score_map.get(n, "Low"), "#64748B") for n in sub.nodes()],
                    line=dict(width=1.5, color="#0F172A"),
                ),
            )
        )
        fig_ego.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(fig_ego, use_container_width=True)

# ------------------------------------------------------------------
# 3. Freeze Priority Simulator ("What if we freeze Account X at time t?")
# ------------------------------------------------------------------
st.divider()
st.subheader("Freeze Priority & What-If Simulation")

if not txns_df.empty:
    txns_dt = pd.to_datetime(txns_df["ts"])
    min_t, max_t = txns_dt.min().to_pydatetime(), txns_dt.max().to_pydatetime()

    sim_candidates = scores_df[scores_df["case_id"] != ""]["account_id"].tolist() or scores_df["account_id"].head(10).tolist()
    default_sim = selected_acc if selected_acc in sim_candidates else sim_candidates[0]

    s1, s2 = st.columns([1.0, 2.0])
    target_acc = s1.selectbox("Account to simulate freeze", sim_candidates, index=sim_candidates.index(default_sim))
    acc_case_id = str(scores_df.loc[scores_df["account_id"] == target_acc, "case_id"].iloc[0])

    live_scores, live_cases = compute_freeze_metrics(
        scores_df=scores_df,
        txns_df=txns_df,
        detections=detections,
        as_of=max_t,
        retention_window_hours=int(config.THRESHOLDS["retention_window_hours"]),
    )

    case_members = [target_acc]
    if not live_cases.empty and acc_case_id:
        match_c = live_cases[live_cases["case_id"] == acc_case_id]
        if not match_c.empty:
            case_members = str(match_c.iloc[0]["members"]).split(";")

    case_txns = txns_df[txns_df["src"].isin(case_members) | txns_df["dst"].isin(case_members)]
    if not case_txns.empty:
        c_min = pd.to_datetime(case_txns["ts"]).min().to_pydatetime()
        c_max = pd.to_datetime(case_txns["ts"]).max().to_pydatetime()
        c_mid = c_min + (c_max - c_min) * 0.35
    else:
        c_min, c_max, c_mid = min_t, max_t, min_t

    freeze_t = s2.slider("Simulated freeze timestamp (t)", min_value=c_min, max_value=c_max, value=c_mid, format="YYYY-MM-DD HH:mm")
    sim = simulate_freeze(target_acc, case_members, txns_df, freeze_t)

    fm1, fm2, fm3 = st.columns(3)
    fm1.metric("Prevented First-Hop Outflows (Conservative Est.)", format_inr(sim["prevented_first_hop"]))
    fm2.metric("Downstream Exposure (Upper Bound Est.)", format_inr(sim["downstream_exposure"]))
    fm3.metric("Reachable Downstream Txns", f"{sim['affected_txn_count']}")
    st.caption("Prevented first-hop is the conservative headline figure; downstream exposure is an upper bound (never add both together).")

    tl_df = sim["timeline"]
    if not tl_df.empty:
        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(x=tl_df["ts"], y=tl_df["without_freeze"], mode="lines+markers", name="Without freeze", line=dict(color="#DC2626")))
        fig_sim.add_trace(go.Scatter(x=tl_df["ts"], y=tl_df["with_freeze"], mode="lines+markers", name="With freeze at t", line=dict(color="#16A34A")))
        fig_sim.update_layout(
            title=f"Cumulative Case Outflow With vs Without Freezing {target_acc}",
            xaxis_title="Timestamp",
            yaxis_title="Cumulative Outflow (INR est.)",
            height=280,
            margin=dict(l=10, r=10, t=38, b=10),
        )
        st.plotly_chart(fig_sim, use_container_width=True)
