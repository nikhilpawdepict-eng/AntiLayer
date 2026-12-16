"""Page 4: Rings & Chains Case Explorer (Spec Section 9)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from app.ui_helpers import (
    BAND_COLORS,
    check_outputs_ready,
    format_inr,
    load_detections,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)

setup_page("Rings and Chains", icon="🔗")
st.title("4. Rings & Chains")
st.caption("Detected multi-account typologies grouped by case. Synthetic data only.")

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
detections = load_detections()
render_sidebar_filters(scores_df, txns_df)

band_map = scores_df.set_index("account_id")["band"].to_dict()
stop_map = scores_df.set_index("account_id")["stoppable_value"].to_dict()

tab_map = {
    "Circular Rings": "cycle",
    "Layering Chains": "layering_path",
    "Mule Hubs": "mule_hub",
    "Structuring Cases": "structuring",
}

tabs = st.tabs(list(tab_map.keys()))

for tab, (label, det_key) in zip(tabs, tab_map.items()):
    with tab:
        matching = [d for d in detections if d.detector == det_key]
        if not matching:
            st.info(f"No {label.lower()} detected in the current run.")
            continue

        for det in matching:
            case_txns = txns_df[txns_df["txn_id"].isin(det.txn_ids)] if det.txn_ids else txns_df[0:0]
            total_val = float(case_txns["amount"].sum()) if not case_txns.empty else 0.0
            case_stop = sum(float(stop_map.get(a, 0.0)) for a in det.accounts)
            if not case_txns.empty:
                ts_dt = case_txns["ts"].astype("datetime64[ns]")
                dur_hrs = round((ts_dt.max() - ts_dt.min()).total_seconds() / 3600.0, 1)
            else:
                dur_hrs = 0.0

            with st.container(border=True):
                h1, h2, h3, h4, h5 = st.columns([1.2, 1.1, 1.1, 1.1, 1.1])
                h1.markdown(f"### `{det.group_id}`")
                h2.metric("Total Flow (est.)", format_inr(total_val))
                h3.metric("Stoppable Value (est.)", format_inr(case_stop))
                h4.metric("Strength / Duration", f"{det.strength:.2f} · {dur_hrs}h")
                primary_acc = det.accounts[0] if det.accounts else ""
                if primary_acc and h5.button("Open in Investigation", key=f"inv_{det.group_id}"):
                    st.session_state["investigate_account"] = primary_acc
                    st.switch_page("pages/3_Account_Investigation.py")

                st.write("**Members:** " + ", ".join(f"`{a}` ({band_map.get(a, 'Low')})" for a in det.accounts))

                if not case_txns.empty:
                    g = nx.DiGraph()
                    for r in case_txns.itertuples(index=False):
                        g.add_edge(str(r.src), str(r.dst))
                    pos = nx.spring_layout(g, seed=42)
                    ex, ey = [], []
                    for u, v in g.edges():
                        ex.extend([pos[u][0], pos[v][0], None])
                        ey.extend([pos[u][1], pos[v][1], None])

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=1.4, color="#64748B"), hoverinfo="none"))
                    nodes = list(g.nodes())
                    fig.add_trace(
                        go.Scatter(
                            x=[pos[n][0] for n in nodes],
                            y=[pos[n][1] for n in nodes],
                            mode="markers+text",
                            text=nodes,
                            textposition="top center",
                            textfont=dict(size=9),
                            marker=dict(
                                size=[18 if n in det.accounts else 11 for n in nodes],
                                color=[BAND_COLORS.get(band_map.get(n, "Low"), "#64748B") for n in nodes],
                            ),
                        )
                    )
                    fig.update_layout(
                        height=240,
                        margin=dict(l=5, r=5, t=5, b=5),
                        showlegend=False,
                        xaxis=dict(visible=False),
                        yaxis=dict(visible=False),
                    )
                    st.plotly_chart(fig, width="stretch")
