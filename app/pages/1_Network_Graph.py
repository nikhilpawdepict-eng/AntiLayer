"""Page 1: Interactive Network Graph (Spec Section 9)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

import config
from app.ui_helpers import (
    BAND_COLORS,
    apply_score_filters,
    check_outputs_ready,
    format_inr,
    load_detections,
    load_graphs,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)

setup_page("Network Graph", icon="🕸️")
st.title("1. Transaction Network Graph")
st.caption("Interactive network view coloured by risk band. Synthetic data only.")

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
detections = load_detections()
filters = render_sidebar_filters(scores_df, txns_df)
filtered_scores = apply_score_filters(scores_df, filters)

_G_multi, G_agg, _G_und = load_graphs()

# Legend
leg1, leg2, leg3, leg4 = st.columns([1, 1, 1, 3])
leg1.markdown(f'<span style="color:{BAND_COLORS["High"]};font-weight:700;">● High (70–100)</span>', unsafe_allow_html=True)
leg2.markdown(f'<span style="color:{BAND_COLORS["Medium"]};font-weight:700;">● Medium (35–69)</span>', unsafe_allow_html=True)
leg3.markdown(f'<span style="color:{BAND_COLORS["Low"]};font-weight:700;">● Low (0–34)</span>', unsafe_allow_html=True)
leg4.caption("Node size scales with risk score; edge width scales with aggregated rupee volume.")

c1, c2, c3, c4 = st.columns(4)
min_graph_score = c1.slider("Graph min score", 0, 100, 35, step=5)
det_types = ["All"] + sorted({d.detector for d in detections if d.detector != "community"})
selected_det = c2.selectbox("Detector / Pattern", det_types)
comm_opts = ["All"] + sorted({c for c in scores_df["community_id"].tolist() if c})
selected_comm = c3.selectbox("Community", comm_opts)
focus_options = ["None (top risk subgraph)"] + scores_df["account_id"].tolist()
focus_acc = c4.selectbox("Focus neighbourhood of account", focus_options)

score_map = scores_df.set_index("account_id").to_dict("index")
max_nodes = int(config.THRESHOLDS["graph_max_nodes"])

if focus_acc != "None (top risk subgraph)" and focus_acc in G_agg:
    ego = nx.ego_graph(G_agg.to_undirected(), focus_acc, radius=1)
    selected_nodes = list(ego.nodes())[:max_nodes]
else:
    cand = filtered_scores[filtered_scores["risk_score"] >= min_graph_score].copy()
    if selected_det != "All":
        det_accs = {a for d in detections if d.detector == selected_det for a in d.accounts}
        cand = cand[cand["account_id"].isin(det_accs)]
    if selected_comm != "All":
        cand = cand[cand["community_id"].str.contains(selected_comm, na=False)]
    selected_nodes = cand["account_id"].tolist()[:max_nodes]
    # Include 1-hop context neighbours for visual continuity while staying under cap
    context = set(selected_nodes)
    for n in selected_nodes:
        if n not in G_agg:
            continue
        for nbr in list(G_agg.successors(n)) + list(G_agg.predecessors(n)):
            if len(context) >= max_nodes:
                break
            context.add(nbr)
    selected_nodes = list(context)

if not selected_nodes:
    st.info("No nodes match the selected graph filters. Try lowering 'Graph min score' to 0.")
    st.stop()

sub_g = G_agg.subgraph(selected_nodes)
st.caption(f"Showing **{sub_g.number_of_nodes()}** nodes and **{sub_g.number_of_edges()}** aggregated edges (cap: {max_nodes}).")

net = Network(
    height="580px",
    width="100%",
    directed=True,
    bgcolor="#FFFFFF",
    font_color="#0F172A",
    cdn_resources="in_line",
)
net.barnes_hut(gravity=-3500, central_gravity=0.35, spring_length=130)
net.set_options(
    '{"physics": {"stabilization": {"enabled": true, "iterations": 80}}, "interaction": {"hover": true}}'
)

for node in sub_g.nodes():
    info = score_map.get(node, {})
    score = int(info.get("risk_score", 0))
    band = str(info.get("band", "Low"))
    color = BAND_COLORS.get(band, "#64748B")
    acc_type = str(sub_g.nodes[node].get("account_type", ""))
    title = (
        f"{node} ({acc_type})<br>"
        f"Score: {score}/100 ({band})<br>"
        f"Case: {info.get('case_id') or 'None'}<br>"
        f"Stoppable (est): {format_inr(float(info.get('stoppable_value', 0.0)))}"
    )
    net.add_node(
        node,
        label=node,
        title=title,
        color=color,
        size=12 + int(score * 0.25),
        borderWidth=2 if node == focus_acc else 1,
    )

for u, v, data in sub_g.edges(data=True):
    amt = float(data.get("total_amount", 0.0))
    cnt = int(data.get("txn_count", 1))
    width = max(1.0, min(8.0, amt / 20000.0))
    net.add_edge(
        u,
        v,
        value=width,
        title=f"{u} → {v}: {format_inr(amt)} ({cnt} txns)",
        color="#94A3B8",
    )

html_content = net.generate_html()

if hasattr(st, "iframe"):
    st.iframe(html_content, height=600)
else:
    components.html(html_content, height=600, scrolling=False)
