"""Page 1: Trace & Money Replay — Chronological Flow Replay, Network Graph & Typology Cases."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import networkx as nx
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

import config
from app.ui_helpers import (
    BAND_COLORS,
    apply_score_filters,
    check_outputs_ready,
    format_inr,
    load_accounts,
    load_detections,
    load_graphs,
    load_scores,
    load_transactions,
    render_3d_network_html,
    render_sidebar_filters,
    setup_page,
)
from src.replay import build_replay_frames, list_replayable_cases

setup_page("Trace and Replay")
st.title("Trace & Money Replay")
st.caption("Watch how illicit funds move hop by hop, explore the transaction graph, and browse detected rings, chains, hubs, and device syndicates.")

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
accounts_df = load_accounts()
txns_df = load_transactions()
detections = load_detections()
_G_multi, G_agg, _G_und = load_graphs()

filters = render_sidebar_filters(scores_df, txns_df)
filtered_scores = apply_score_filters(scores_df, filters)
acc_type_map = accounts_df.set_index("account_id")["account_type"].to_dict() if not accounts_df.empty else {}

tab_3d, tab_replay, tab_graph, tab_cases = st.tabs(
    ["3D Network Spotlight", "Money Replay", "Interactive 2D Graph", "Detected Typology Cases"]
)

# ------------------------------------------------------------------
# Tab 0: Interactive 3D Rotating Network Spotlight
# ------------------------------------------------------------------
with tab_3d:
    st.caption("Interactive 3D topology of top-risk clusters with animated rupee flow pulses (drag to orbit, scroll to zoom, hover nodes).")
    c3d_1, c3d_2 = st.columns([1.2, 2.0])
    case_opts_3d = ["Top High-Risk Network"] + [c["case_id"] for c in list_replayable_cases(detections)]
    chosen_3d = c3d_1.selectbox("3D Focus Scope", case_opts_3d)

    score_map_3d = scores_df.set_index("account_id").to_dict("index")
    if chosen_3d == "Top High-Risk Network":
        seed_nodes = scores_df[scores_df["risk_score"] >= 65]["account_id"].head(28).tolist()
        if not seed_nodes:
            seed_nodes = scores_df["account_id"].head(25).tolist()
        ctx = set(seed_nodes)
        for n in seed_nodes:
            if n in G_agg:
                for nbr in list(G_agg.successors(n))[:2] + list(G_agg.predecessors(n))[:2]:
                    if len(ctx) < 55:
                        ctx.add(nbr)
        sub_3d = G_agg.subgraph(list(ctx))
    else:
        det_match = [d for d in detections if d.group_id == chosen_3d]
        case_accs = sorted({a for d in det_match for a in d.accounts})
        sub_3d = G_agg.subgraph(case_accs)

    if sub_3d.number_of_nodes() == 0:
        st.info("No nodes available for 3D rendering.")
    else:
        pos_3d = nx.spring_layout(sub_3d, dim=3, seed=config.SEED)
        bank_map_3d = accounts_df.set_index("account_id")["bank"].to_dict() if not accounts_df.empty else {}
        nodes_payload = [
            {
                "id": str(n),
                "x": float(pos_3d[n][0]),
                "y": float(pos_3d[n][1]),
                "z": float(pos_3d[n][2]),
                "score": int(score_map_3d.get(str(n), {}).get("risk_score", 0)),
                "band": str(score_map_3d.get(str(n), {}).get("band", "Low")),
                "case_id": str(score_map_3d.get(str(n), {}).get("case_id", "")),
                "account_type": str(acc_type_map.get(str(n), "individual")),
                "bank": str(bank_map_3d.get(str(n), "UPI")),
                "color": BAND_COLORS.get(str(score_map_3d.get(str(n), {}).get("band", "Low")), "#0F4C81"),
            }
            for n in sub_3d.nodes()
        ]
        edges_payload = [
            {
                "src": str(u),
                "dst": str(v),
                "amount": float(d.get("total_amount", 1000.0)),
            }
            for u, v, d in list(sub_3d.edges(data=True))[:180]
        ]
        c3d_2.caption(f"Rendering {len(nodes_payload)} nodes and {len(edges_payload)} animated flow edges in 3D.")
        html_3d = render_3d_network_html(
            nodes_payload,
            edges_payload,
            height=480,
            title=f"AntiLayer 3D — {chosen_3d}",
            theme="light",
        )
        components.html(html_3d, height=495, scrolling=False)

# ------------------------------------------------------------------
# Tab 1: Money Replay (Chronological Playback + First-Alert Marker)
# ------------------------------------------------------------------
with tab_replay:
    cases = list_replayable_cases(detections)
    if not cases:
        st.info("No replayable ring, chain, mule hub, or structuring cases found.")
    else:
        case_labels = {
            c["case_id"]: f"{c['case_id']} ({c['detector']}, {len(c['accounts'])} accounts)"
            for c in cases
        }
        selected_case = st.selectbox(
            "Select Case to Replay",
            options=[c["case_id"] for c in cases],
            format_func=lambda cid: case_labels[cid],
        )

        replay = build_replay_frames(selected_case, detections, txns_df, scores_df)
        frames = replay["frames"]
        positions = replay["positions"]
        node_bands = replay["node_bands"]
        first_flag_ts = replay["first_flag_ts"]

        if not frames:
            st.info("No transactions found for this case.")
        else:
            step_idx = st.slider(
                "Step Scrubber (or press Play inside the canvas below)",
                min_value=1,
                max_value=len(frames),
                value=len(frames),
            )
            cur_frame = frames[step_idx - 1]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Moved So Far (est.)", format_inr(cur_frame["moved_so_far"]))
            k2.metric("Accounts Touched", f"{cur_frame['accounts_touched']} / {len(positions)}")
            k3.metric("Elapsed Since First Hop", f"{cur_frame['elapsed_minutes']:.1f} min")
            alert_text = f"Triggered at {first_flag_ts[:19]}" if first_flag_ts else "N/A"
            k4.metric("First Alert Status", "ALERT ACTIVE" if cur_frame["alert_triggered"] else "Pre-alert", alert_text)

            def _make_traces(frame: dict) -> list[go.Scatter]:
                ex, ey, hover_texts = [], [], []
                label_x, label_y, label_txt = [], [], []
                for edge in frame["edges"]:
                    u, v = edge["src"], edge["dst"]
                    if u not in positions or v not in positions:
                        continue
                    x0, y0 = positions[u]
                    x1, y1 = positions[v]
                    ex.extend([x0, x1, None])
                    ey.extend([y0, y1, None])
                    label_x.append((x0 + x1) / 2.0)
                    label_y.append((y0 + y1) / 2.0)
                    label_txt.append(f"INR {edge['amount']:,.0f}")
                    hover_texts.append(f"{u} -> {v}: INR {edge['amount']:,.0f}")

                touched = set(frame["touched_nodes"])
                nodes = list(positions.keys())
                nx_vals = [positions[n][0] for n in nodes]
                ny_vals = [positions[n][1] for n in nodes]
                n_colors = [
                    BAND_COLORS.get(node_bands.get(n, "Low"), "#64748B") if n in touched else "#CBD5E1"
                    for n in nodes
                ]
                n_sizes = [24 if n in touched else 14 for n in nodes]

                return [
                    go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=2.2, color="#0B2545"), hoverinfo="none", name="Flows"),
                    go.Scatter(x=label_x, y=label_y, mode="text", text=label_txt, textfont=dict(size=9, color="#0F172A"), hoverinfo="text", hovertext=hover_texts, name="Amounts"),
                    go.Scatter(x=nx_vals, y=ny_vals, mode="markers+text", text=nodes, textposition="top center", textfont=dict(size=10, color="#0F172A"), marker=dict(size=n_sizes, color=n_colors, line=dict(width=1.5, color="#0F172A")), name="Accounts"),
                ]

            plotly_frames = [
                go.Frame(
                    data=_make_traces(fr),
                    name=str(fr["step"]),
                    layout=go.Layout(
                        title_text=(
                            f"{selected_case} · Step {fr['step']}/{len(frames)} ({fr['ts'][:19]}) · "
                            f"Moved {format_inr(fr['moved_so_far'])} · "
                            f"{'FIRST ALERT TRIGGERED' if fr['alert_triggered'] else 'Pre-alert'}"
                        )
                    ),
                )
                for fr in frames
            ]

            fig_anim = go.Figure(
                data=_make_traces(cur_frame),
                frames=plotly_frames,
                layout=go.Layout(
                    title=(
                        f"{selected_case} · Step {cur_frame['step']}/{len(frames)} ({cur_frame['ts'][:19]}) · "
                        f"Moved {format_inr(cur_frame['moved_so_far'])}"
                    ),
                    height=460,
                    showlegend=False,
                    xaxis=dict(visible=False, range=[-1.4, 1.4]),
                    yaxis=dict(visible=False, range=[-1.4, 1.4]),
                    updatemenus=[
                        {
                            "type": "buttons",
                            "showactive": False,
                            "x": 0.02,
                            "y": -0.06,
                            "buttons": [
                                {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": 550, "redraw": True}, "fromcurrent": True}]},
                                {"label": "Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
                            ],
                        }
                    ],
                    sliders=[
                        {
                            "steps": [
                                {"method": "animate", "args": [[str(fr["step"])], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}], "label": f"{fr['step']}"}
                                for fr in frames
                            ],
                            "currentvalue": {"prefix": "Step: "},
                            "x": 0.18,
                            "len": 0.80,
                            "y": -0.06,
                        }
                    ],
                ),
            )
            st.plotly_chart(fig_anim, use_container_width=True)

            tl_rows = [{"ts": fr["ts"], "moved_so_far": fr["moved_so_far"]} for fr in frames]
            fig_flow = go.Figure()
            fig_flow.add_trace(
                go.Scatter(
                    x=[r["ts"] for r in tl_rows],
                    y=[r["moved_so_far"] for r in tl_rows],
                    mode="lines+markers",
                    name="Cumulative INR moved",
                    line=dict(color="#0B2545", width=2.5),
                )
            )
            if first_flag_ts:
                fig_flow.add_vline(x=first_flag_ts, line_dash="dash", line_color="#DC2626")
                fig_flow.add_annotation(
                    x=first_flag_ts,
                    y=max(r["moved_so_far"] for r in tl_rows),
                    text="First Alert Time",
                    showarrow=True,
                    arrowhead=2,
                    font=dict(color="#DC2626"),
                )
            fig_flow.update_layout(
                title="Cumulative Value Moved Over Time with First-Alert Marker",
                xaxis_title="Timestamp",
                yaxis_title="Cumulative INR Moved (est.)",
                height=250,
                margin=dict(l=10, r=10, t=35, b=10),
            )
            st.plotly_chart(fig_flow, use_container_width=True)

# ------------------------------------------------------------------
# Tab 2: Interactive Network Graph (PyVis)
# ------------------------------------------------------------------
with tab_graph:
    leg1, leg2, leg3, leg4 = st.columns([1, 1, 1, 3])
    leg1.markdown(f'<span style="color:{BAND_COLORS["High"]};font-weight:700;">● High (70-100)</span>', unsafe_allow_html=True)
    leg2.markdown(f'<span style="color:{BAND_COLORS["Medium"]};font-weight:700;">● Medium (35-69)</span>', unsafe_allow_html=True)
    leg3.markdown(f'<span style="color:{BAND_COLORS["Low"]};font-weight:700;">● Low (0-34)</span>', unsafe_allow_html=True)
    leg4.caption("Hover any node to view account_type, score, case ID, and stoppable estimate.")

    g1, g2, g3, g4 = st.columns(4)
    min_graph_score = g1.slider("Graph min score", 0, 100, 35, step=5)
    det_types = ["All"] + sorted({d.detector for d in detections if d.detector != "community"})
    selected_det = g2.selectbox("Detector / Pattern", det_types)
    comm_opts = ["All"] + sorted({c for c in scores_df["community_id"].tolist() if c})
    selected_comm = g3.selectbox("Community", comm_opts)
    focus_options = ["None (top risk subgraph)"] + scores_df["account_id"].tolist()
    focus_acc = g4.selectbox("Focus 1-hop neighbourhood", focus_options)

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
        st.info("No nodes match the selected graph filters. Lower 'Graph min score' to 0 to inspect normal accounts.")
    else:
        sub_g = G_agg.subgraph(selected_nodes)
        st.caption(f"Showing {sub_g.number_of_nodes()} nodes and {sub_g.number_of_edges()} aggregated edges (cap: {max_nodes}).")
        net = Network(height="540px", width="100%", directed=True, bgcolor="#FFFFFF", font_color="#0F172A", cdn_resources="in_line")
        net.barnes_hut(gravity=-3500, central_gravity=0.35, spring_length=130)
        net.set_options('{"physics": {"stabilization": {"enabled": true, "iterations": 80}}, "interaction": {"hover": true}}')

        for node in sub_g.nodes():
            info = score_map.get(node, {})
            sc = int(info.get("risk_score", 0))
            bd = str(info.get("band", "Low"))
            atype = str(sub_g.nodes[node].get("account_type", acc_type_map.get(node, "")))
            title = (
                f"{node} ({atype})<br>"
                f"Score: {sc}/100 ({bd})<br>"
                f"Case: {info.get('case_id') or 'None'}<br>"
                f"Stoppable (est): {format_inr(float(info.get('stoppable_value', 0.0)))}"
            )
            net.add_node(node, label=node, title=title, color=BAND_COLORS.get(bd, "#64748B"), size=12 + int(sc * 0.25), borderWidth=2 if node == focus_acc else 1)

        for u, v, data in sub_g.edges(data=True):
            amt = float(data.get("total_amount", 0.0))
            cnt = int(data.get("txn_count", 1))
            net.add_edge(u, v, value=max(1.0, min(8.0, amt / 20000.0)), title=f"{u} -> {v}: {format_inr(amt)} ({cnt} txns)", color="#94A3B8")

        components.html(net.generate_html(), height=560, scrolling=False)

# ------------------------------------------------------------------
# Tab 3: Detected Typology Cases (Rings, Chains, Hubs, Structuring, Devices)
# ------------------------------------------------------------------
with tab_cases:
    typology_map = {
        "Circular Rings": "cycle",
        "Layering Chains": "layering_path",
        "Mule Hubs": "mule_hub",
        "Structuring Cases": "structuring",
        "Shared Device Syndicates": "device_footprint",
    }
    chosen_label = st.selectbox("Filter by Typology", list(typology_map.keys()))
    det_key = typology_map[chosen_label]
    matching = [d for d in detections if d.detector == det_key]
    band_map = scores_df.set_index("account_id")["band"].to_dict()
    stop_map = scores_df.set_index("account_id")["stoppable_value"].to_dict()

    if not matching:
        st.info(f"No {chosen_label.lower()} detected in the current run.")
    else:
        for det in matching:
            case_txns = txns_df[txns_df["txn_id"].isin(det.txn_ids)] if det.txn_ids else txns_df[0:0]
            total_val = float(case_txns["amount"].sum()) if not case_txns.empty else 0.0
            case_stop = sum(float(stop_map.get(a, 0.0)) for a in det.accounts)

            with st.container(border=True):
                h1, h2, h3, h4, h5 = st.columns([1.2, 1.1, 1.1, 1.0, 1.2])
                h1.markdown(f"**`{det.group_id}`**")
                h2.metric("Flow Volume (est.)", format_inr(total_val))
                h3.metric("Stoppable (est.)", format_inr(case_stop))
                h4.metric("Strength", f"{det.strength:.2f}")
                primary_acc = det.accounts[0] if det.accounts else ""
                if primary_acc and h5.button("Investigate & Freeze", key=f"inv_{det.group_id}"):
                    st.session_state["investigate_account"] = primary_acc
                    st.switch_page("pages/2_Investigate_and_Freeze.py")

                member_tags = ", ".join(
                    f"`{a}` ({acc_type_map.get(a, 'individual')} · {band_map.get(a, 'Low')})"
                    for a in det.accounts
                )
                st.caption(f"Members: {member_tags}")
                if det.detector == "device_footprint":
                    st.caption(
                        f"Shared Device: `{det.evidence.get('device_id', '')}` · "
                        f"IP Subnet(s): `{', '.join(det.evidence.get('ip_subnets', []))}` · "
                        f"Mean Pass-Through: {float(det.evidence.get('mean_pass_ratio', 0.0)):.0%}"
                    )
