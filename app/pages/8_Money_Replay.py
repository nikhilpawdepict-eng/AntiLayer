"""Page 8: Money Replay — Follow the Rupee (SPEC_ADDENDUM.md Section B)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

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
from src.replay import build_replay_frames, list_replayable_cases

setup_page("Money Replay", icon="▶️")
st.title("8. Money Replay — Follow the Rupee")
st.caption("Step-by-step animated replay of suspicious flows with first-alert detection marker. Synthetic data only.")

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
detections = load_detections()
render_sidebar_filters(scores_df, txns_df)

cases = list_replayable_cases(detections)
if not cases:
    st.info("No replayable ring, chain, mule hub, or structuring cases found.")
    st.stop()

case_labels = {c["case_id"]: f"{c['case_id']} ({c['detector']}, {len(c['accounts'])} accounts)" for c in cases}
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
    st.stop()

step_idx = st.slider(
    "Manual Step Scrubber (or press Play inside the animation below)",
    min_value=1,
    max_value=len(frames),
    value=len(frames),
)
cur_frame = frames[step_idx - 1]

k1, k2, k3, k4 = st.columns(4)
k1.metric("₹ Moved So Far (est.)", format_inr(cur_frame["moved_so_far"]))
k2.metric("Accounts Touched", f"{cur_frame['accounts_touched']} / {len(positions)}")
k3.metric("Time Since First Hop", f"{cur_frame['elapsed_minutes']:.1f} min")
alert_text = f"Triggered at {first_flag_ts[:19]}" if first_flag_ts else "N/A"
k4.metric("First Alert Marker", "ALERT ACTIVE" if cur_frame["alert_triggered"] else "Pre-alert", alert_text)

if first_flag_ts:
    st.caption(f"First alert condition met at **{first_flag_ts}** — steps at or after this time show how much could have been stopped earlier.")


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
        label_txt.append(f"₹{edge['amount']:,.0f}")
        hover_texts.append(f"{u} → {v}: ₹{edge['amount']:,.0f}")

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
        go.Scatter(
            x=ex,
            y=ey,
            mode="lines",
            line=dict(width=2.2, color="#0F4C81"),
            hoverinfo="none",
            name="Flows",
        ),
        go.Scatter(
            x=label_x,
            y=label_y,
            mode="text",
            text=label_txt,
            textfont=dict(size=9, color="#0F172A"),
            hoverinfo="text",
            hovertext=hover_texts,
            name="Amounts",
        ),
        go.Scatter(
            x=nx_vals,
            y=ny_vals,
            mode="markers+text",
            text=nodes,
            textposition="top center",
            textfont=dict(size=10, color="#0F172A"),
            marker=dict(size=n_sizes, color=n_colors, line=dict(width=1.5, color="#0F172A")),
            name="Accounts",
        ),
    ]


plotly_frames = [
    go.Frame(
        data=_make_traces(fr),
        name=str(fr["step"]),
        layout=go.Layout(
            title_text=(
                f"{selected_case} · Step {fr['step']}/{len(frames)} ({fr['ts'][:19]}) · "
                f"Moved {format_inr(fr['moved_so_far'])} · "
                f"{'🚨 FIRST ALERT TRIGGERED' if fr['alert_triggered'] else 'Pre-alert'}"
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
        height=500,
        showlegend=False,
        xaxis=dict(visible=False, range=[-1.4, 1.4]),
        yaxis=dict(visible=False, range=[-1.4, 1.4]),
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": -0.05,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 550, "redraw": True}, "fromcurrent": True}],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "steps": [
                    {
                        "method": "animate",
                        "args": [[str(fr["step"])], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                        "label": f"{fr['step']}",
                    }
                    for fr in frames
                ],
                "currentvalue": {"prefix": "Step: "},
                "x": 0.18,
                "len": 0.80,
                "y": -0.05,
            }
        ],
    ),
)

st.plotly_chart(fig_anim, width="stretch")

# Cumulative flow timeline with vertical First Alert marker
tl_df = [
    {"ts": fr["ts"], "moved_so_far": fr["moved_so_far"]}
    for fr in frames
]
fig_flow = go.Figure()
fig_flow.add_trace(
    go.Scatter(
        x=[r["ts"] for r in tl_df],
        y=[r["moved_so_far"] for r in tl_df],
        mode="lines+markers",
        name="Cumulative ₹ moved",
        line=dict(color="#0F4C81", width=2.5),
    )
)
if first_flag_ts:
    fig_flow.add_vline(x=first_flag_ts, line_dash="dash", line_color="#DC2626")
    fig_flow.add_annotation(
        x=first_flag_ts,
        y=max(r["moved_so_far"] for r in tl_df),
        text="First Alert Time",
        showarrow=True,
        arrowhead=2,
        font=dict(color="#DC2626"),
    )
fig_flow.update_layout(
    title="Cumulative Value Moved Over Time with First-Alert Line",
    xaxis_title="Timestamp",
    yaxis_title="Cumulative ₹ Moved (est.)",
    height=260,
    margin=dict(l=10, r=10, t=40, b=10),
)
st.plotly_chart(fig_flow, width="stretch")

