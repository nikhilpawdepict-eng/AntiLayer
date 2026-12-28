"""AntiLayer Command Cockpit — Option 2 Modern GovTech Investigation Portal.

Run with:
    streamlit run app/Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from app.ui_helpers import (
    BAND_COLORS,
    apply_score_filters,
    build_enriched_accounts_view,
    check_outputs_ready,
    clear_all_caches,
    format_inr,
    format_str_brief,
    kpi_card,
    load_accounts,
    load_cases,
    load_detections,
    load_devices,
    load_graphs,
    load_peers,
    load_scores,
    load_transactions,
    render_3d_network_html,
    render_sidebar_filters,
    setup_page,
    suspect_card_html,
)
from src.datagen.generate import generate_dataset
from src.freeze import simulate_freeze
from src.ingest import ingest_custom_dataset, inject_live_pattern
from src.live_check import evaluate_live_transfer
from src.pipeline import run_pipeline

setup_page("Command Cockpit")

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
accounts_df = load_accounts()
txns_df = load_transactions()
devices_df = load_devices()
peers_df = load_peers()
detections = load_detections()
cases_df = load_cases()
_G_multi, G_agg, _G_und = load_graphs()

filters = render_sidebar_filters(scores_df, txns_df)
enriched_scores = build_enriched_accounts_view(scores_df, accounts_df, devices_df)
filtered_scores = apply_score_filters(enriched_scores, filters)

# ------------------------------------------------------------------
# 1. Option 2 Icon-Badge KPI Row
# ------------------------------------------------------------------
n_accounts = len(scores_df)
n_txns = len(txns_df)
n_high = int((scores_df["band"] == "High").sum())
n_med = int((scores_df["band"] == "Medium").sum())
total_stoppable = float(scores_df["stoppable_value"].sum())
active_cases = cases_df[cases_df["case_stoppable_value"] > 0] if not cases_df.empty else cases_df

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    kpi_card("High-Risk Alerts", f"{n_high}", f"{n_txns:,} txns monitored", tone="red"),
    unsafe_allow_html=True,
)
k2.markdown(
    kpi_card("Stoppable Funds (24h Est.)", format_inr(total_stoppable), "Retained in Med/High accounts", tone="navy"),
    unsafe_allow_html=True,
)
k3.markdown(
    kpi_card("Accounts Flagged (Med+)", f"{n_high + n_med}", f"Out of {n_accounts:,} accounts", tone="amber"),
    unsafe_allow_html=True,
)
k4.markdown(
    kpi_card("Active Mule Cases", f"{len(active_cases)}", f"{len(cases_df)} total typologies detected", tone="slate"),
    unsafe_allow_html=True,
)

st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 2. Option 2 3-Column Investigation Cockpit
# ------------------------------------------------------------------
top_pool = filtered_scores if not filtered_scores.empty else enriched_scores
suspect_list = top_pool.sort_values(["risk_score", "freeze_priority"], ascending=False).head(15)
merch_ids = accounts_df[accounts_df["account_type"] == "merchant"]["account_id"].tolist()

all_acc_ids = scores_df["account_id"].tolist()
default_focus = str(suspect_list.iloc[0]["account_id"]) if not suspect_list.empty else all_acc_ids[0]
if "cockpit_acc" not in st.session_state or st.session_state["cockpit_acc"] not in all_acc_ids:
    st.session_state["cockpit_acc"] = default_focus

col_left, col_center, col_right = st.columns([1.05, 1.85, 1.05], gap="medium")

# --- LEFT COLUMN: Suspect Profiles & Mule Ring Matrix ---
with col_left:
    with st.container(border=True):
        st.markdown("#### Suspect Profiles & Risk Matrix")
        pick_opts = suspect_list["account_id"].tolist()
        for m_id in merch_ids[:1]:
            if m_id not in pick_opts:
                pick_opts.append(m_id)
        cur_acc = st.session_state["cockpit_acc"]
        if cur_acc not in pick_opts:
            pick_opts.insert(0, cur_acc)

        chosen_acc = st.selectbox(
            "Select Active Subject",
            pick_opts,
            index=pick_opts.index(cur_acc),
            label_visibility="collapsed",
        )
        if chosen_acc != cur_acc:
            st.session_state["cockpit_acc"] = chosen_acc

        active_id = st.session_state["cockpit_acc"]

        # Show top 3 suspect cards + 1-click Legit Merchant contrast
        preview_rows = suspect_list.head(3).to_dict("records")
        for r in preview_rows:
            st.markdown(
                suspect_card_html(
                    account_id=str(r["account_id"]),
                    score=int(r["risk_score"]),
                    band=str(r["band"]),
                    acc_type=str(r.get("account_type", "individual")),
                    bank=str(r.get("bank", "UPI")),
                    device_id=str(r.get("device_id", "")),
                    case_id=str(r.get("case_id", "")),
                    summary=str(r.get("explanation_suspicious", "")),
                    active=(str(r["account_id"]) == active_id),
                ),
                unsafe_allow_html=True,
            )

        if merch_ids:
            if st.button(f"Compare Legit Merchant ({merch_ids[0]})", use_container_width=True):
                st.session_state["cockpit_acc"] = str(merch_ids[0])
                st.rerun()

        # Compact Guard Summary
        if not enriched_scores.empty:
            merch_fp = int(
                enriched_scores[
                    (enriched_scores["account_type"] == "merchant")
                    & (enriched_scores["band"].isin(["Medium", "High"]))
                ].shape[0]
            )
            sal_fp = int(
                enriched_scores[
                    (enriched_scores["account_type"] == "salary_employer")
                    & (enriched_scores["band"].isin(["Medium", "High"]))
                ].shape[0]
            )
            st.caption(f"Peer Guard Status: Merchants flagged `{merch_fp}` · Salary employers flagged `{sal_fp}`")

active_id = st.session_state["cockpit_acc"]
active_row = enriched_scores[enriched_scores["account_id"] == active_id].iloc[0].to_dict()
active_meta = accounts_df[accounts_df["account_id"] == active_id].iloc[0].to_dict()
dev_rows = devices_df[devices_df["account_id"] == active_id] if not devices_df.empty else pd.DataFrame()
active_dev = dev_rows.iloc[0].to_dict() if not dev_rows.empty else {}
active_case = str(active_row.get("case_id") or "")

# --- CENTER COLUMN: Interactive 3D Mule Flow Spotlight ---
with col_center:
    with st.container(border=True):
        st.markdown(f"#### Suspicious Network Spotlight — `{active_id}`")
        st.caption("Interactive 3D flow trace across bank & UPI nodes (drag to rotate, scroll to zoom, hover nodes).")

        # Build subgraph around active case or 1-hop ego network
        case_nodes: list[str] = []
        if active_case:
            case_dets = [d for d in detections if d.group_id == active_case]
            case_nodes = sorted({a for d in case_dets for a in d.accounts})
        if not case_nodes and active_id in G_agg:
            ego_u = nx.ego_graph(G_agg.to_undirected(), active_id, radius=1)
            case_nodes = [active_id] + [n for n in sorted(ego_u.nodes()) if n != active_id][:14]
        if not case_nodes:
            case_nodes = [active_id]

        # Include up to 8 sender/context nodes for hub clarity while keeping pills readable
        display_nodes = list(case_nodes)
        if active_id in G_agg and len(display_nodes) < 12:
            for nbr in list(G_agg.predecessors(active_id))[:4] + list(G_agg.successors(active_id))[:4]:
                if nbr not in display_nodes:
                    display_nodes.append(str(nbr))

        sub_c = G_agg.subgraph(display_nodes)
        pos_3d = nx.spring_layout(sub_c, dim=3, seed=config.SEED) if sub_c.number_of_nodes() > 1 else {active_id: (0.0, 0.0, 0.0)}
        score_lookup = enriched_scores.set_index("account_id").to_dict("index")

        nodes_payload = [
            {
                "id": str(n),
                "x": float(pos_3d[n][0]),
                "y": float(pos_3d[n][1]),
                "z": float(pos_3d[n][2]),
                "score": int(score_lookup.get(str(n), {}).get("risk_score", 0)),
                "band": str(score_lookup.get(str(n), {}).get("band", "Low")),
                "case_id": str(score_lookup.get(str(n), {}).get("case_id", "")),
                "account_type": str(score_lookup.get(str(n), {}).get("account_type", "individual")),
                "bank": str(score_lookup.get(str(n), {}).get("bank", "UPI")),
                "color": BAND_COLORS.get(str(score_lookup.get(str(n), {}).get("band", "Low")), "#0F4C81"),
            }
            for n in sub_c.nodes()
        ]
        edges_payload = [
            {
                "src": str(u),
                "dst": str(v),
                "amount": float(d.get("total_amount", 1000.0)),
            }
            for u, v, d in sorted(
                sub_c.edges(data=True),
                key=lambda item: float(item[2].get("total_amount", 0.0)),
                reverse=True,
            )[:24]
        ]

        spotlight_title = f"{active_case or active_id} ({len(nodes_payload)} nodes · {len(edges_payload)} flows)"
        html_3d = render_3d_network_html(
            nodes_payload,
            edges_payload,
            height=385,
            title=spotlight_title,
            theme="light",
        )
        components.html(html_3d, height=395, scrolling=False)

        c_m1, c_m2, c_m3 = st.columns(3)
        case_flow_sum = sum(e["amount"] for e in edges_payload)
        c_m1.metric("Spotlight Flow (est.)", format_inr(case_flow_sum))
        c_m2.metric("Account Stoppable", format_inr(float(active_row.get("stoppable_value", 0.0))))
        c_m3.metric("Device ID", str(active_dev.get("device_id", "Unique")))

# --- RIGHT COLUMN: Investigator Action Center ---
with col_right:
    with st.container(border=True):
        st.markdown(f"#### Action Center — `{active_case or active_id}`")
        st.caption(f"Subject `{active_id}` · Score **{int(active_row['risk_score'])}/100 ({active_row['band']})**")

        # Both-sides concise summary
        st.info(f"**Lead:** {active_row['explanation_suspicious']}")
        st.success(f"**Legit Check:** {active_row['explanation_innocent']}")

        # Prominent 1-Click Crimson / Amber / Navy Action Buttons
        if st.button("Freeze Account (Immediate Hold)", key="act_freeze_btn", use_container_width=True):
            frozen_set = st.session_state.setdefault("frozen_accounts", set())
            if active_id in frozen_set:
                frozen_set.remove(active_id)
            else:
                frozen_set.add(active_id)

        if st.button("Flag Shared Device & Peers", key="act_device_btn", use_container_width=True):
            st.session_state["show_device_peers_for"] = active_id

        str_brief = format_str_brief(active_id, active_row, active_meta, active_dev, detections)
        st.download_button(
            label="Download STR Investigation Brief",
            data=str_brief.encode("utf-8"),
            file_name=f"STR_Brief_{active_id}.txt",
            mime="text/plain",
            key="act_str_btn",
            use_container_width=True,
        )

        if st.button("Open Full Trace & Replay", use_container_width=True):
            st.session_state["investigate_account"] = active_id
            st.switch_page("pages/1_Trace_and_Replay.py")

        # Live Freeze Feedback
        frozen_set = st.session_state.get("frozen_accounts", set())
        if active_id in frozen_set and not txns_df.empty:
            acc_tx = txns_df[(txns_df["src"] == active_id) | (txns_df["dst"] == active_id)]
            if not acc_tx.empty:
                ts_vals = pd.to_datetime(acc_tx["ts"])
                t_mid = ts_vals.min() + (ts_vals.max() - ts_vals.min()) * 0.35
                sim = simulate_freeze(active_id, case_nodes, txns_df, t_mid)
                st.error(
                    f"**HOLD ACTIVE on `{active_id}`** · Simulated freeze at `{t_mid.strftime('%d %b %H:%M')}` "
                    f"blocks **{format_inr(sim['prevented_first_hop'])}** direct outflows "
                    f"(upper-bound downstream exposure: {format_inr(sim['downstream_exposure'])})."
                )

        # Shared Device Inspection Feedback
        if st.session_state.get("show_device_peers_for") == active_id:
            dev_id = str(active_dev.get("device_id", ""))
            if dev_id and not devices_df.empty:
                peers_same = devices_df[devices_df["device_id"] == dev_id]["account_id"].tolist()
                st.warning(f"Device `{dev_id}` ({active_dev.get('ip_subnet', '')}) linked to {len(peers_same)} account(s): {', '.join(peers_same)}")
            else:
                st.info("No shared operator device recorded for this account.")

        # Quick Signal Tags
        tags_html = "".join(
            f'<span class="al-tag-chip" style="background:#FEE2E2;color:#B91C1C;">{sig.split(":")[0]}</span>'
            for sig in str(active_row.get("top_signals", "")).split(";")
            if sig.strip()
        )
        if tags_html:
            st.markdown(f"**Active Signals:**<br>{tags_html}", unsafe_allow_html=True)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 3. Interactive Data Upload, Live Pattern Injector & Pre-Settlement Check
# ------------------------------------------------------------------
tab_upload, tab_inject, tab_guard, tab_types = st.tabs(
    ["Upload Custom CSV", "Inject Live Fraud Pattern", "Pre-Settlement Transfer Check", "Account Type Coverage"]
)

with tab_upload:
    st.caption(
        "Upload any external UPI/bank transactions CSV (`src, dst, amount` or `sender, receiver, amt`; "
        "optional `ts, channel, txn_id`) and optional `accounts.csv` to analyze real or custom data live."
    )
    up1, up2 = st.columns(2)
    txns_file = up1.file_uploader("Upload Transactions CSV", type=["csv"], key="up_txns_csv")
    accs_file = up2.file_uploader("Upload Accounts CSV (optional)", type=["csv"], key="up_accs_csv")

    b_up, b_rst, _b_sp = st.columns([1.3, 1.4, 2.3])
    if b_up.button("Analyze Uploaded CSV", type="primary", use_container_width=True):
        if txns_file is None:
            st.error("Please select a transactions CSV file first.")
        else:
            try:
                raw_t = pd.read_csv(txns_file)
                raw_a = pd.read_csv(accs_file) if accs_file is not None else None
                with st.spinner("Normalising schema, building graph, and running Hybrid AI pipeline..."):
                    up_summary = ingest_custom_dataset(raw_t, raw_a)
                    clear_all_caches()
                st.session_state.pop("last_inject_result", None)
                st.session_state.pop("cockpit_acc", None)
                st.success(
                    f"Analyzed {up_summary['accounts']} accounts and {up_summary['detections']} detections "
                    f"({up_summary['cases']} cases)."
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not process uploaded CSV: {exc}")

    if b_rst.button("Reset to Synthetic Benchmark (Seed 42)", use_container_width=True):
        with st.spinner("Restoring 2,501-account synthetic benchmark dataset..."):
            generate_dataset(seed=config.SEED, out_dir=config.DATA_DIR)
            run_pipeline(data_dir=config.DATA_DIR, outputs_dir=config.OUTPUTS_DIR)
            clear_all_caches()
            st.session_state.pop("last_inject_result", None)
            st.session_state.pop("cockpit_acc", None)
        st.rerun()

with tab_inject:
    st.caption("Inject new accounts or transfers into the active graph and watch the AI + detectors flag them live.")
    in1, in2, in3 = st.columns([1.6, 1.0, 1.0])
    inj_pattern = in1.selectbox(
        "Pattern to Inject Live",
        [
            "Mule Ring (4 Accounts + Shared Device)",
            "Rapid Layering Chain (5 Accounts)",
            "Structuring Burst (7 Splits < INR 50k)",
            "Single Custom Transfer",
        ],
    )
    inj_amt = in2.number_input("Base Amount (INR)", min_value=500, max_value=5_000_000, value=48000, step=1000, key="inj_amt")
    inj_btn = in3.button("Inject & Run AI Pipeline", type="primary", use_container_width=True)

    inj_src, inj_dst = None, None
    if inj_pattern == "Single Custom Transfer":
        s_col, d_col = st.columns(2)
        inj_src = s_col.selectbox("From Account", all_acc_ids, index=0, key="inj_src")
        inj_dst = d_col.selectbox("To Account", all_acc_ids, index=min(1, len(all_acc_ids) - 1), key="inj_dst")

    if inj_btn:
        with st.spinner("Injecting into graph and re-running detectors + ML scoring..."):
            before_high = int((scores_df["band"] == "High").sum())
            before_cases = len(cases_df)
            res = inject_live_pattern(
                pattern_type=inj_pattern,
                amount=float(inj_amt),
                custom_src=inj_src,
                custom_dst=inj_dst,
            )
            clear_all_caches()
            st.session_state["last_inject_result"] = {
                "summary": res,
                "before_high": before_high,
                "before_cases": before_cases,
            }
            if res.get("injected_accounts"):
                st.session_state["cockpit_acc"] = res["injected_accounts"][0]
        st.rerun()

    last_inj = st.session_state.get("last_inject_result")
    if last_inj:
        sm = last_inj["summary"]
        new_high = int(sm.get("band_counts", {}).get("High", 0))
        st.success(
            f"Injected {sm.get('injected_txns', 0)} transactions across {len(sm.get('injected_accounts', []))} account(s). "
            f"High-risk accounts: {last_inj['before_high']} -> {new_high} | "
            f"Total detected cases: {last_inj['before_cases']} -> {sm.get('cases', 0)}."
        )
        if sm.get("injected_accounts"):
            inj_view = scores_df[scores_df["account_id"].isin(sm["injected_accounts"])][
                ["account_id", "risk_score", "band", "case_id", "top_signals"]
            ]
            st.dataframe(inj_view, use_container_width=True, hide_index=True)

with tab_guard:
    st.caption("Evaluate an incoming transfer before settlement for network, device, structuring, and merchant checks.")
    top_mule = str(scores_df.iloc[0]["account_id"]) if not scores_df.empty else all_acc_ids[0]
    merch_sample = str(merch_ids[0]) if merch_ids else all_acc_ids[-1]
    ind_rows = accounts_df[accounts_df["account_type"] == "individual"]["account_id"].tolist()
    normal_payer = str(ind_rows[min(10, len(ind_rows) - 1)]) if ind_rows else all_acc_ids[-1]
    struct_rows = [d.accounts[0] for d in detections if d.detector == "structuring" and d.accounts]
    struct_src = str(struct_rows[0]) if struct_rows else top_mule

    shared_dev_src = top_mule
    if not devices_df.empty:
        top_dev = devices_df.loc[devices_df["account_id"] == top_mule, "device_id"]
        if not top_dev.empty:
            for cand in devices_df[devices_df["device_id"] == str(top_dev.iloc[0])]["account_id"].tolist():
                if cand != top_mule:
                    shared_dev_src = str(cand)
                    break

    p1, p2, p3, _p4 = st.columns([1.3, 1.3, 1.3, 1.5])
    if p1.button("Preset: Mule Syndicate Transfer", use_container_width=True):
        st.session_state["lc_src"], st.session_state["lc_dst"], st.session_state["lc_amt"], st.session_state["lc_chan"] = shared_dev_src, top_mule, 48500, "IMPS"
    if p2.button("Preset: Structuring Burst", use_container_width=True):
        st.session_state["lc_src"], st.session_state["lc_dst"], st.session_state["lc_amt"], st.session_state["lc_chan"] = struct_src, normal_payer, 49000, "IMPS"
    if p3.button("Preset: Legit Retail Payment", use_container_width=True):
        st.session_state["lc_src"], st.session_state["lc_dst"], st.session_state["lc_amt"], st.session_state["lc_chan"] = normal_payer, merch_sample, 1250, "UPI_P2M"

    d_src = st.session_state.get("lc_src", shared_dev_src)
    d_dst = st.session_state.get("lc_dst", top_mule)
    d_src = d_src if d_src in all_acc_ids else all_acc_ids[0]
    d_dst = d_dst if d_dst in all_acc_ids else all_acc_ids[min(1, len(all_acc_ids) - 1)]

    lc1, lc2, lc3, lc4 = st.columns([1.2, 1.2, 1.0, 0.9])
    sel_src = lc1.selectbox("Sender Account", all_acc_ids, index=all_acc_ids.index(d_src), key="lc_src_box")
    sel_dst = lc2.selectbox("Receiver Account", all_acc_ids, index=all_acc_ids.index(d_dst), key="lc_dst_box")
    sel_amt = lc3.number_input("Amount (INR)", min_value=10, max_value=10_000_000, value=int(st.session_state.get("lc_amt", 48500)), step=500, key="lc_amt_box")
    def_chan = st.session_state.get("lc_chan", "IMPS")
    sel_chan = lc4.selectbox("Channel", config.CHANNELS, index=config.CHANNELS.index(def_chan) if def_chan in config.CHANNELS else 0, key="lc_chan_box")

    verdict = evaluate_live_transfer(
        src=sel_src, dst=sel_dst, amount=float(sel_amt), channel=sel_chan,
        scores_df=scores_df, accounts_df=accounts_df, txns_df=txns_df,
        peer_df=peers_df, G_agg=G_agg, devices_df=devices_df,
    )
    dec = verdict["decision"]
    dec_color = "#DC2626" if "BLOCK" in dec else ("#D97706" if "HOLD" in dec else "#16A34A")
    dec_bg = "#FEF2F2" if "BLOCK" in dec else ("#FFFBEB" if "HOLD" in dec else "#F0FDF4")
    v1, v2 = st.columns([1.0, 2.2])
    with v1:
        st.markdown(
            f'<div class="al-verdict-box" style="border-left: 6px solid {dec_color}; background: {dec_bg};">'
            f'<div style="font-size:0.74rem;font-weight:700;color:#475569;text-transform:uppercase;">Verdict</div>'
            f'<div style="font-size:1.30rem;font-weight:800;color:{dec_color};margin:0.15rem 0;">{dec}</div>'
            f'<div style="font-size:0.85rem;color:#0F172A;">Risk Score: <strong>{verdict["transfer_risk_score"]}/100</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with v2:
        for r in verdict["reasons"]:
            st.markdown(f"- **Risk Check:** {r}")
        for ic in verdict["innocent_checks"]:
            st.markdown(f"- **Legit Guard:** {ic}")

with tab_types:
    if not enriched_scores.empty:
        type_summary = (
            enriched_scores.assign(is_flagged=enriched_scores["band"].isin(["Medium", "High"]))
            .groupby("account_type")
            .agg(
                Total=("account_id", "count"),
                High=("band", lambda s: int((s == "High").sum())),
                Medium=("band", lambda s: int((s == "Medium").sum())),
                Flagged_Pct=("is_flagged", lambda s: round(100.0 * float(s.mean()), 1)),
            )
            .reset_index()
            .sort_values("Total", ascending=False)
        )
        st.dataframe(type_summary, use_container_width=True, hide_index=True)

st.markdown(
    '<div class="al-disclaimer" style="margin-top:0.85rem;">'
    "<strong>Synthetic Prototype Notice:</strong> All accounts, transfers, device IDs, and rupee figures "
    "are synthetic estimates. Risk flags are investigative leads for human compliance officers, never proof of guilt."
    "</div>",
    unsafe_allow_html=True,
)
