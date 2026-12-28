"""Page 3: Model Validation, Benchmarks & Live Threshold Tuning Lab."""

from __future__ import annotations

import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from app.ui_helpers import (
    check_outputs_ready,
    format_inr,
    load_accounts,
    load_detections,
    load_metrics,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    rerun_live_pipeline,
    setup_page,
)
from src.evaluate import run_seed_robustness

setup_page("Model and Validation")
st.title("Model Benchmarks & Live Threshold Lab")
st.warning(
    "Synthetic data notice: evaluation metrics are computed on self-generated synthetic ground truth "
    "(isolated strictly to evaluation) and do not represent production bank accuracy."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
accounts_df = load_accounts()
base_detections = load_detections()
metrics = load_metrics()
render_sidebar_filters(scores_df, txns_df)

tab_eval, tab_tune = st.tabs(["Validation & AI Benchmarks", "Live Threshold Tuning"])

# ------------------------------------------------------------------
# Tab 1: Validation & Benchmarks
# ------------------------------------------------------------------
with tab_eval:
    if not metrics:
        st.info("No `outputs/metrics.json` found. Run `python -m src.pipeline` to generate evaluation artifacts.")
    else:
        med_m = metrics.get("account_level_med_plus", {})
        high_m = metrics.get("account_level_high", {})
        base_m = metrics.get("baseline", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("F1 (Medium+ Flagged)", f"{med_m.get('f1', 0.0):.3f}", f"P={med_m.get('precision', 0):.3f} · R={med_m.get('recall', 0):.3f}")
        c2.metric("F1 (High Confidence)", f"{high_m.get('f1', 0.0):.3f}", f"P={high_m.get('precision', 0):.3f} · R={high_m.get('recall', 0):.3f}")
        c3.metric("Group/Ring Recall (>=70%)", f"{metrics.get('ring_level_recall', 0.0):.0%}")
        c4.metric("Naive Baseline F1", f"{base_m.get('f1', 0.0):.3f}", f"P={base_m.get('precision', 0):.3f} · FP={base_m.get('fp', 0)}")

        # Hybrid AI / ML Classifier Benchmark
        ml_comp = metrics.get("ml_comparison", {})
        if ml_comp:
            st.subheader("AI / Hybrid ML Classifier Benchmark (Separate Training Seeds)")
            st.caption(
                f"Model: **{ml_comp.get('model_kind', 'RandomForestClassifier')}** · "
                f"Trained on isolated seeds `{ml_comp.get('train_seeds', [])}` ({ml_comp.get('train_rows', 0):,} rows) — zero evaluation leakage."
            )
            comp_rows = []
            for label, key in [
                ("Naive Threshold Baseline", None),
                ("Graph Rules Only (Med+)", "rules_only_med_plus"),
                ("Trained ML Model Only (p >= 0.50)", "ml_only_med_plus"),
                ("AntiLayer Hybrid: Rules + ML (Med+)", "hybrid_med_plus"),
                ("AntiLayer Hybrid: Rules + ML (High)", "hybrid_high"),
            ]:
                m_obj = base_m if key is None else ml_comp.get(key, {})
                if m_obj:
                    comp_rows.append(
                        {
                            "Approach": label,
                            "Precision": m_obj.get("precision", 0.0),
                            "Recall": m_obj.get("recall", 0.0),
                            "F1": m_obj.get("f1", 0.0),
                            "False Positives": m_obj.get("fp", 0),
                        }
                    )
            mc1, mc2 = st.columns([1.15, 1.0])
            with mc1:
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
            with mc2:
                feat_imp = ml_comp.get("feature_importances", [])
                if feat_imp:
                    fi_df = pd.DataFrame(feat_imp).sort_values("importance", ascending=True)
                    fig_fi = px.bar(
                        fi_df,
                        x="importance",
                        y="feature",
                        orientation="h",
                        color_discrete_sequence=["#D97706"],
                        labels={"importance": "Learned Importance", "feature": "Graph / Neighbourhood Feature"},
                        title="Top Learned ML Features",
                    )
                    fig_fi.update_layout(height=270, margin=dict(l=10, r=10, t=35, b=10))
                    st.plotly_chart(fig_fi, use_container_width=True)

        col_pat, col_hn = st.columns(2)
        with col_pat:
            st.subheader("Per-Pattern Recall")
            pat_rows = [{"pattern": k, **v} for k, v in metrics.get("per_pattern_recall", {}).items()]
            if pat_rows:
                st.dataframe(pd.DataFrame(pat_rows), use_container_width=True, hide_index=True)
        with col_hn:
            st.subheader("Hard-Negative False Positives")
            hn_rows = [{"hard_negative": k, **v} for k, v in metrics.get("hard_negative_fp", {}).items()]
            if hn_rows:
                st.dataframe(pd.DataFrame(hn_rows), use_container_width=True, hide_index=True)

        col_cm, col_ab = st.columns([0.9, 1.3])
        with col_cm:
            st.subheader("Confusion Matrix (Med+)")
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
            fig_cm.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_cm, use_container_width=True)
        with col_ab:
            st.subheader("Rule-Detector Ablation (High Confidence F1 Drop)")
            ablation = metrics.get("ablation", [])
            if ablation:
                ab_df = pd.DataFrame(ablation)
                sort_col = "f1_drop_high" if "f1_drop_high" in ab_df.columns else "f1_drop_med_plus"
                ab_df = ab_df.sort_values(sort_col, ascending=False)
                fig_ab = px.bar(
                    ab_df,
                    x="disabled_signal",
                    y=sort_col,
                    color_discrete_sequence=["#0B2545"],
                    labels={"disabled_signal": "Disabled Detector", sort_col: "F1 Drop When Removed"},
                )
                fig_ab.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_ab, use_container_width=True)

        st.subheader("3-Seed Robustness Check")
        rob = metrics.get("seed_robustness") or st.session_state.get("seed_robustness")
        if rob:
            r1, r2, r3 = st.columns(3)
            r1.metric("Mean F1 (Med+)", f"{rob['f1_med_plus_mean']:.4f}")
            r2.metric("F1 Range", f"{rob['f1_med_plus_min']:.4f} - {rob['f1_med_plus_max']:.4f}")
            r3.metric("Mean Ring Recall", f"{rob['ring_level_recall_mean']:.1%}")
            st.dataframe(pd.DataFrame(rob["per_seed"]), use_container_width=True, hide_index=True)
        else:
            if st.button("Run 3-seed robustness check"):
                with st.spinner("Running 3-seed generation, detection, and evaluation..."):
                    st.session_state["seed_robustness"] = run_seed_robustness()
                st.rerun()

# ------------------------------------------------------------------
# Tab 2: Live Threshold & Weight Tuning
# ------------------------------------------------------------------
with tab_tune:
    st.caption("Adjust detector thresholds, signal weights, and band cutoffs, then re-run detection and scoring live.")

    def _reset_sliders() -> None:
        st.session_state.pop("live_slider_result", None)
        for k in list(st.session_state.keys()):
            if str(k).startswith("tsl_"):
                st.session_state.pop(k, None)

    col_t, col_w = st.columns(2)
    with col_t:
        st.subheader("Detector Thresholds")
        cycle_win = st.slider("Cycle window (hours)", 6, 96, int(config.THRESHOLDS["cycle_window_hours"]), step=6, key="tsl_cycle_win")
        pass_ratio = st.slider("Pass-through ratio", 0.50, 1.00, float(config.THRESHOLDS["pass_ratio"]), step=0.05, key="tsl_pass_ratio")
        dwell_min = st.slider("Dwell window (minutes)", 15, 180, int(config.THRESHOLDS["dwell_minutes"]), step=15, key="tsl_dwell_min")
        fan_in_min = st.slider("Fan-in min unique senders", 3, 50, int(config.THRESHOLDS["fan_in_min"]), step=1, key="tsl_fan_in")
        hop_win = st.slider("Layering hop window (minutes)", 10, 180, int(config.THRESHOLDS["hop_window_minutes"]), step=10, key="tsl_hop_win")
        ret_win = st.slider("Retention window (hours)", 6, 72, int(config.THRESHOLDS["retention_window_hours"]), step=6, key="tsl_ret_win")

    with col_w:
        st.subheader("Scoring Weights & Cutoffs")
        custom_weights: dict[str, float] = {}
        for k, val in config.WEIGHTS.items():
            custom_weights[k] = st.slider(f"Weight: {k}", 0.0, 0.50, float(val), step=0.02, key=f"tsl_w_{k}")
        med_cut = st.slider("Medium cutoff", 20, 60, int(config.BAND_CUTOFFS["Medium"][0]), step=5, key="tsl_med_cut")
        high_cut = st.slider("High cutoff", 55, 95, int(config.BAND_CUTOFFS["High"][0]), step=5, key="tsl_high_cut")

    b1, b2, _b3 = st.columns([1.4, 1.4, 4.0])
    run_clicked = b1.button("Re-run Detection", type="primary")
    b2.button("Reset Defaults", on_click=_reset_sliders)

    if run_clicked:
        custom_params = dict(config.THRESHOLDS)
        custom_params.update(
            {
                "cycle_window_hours": cycle_win,
                "pass_ratio": pass_ratio,
                "dwell_minutes": dwell_min,
                "fan_in_min": fan_in_min,
                "hop_window_minutes": hop_win,
                "retention_window_hours": ret_win,
            }
        )
        safe_high = max(med_cut + 5, high_cut)
        custom_cutoffs = {"Low": (0, med_cut - 1), "Medium": (med_cut, safe_high - 1), "High": (safe_high, 100)}
        with st.spinner("Re-running detectors and hybrid scoring..."):
            t0 = time.perf_counter()
            res = rerun_live_pipeline(custom_params, custom_weights, custom_cutoffs)
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
        st.session_state["live_slider_result"] = res

    before_counts = scores_df["band"].value_counts().to_dict()
    live_res = st.session_state.get("live_slider_result")
    if live_res is not None:
        new_scores = live_res["scores_df"]
        after_counts = new_scores["band"].value_counts().to_dict()
        st.success(f"Completed in {live_res['elapsed_s']:.2f}s ({len(live_res['detections'])} detections).")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("High accounts", after_counts.get("High", 0), delta=after_counts.get("High", 0) - before_counts.get("High", 0))
        r2.metric("Medium accounts", after_counts.get("Medium", 0), delta=after_counts.get("Medium", 0) - before_counts.get("Medium", 0))
        r3.metric("Low accounts", after_counts.get("Low", 0), delta=after_counts.get("Low", 0) - before_counts.get("Low", 0))
        r4.metric("Stoppable (est.)", format_inr(float(new_scores["stoppable_value"].sum())))
