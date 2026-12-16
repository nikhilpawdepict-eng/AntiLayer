"""Shared Streamlit UI helpers, cached data loaders, and styling (Spec Section 9).

Provides:
- Page setup, custom CSS theme, and branded sidebar with global filters.
- Cached loaders for ``outputs/`` and ``data/`` artifacts.
- Consistent band colours (Low=green, Medium=amber, High=red) and INR formatters.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure repo root is on sys.path regardless of how Streamlit launches pages
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from src.detectors.base import Detection, run_all_detectors  # noqa: E402
from src.evaluate import evaluate_predictions  # noqa: E402
from src.freeze import compute_freeze_metrics  # noqa: E402
from src.graph_build import build_graphs, load_graph_cache  # noqa: E402
from src.scoring import score_accounts  # noqa: E402

BAND_COLORS: dict[str, str] = config.BAND_COLORS
BAND_BG: dict[str, str] = {
    "Low": "#DCFCE7",
    "Medium": "#FEF3C7",
    "High": "#FEE2E2",
}


def setup_page(title: str, icon: str = "🛡️") -> None:
    """Configure wide layout, inject polished CSS, and render branded sidebar."""
    st.set_page_config(
        page_title=f"{title} | AntiLayer",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] [data-baseweb="input"] *,
        [data-testid="stSidebar"] [data-baseweb="select"] span {
            color: #0F172A !important;
        }
        [data-testid="stSidebar"] [data-baseweb="tag"] span {
            color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] .stSelectbox label,
        [data-testid="stSidebar"] .stMultiSelect label,
        [data-testid="stSidebar"] .stSlider label {
            color: #CBD5E1 !important;
            font-weight: 500;
        }
        .al-brand {
            padding: 0.4rem 0 0.8rem 0;
            border-bottom: 1px solid #334155;
            margin-bottom: 1rem;
        }
        .al-brand-title {
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF !important;
            margin: 0;
        }
        .al-brand-tag {
            font-size: 0.82rem;
            color: #94A3B8 !important;
            margin-top: 0.25rem;
            line-height: 1.3;
        }
        .al-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .al-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .al-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.15rem;
        }
        .al-kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.15rem;
        }
        .al-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.78rem;
        }
        .al-disclaimer {
            background: #EFF6FF;
            border-left: 4px solid #0F4C81;
            padding: 0.65rem 0.9rem;
            border-radius: 6px;
            font-size: 0.85rem;
            color: #1E3A8A;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            """
            <div class="al-brand">
                <div class="al-brand-title">AntiLayer</div>
                <div class="al-brand-tag">Trace the trail. Rank the freeze. Stop synthetic mule flows.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar_filters(scores_df: pd.DataFrame, txns_df: pd.DataFrame) -> dict[str, Any]:
    """Render shared sidebar filters (band, min score, date range) and disclaimers."""
    with st.sidebar:
        st.markdown("### Investigation Filters")
        bands = st.multiselect(
            "Risk Band",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
            key="global_band_filter",
        )
        min_score = st.slider(
            "Minimum Risk Score",
            min_value=0,
            max_value=100,
            value=0,
            step=5,
            key="global_min_score",
        )

        date_range = None
        if not txns_df.empty:
            ts_series = pd.to_datetime(txns_df["ts"])
            min_d = ts_series.min().date()
            max_d = ts_series.max().date()
            date_range = st.date_input(
                "Transaction Window",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d,
                key="global_date_range",
            )

        st.divider()
        st.caption(
            "Synthetic UPI data only. Rupee figures are estimates; "
            "flags are investigative leads, not proof of guilt."
        )

    return {
        "bands": bands or ["High", "Medium", "Low"],
        "min_score": min_score,
        "date_range": date_range,
        "total_accounts": len(scores_df),
    }


def apply_score_filters(scores_df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    """Filter ``scores_df`` using sidebar band and min score selections."""
    if scores_df.empty:
        return scores_df
    mask = scores_df["band"].isin(filters["bands"]) & (
        scores_df["risk_score"] >= filters["min_score"]
    )
    return scores_df[mask].copy()


def format_inr(amount: float | int) -> str:
    """Format a numeric rupee estimate cleanly for display."""
    val = float(amount)
    if abs(val) >= 1_00_00_000:
        return f"₹{val / 1_00_00_000:,.2f} Cr"
    if abs(val) >= 1_00_000:
        return f"₹{val / 1_00_000:,.2f} L"
    return f"₹{val:,.0f}"


def band_badge_html(band: str) -> str:
    """Return an HTML pill badge coloured by risk band."""
    fg = BAND_COLORS.get(band, "#334155")
    bg = BAND_BG.get(band, "#E2E8F0")
    return f'<span class="al-badge" style="color:{fg};background:{bg};">{band}</span>'


def kpi_card(label: str, value: str, sub: str = "") -> str:
    """Render HTML for a clean dashboard KPI card."""
    sub_html = f'<div class="al-kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="al-kpi-card">'
        f'<div class="al-kpi-label">{label}</div>'
        f'<div class="al-kpi-value">{value}</div>'
        f"{sub_html}</div>"
    )


def check_outputs_ready() -> bool:
    """Verify ``outputs/scores.csv`` exists; on a fresh clone (e.g. Streamlit
    Community Cloud) generate data and run the pipeline automatically so the
    dashboard works with no manual steps."""
    if (config.OUTPUTS_DIR / "scores.csv").exists():
        return True

    from src.datagen.generate import generate_dataset
    from src.pipeline import run_pipeline

    progress = st.progress(0, text="Bootstrapping AntiLayer: generating synthetic data...")
    try:
        generate_dataset(seed=config.SEED, out_dir=config.DATA_DIR)
        progress.progress(45, text="Running detection, scoring and evaluation pipeline...")
        run_pipeline(data_dir=config.DATA_DIR, outputs_dir=config.OUTPUTS_DIR)
        progress.progress(100, text="Ready.")
        progress.empty()
        return True
    except Exception as exc:  # noqa: BLE001 - surface a friendly dashboard message
        progress.empty()
        st.error(
            f"First-run bootstrap failed: {exc}. Run manually:\n\n"
            "```bash\npython -m src.datagen.generate --seed 42 --out data/\n"
            "python -m src.pipeline\n```"
        )
        return False


@st.cache_data(show_spinner=False)
def load_scores() -> pd.DataFrame:
    """Load ``outputs/scores.csv``."""
    path = config.OUTPUTS_DIR / "scores.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, keep_default_na=False)
    return df


@st.cache_data(show_spinner=False)
def load_signals() -> pd.DataFrame:
    """Load ``outputs/signals.csv``."""
    path = config.OUTPUTS_DIR / "signals.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_peers() -> pd.DataFrame:
    """Load ``outputs/peers.csv``."""
    path = config.OUTPUTS_DIR / "peers.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_cases() -> pd.DataFrame:
    """Load ``outputs/cases.csv``."""
    path = config.OUTPUTS_DIR / "cases.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False)


@st.cache_data(show_spinner=False)
def load_accounts() -> pd.DataFrame:
    """Load ``data/accounts.csv``."""
    path = config.DATA_DIR / "accounts.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_transactions() -> pd.DataFrame:
    """Load ``data/transactions.csv``."""
    path = config.DATA_DIR / "transactions.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_detections() -> list[Detection]:
    """Load ``outputs/detections.json`` as ``Detection`` objects."""
    path = config.OUTPUTS_DIR / "detections.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Detection.from_dict(item) for item in raw]


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any]:
    """Load ``outputs/metrics.json``."""
    path = config.OUTPUTS_DIR / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_graphs():
    """Load cached graphs from ``outputs/graphs.pkl`` or build on demand."""
    cached = load_graph_cache(config.OUTPUTS_DIR / "graphs.pkl")
    if cached is not None:
        return cached
    accounts_df = load_accounts()
    txns_df = load_transactions()
    return build_graphs(accounts_df, txns_df)


def rerun_live_pipeline(
    params: dict[str, Any],
    weights: dict[str, float],
    band_cutoffs: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """Re-run detectors, scoring, freeze metrics, and optional evaluation live."""
    accounts_df = load_accounts()
    txns_df = load_transactions()
    if "ts_dt" not in txns_df.columns and not txns_df.empty:
        txns_df = txns_df.copy()
        txns_df["ts_dt"] = pd.to_datetime(txns_df["ts"])
    G_multi, G_agg, _G_und = load_graphs()

    detections = run_all_detectors(G_multi, G_agg, accounts_df, txns_df, params)
    scores_df, signals_df, peer_df = score_accounts(
        G_agg=G_agg,
        accounts_df=accounts_df,
        txns_df=txns_df,
        detections=detections,
        weights=weights,
        params=params,
        band_cutoffs=band_cutoffs,
    )
    scores_df, cases_df = compute_freeze_metrics(
        scores_df=scores_df,
        txns_df=txns_df,
        detections=detections,
        retention_window_hours=int(params.get("retention_window_hours", 24)),
    )

    metrics: dict[str, Any] = {}
    labels_file = config.DATA_DIR / "labels.csv"
    if labels_file.exists():
        flows_file = config.DATA_DIR / "fraud_flows.csv"
        metrics = evaluate_predictions(
            scores_df=scores_df,
            txns_df=txns_df,
            detections=detections,
            labels_path=labels_file,
            fraud_flows_path=flows_file if flows_file.exists() else None,
            include_ablation=False,
        )

    return {
        "scores_df": scores_df,
        "signals_df": signals_df,
        "peer_df": peer_df,
        "cases_df": cases_df,
        "detections": detections,
        "metrics": metrics,
    }

