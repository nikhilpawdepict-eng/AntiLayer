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


def setup_page(title: str, icon: str | None = None, collapse_sidebar: bool = True) -> None:
    """Configure wide layout, inject Option-2 GovTech 3D CSS, and render top portal bar."""
    st.set_page_config(
        page_title=f"{title} | AntiLayer",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="collapsed" if collapse_sidebar else "expanded",
    )
    st.markdown(
        """
        <style>
        /* Keep Streamlit top bar subtle & give clean top breathing room */
        [data-testid="stHeader"] {
            background: rgba(241, 245, 249, 0.78);
            backdrop-filter: blur(8px);
        }
        [data-testid="stDecoration"] {
            display: none;
        }
        .block-container {
            padding-top: 3.1rem !important;
            padding-bottom: 2.2rem;
            max-width: 1440px;
        }
        /* Dark Navy Sidebar (when opened) with high-contrast inputs */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #091526 0%, #0F2342 100%);
            border-right: 1px solid #1E3A5F;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #E2E8F0 !important;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a span {
            color: #CBD5E1 !important;
            font-weight: 500;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
            background: rgba(255, 255, 255, 0.12);
            border-left: 3px solid #F59E0B;
            border-radius: 6px;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] span {
            color: #FFFFFF !important;
            font-weight: 700;
        }
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] [data-baseweb="input"] input {
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
            background-color: #FFFFFF !important;
            font-weight: 500;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] span {
            color: #0F172A !important;
        }
        [data-testid="stSidebar"] [data-baseweb="tag"] {
            background-color: #0F4C81 !important;
        }
        [data-testid="stSidebar"] [data-baseweb="tag"] span {
            color: #FFFFFF !important;
        }

        /* Option 2 GovTech Top Navbar */
        .al-portal-bar {
            background: linear-gradient(115deg, #0B192C 0%, #102A43 55%, #0F4C81 100%);
            color: #FFFFFF;
            border-radius: 14px;
            padding: 0.85rem 1.35rem;
            border-bottom: 3px solid #F59E0B;
            margin-bottom: 0.65rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            box-shadow: 0 12px 26px -6px rgba(11, 25, 44, 0.24), 0 4px 10px -2px rgba(11, 25, 44, 0.10);
        }
        .al-gov-left {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }
        .al-crest {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(252, 211, 77, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .al-gov-kicker {
            font-size: 0.66rem;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            color: #FCD34D;
        }
        .al-gov-title {
            font-size: 1.05rem;
            font-weight: 800;
            letter-spacing: 0.01em;
            color: #FFFFFF;
            line-height: 1.2;
        }
        .al-gov-sub {
            font-size: 0.77rem;
            color: #CBD5E1;
            margin-top: 0.1rem;
        }
        .al-gov-right {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            flex-wrap: wrap;
        }
        .al-gov-pill {
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(110, 231, 183, 0.45);
            color: #D1FAE5;
            font-size: 0.70rem;
            font-weight: 700;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            letter-spacing: 0.05em;
        }
        .al-gov-unit {
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.20);
            color: #F8FAFC;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
        }

        /* Top Navigation Links Row */
        [data-testid="stPageLink-NavLink"] {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.42rem 0.85rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            transition: all 0.15s ease;
        }
        [data-testid="stPageLink-NavLink"]:hover {
            border-color: #0F4C81;
            transform: translateY(-1px);
            box-shadow: 0 6px 12px rgba(15, 23, 42, 0.08);
        }

        .al-brand {
            padding: 0.25rem 0 0.85rem 0;
            border-bottom: 1px solid #1E3A5F;
            margin-bottom: 1rem;
        }
        .al-brand-kicker {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #FBBF24 !important;
            margin-bottom: 0.2rem;
        }
        .al-brand-title {
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF !important;
            margin: 0;
        }
        .al-brand-tag {
            font-size: 0.79rem;
            color: #94A3B8 !important;
            margin-top: 0.25rem;
            line-height: 1.35;
        }

        /* Option 2 Icon-Badge 3D Floating KPI Cards */
        .al-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.9rem 1.05rem;
            display: flex;
            align-items: center;
            gap: 0.85rem;
            box-shadow: 0 10px 24px -6px rgba(15, 23, 42, 0.08), 0 2px 6px -1px rgba(15, 23, 42, 0.04);
            transition: transform 0.16s ease, box-shadow 0.16s ease;
        }
        .al-kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 28px -6px rgba(15, 23, 42, 0.13);
        }
        .al-kpi-icon {
            width: 44px;
            height: 44px;
            border-radius: 11px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .al-kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .al-kpi-value {
            font-size: 1.48rem;
            font-weight: 800;
            color: #0B192C;
            line-height: 1.15;
            margin-top: 0.1rem;
        }
        .al-kpi-sub {
            font-size: 0.73rem;
            color: #64748B;
            margin-top: 0.12rem;
        }

        /* Suspect Profile & Panel Cards */
        .al-suspect-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        }
        .al-suspect-card.active {
            border-color: #0F4C81;
            border-left: 4px solid #DC2626;
            background: #F8FAFC;
            box-shadow: 0 8px 18px rgba(15, 76, 129, 0.10);
        }
        .al-suspect-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.25rem;
        }
        .al-suspect-id {
            font-weight: 800;
            font-size: 0.92rem;
            color: #0B192C;
        }
        .al-suspect-score {
            font-weight: 800;
            font-size: 0.85rem;
        }
        .al-suspect-meta {
            font-size: 0.75rem;
            color: #475569;
            line-height: 1.35;
        }
        .al-tag-chip {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 700;
            margin: 0.15rem 0.2rem 0.15rem 0;
        }
        .al-badge {
            display: inline-block;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            border: 1px solid rgba(15, 23, 42, 0.10);
        }
        .al-verdict-box {
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            border: 1px solid #CBD5E1;
            background: #FFFFFF;
            box-shadow: 0 10px 24px -6px rgba(15, 23, 42, 0.09);
            margin-top: 0.35rem;
        }
        .al-disclaimer {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0F4C81;
            padding: 0.55rem 0.95rem;
            border-radius: 10px;
            font-size: 0.81rem;
            color: #334155;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.9rem;
        }

        /* Prominent Action Center Button Styles */
        .st-key-act_freeze_btn button {
            background: linear-gradient(135deg, #DC2626 0%, #B91C1C 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            box-shadow: 0 6px 16px rgba(220, 38, 38, 0.26) !important;
        }
        .st-key-act_device_btn button {
            background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%) !important;
            color: #0B192C !important;
            border: none !important;
            box-shadow: 0 6px 16px rgba(245, 158, 11, 0.24) !important;
        }
        .st-key-act_str_btn button {
            background: linear-gradient(135deg, #0F4C81 0%, #0B2545 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            box-shadow: 0 6px 16px rgba(15, 76, 129, 0.24) !important;
        }

        [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #E2E8F0;
            padding: 0.3rem;
            border-radius: 10px;
        }
        [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.42rem 0.95rem;
            font-weight: 600;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background: #FFFFFF;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-1px);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
            background: #FFFFFF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="al-portal-bar">
            <div class="al-gov-left">
                <div class="al-crest">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FCD34D" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
                        <path d="M9 12l2 2 4-4"></path>
                    </svg>
                </div>
                <div>
                    <div class="al-gov-kicker">National Cyber-Financial Investigation Portal</div>
                    <div class="al-gov-title">AntiLayer — Money-Mule &amp; Layered Network Intelligence</div>
                    <div class="al-gov-sub">Graph Pattern Detectors · Inductive ML Scoring · Peer-Protected Compliance Review</div>
                </div>
            </div>
            <div class="al-gov-right">
                <span class="al-gov-pill">SECURE PROTOTYPE · ADVISORY LEADS</span>
                <span class="al-gov-unit">DMFT884 · AML UNIT</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav1, nav2, nav3, nav4, _nav5 = st.columns([1.1, 1.15, 1.25, 1.2, 1.3])
    nav1.page_link("Home.py", label="Command Cockpit", use_container_width=True)
    nav2.page_link("pages/1_Trace_and_Replay.py", label="Trace & 3D Replay", use_container_width=True)
    nav3.page_link("pages/2_Investigate_and_Freeze.py", label="Investigate & Freeze", use_container_width=True)
    nav4.page_link("pages/3_Model_and_Validation.py", label="Model & Validation", use_container_width=True)

    with st.sidebar:
        st.markdown(
            """
            <div class="al-brand">
                <div class="al-brand-kicker">AML Intelligence Console</div>
                <div class="al-brand-title">AntiLayer</div>
                <div class="al-brand-tag">Trace the trail. Rank the freeze. Protect legitimate users.</div>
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


def kpi_card(
    label: str,
    value: str,
    sub: str = "",
    tone: str = "navy",
) -> str:
    """Render HTML for an Option-2 icon-badge 3D KPI card."""
    palettes = {
        "red": ("#FEE2E2", "#DC2626", '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line>'),
        "navy": ("#DBEAFE", "#0F4C81", '<circle cx="12" cy="12" r="9"></circle><path d="M9 8h6M9 12h6M9 8c2 0 3.5 1 3.5 2.5S11 13 9 13l4.5 4"></path>'),
        "amber": ("#FEF3C7", "#D97706", '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path><circle cx="9" cy="7" r="4"></circle><path d="M23 21v-2a4 4 0 0 0-3-3.87"></path><path d="M16 3.13a4 4 0 0 1 0 7.75"></path>'),
        "slate": ("#E2E8F0", "#1E293B", '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line>'),
    }
    bg_hex, fg_hex, svg_paths = palettes.get(tone, palettes["navy"])
    sub_html = f'<div class="al-kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="al-kpi-card">'
        f'<div class="al-kpi-icon" style="background:{bg_hex};">'
        f'<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="{fg_hex}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">{svg_paths}</svg>'
        f"</div>"
        f"<div>"
        f'<div class="al-kpi-label">{label}</div>'
        f'<div class="al-kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div></div>"
    )


def suspect_card_html(
    account_id: str,
    score: int,
    band: str,
    acc_type: str,
    bank: str,
    device_id: str,
    case_id: str,
    summary: str,
    active: bool = False,
) -> str:
    """Render an Option-2 suspect profile card for the left cockpit panel."""
    sc_color = BAND_COLORS.get(band, "#334155")
    cls = "al-suspect-card active" if active else "al-suspect-card"
    dev_txt = device_id or "Unique"
    case_txt = case_id or "Isolated Lead"
    return (
        f'<div class="{cls}">'
        f'<div class="al-suspect-top">'
        f'<span class="al-suspect-id">{account_id} · {acc_type}</span>'
        f'<span class="al-suspect-score" style="color:{sc_color};">{score}/100 ({band})</span>'
        f"</div>"
        f'<div class="al-suspect-meta">'
        f"<strong>Bank:</strong> {bank or 'UPI'} · <strong>Device:</strong> {dev_txt} · <strong>Case:</strong> {case_txt}<br>"
        f"{summary[:130]}{'...' if len(summary) > 130 else ''}"
        f"</div></div>"
    )


def clear_all_caches() -> None:
    """Clear Streamlit data and graph caches after custom CSV upload or live injection."""
    st.cache_data.clear()
    st.cache_resource.clear()


def check_outputs_ready() -> bool:
    """Verify ``outputs/scores.csv`` and ML signals exist; bootstrap on a fresh clone."""
    scores_path = config.OUTPUTS_DIR / "scores.csv"
    signals_path = config.OUTPUTS_DIR / "signals.csv"
    if scores_path.exists() and signals_path.exists():
        with signals_path.open("r", encoding="utf-8") as fh:
            header = fh.readline()
        if "ml_prob" in header and "device_footprint" in header:
            return True

    from src.datagen.generate import generate_dataset
    from src.pipeline import run_pipeline

    progress = st.progress(0, text="Updating AntiLayer dataset & Hybrid ML outputs...")
    try:
        if not (config.DATA_DIR / "transactions.csv").exists():
            generate_dataset(seed=config.SEED, out_dir=config.DATA_DIR)
        progress.progress(45, text="Running detection, ML scoring, and evaluation pipeline...")
        run_pipeline(data_dir=config.DATA_DIR, outputs_dir=config.OUTPUTS_DIR)
        clear_all_caches()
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
def load_devices() -> pd.DataFrame:
    """Load ``data/devices.csv``."""
    path = config.DATA_DIR / "devices.csv"
    if not path.exists():
        return pd.DataFrame(columns=["account_id", "device_id", "ip_subnet", "device_os"])
    return pd.read_csv(path)


def build_enriched_accounts_view(
    scores_df: pd.DataFrame,
    accounts_df: pd.DataFrame,
    devices_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge ``account_type``, ``bank``, ``city``, ``kyc_tier``, and ``device_id`` into scores."""
    out = scores_df.copy()
    if not accounts_df.empty:
        cols = [c for c in ["account_id", "account_type", "bank", "city", "kyc_tier"] if c in accounts_df.columns]
        out = out.merge(accounts_df[cols], on="account_id", how="left")
    if devices_df is not None and not devices_df.empty:
        dcols = [c for c in ["account_id", "device_id", "ip_subnet"] if c in devices_df.columns]
        out = out.merge(devices_df[dcols], on="account_id", how="left")
    for col in ("account_type", "bank", "city", "kyc_tier", "device_id", "ip_subnet"):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("")
    return out


def format_str_brief(
    account_id: str,
    score_row: pd.Series | dict[str, Any],
    acc_meta: pd.Series | dict[str, Any],
    dev_meta: dict[str, Any] | None,
    detections: list[Detection],
) -> str:
    """Generate a plain-text Suspicious Transaction Report (STR) investigation brief."""
    lines = [
        "ANTILAYER — SUSPICIOUS TRANSACTION INVESTIGATION BRIEF (SYNTHETIC PROTOTYPE)",
        "=" * 74,
        "DISCLAIMER: Synthetic UPI-style data only. Flags are investigative leads, not proof of guilt.",
        "",
        f"Subject Account : {account_id}",
        f"Account Type    : {acc_meta.get('account_type', 'unknown')} (KYC: {acc_meta.get('kyc_tier', 'unknown')})",
        f"Bank / City     : {acc_meta.get('bank', '')} / {acc_meta.get('city', '')}",
        f"Created Date    : {acc_meta.get('created_date', '')}",
        f"Device / Subnet : {(dev_meta or {}).get('device_id', 'N/A')} / {(dev_meta or {}).get('ip_subnet', 'N/A')}",
        "",
        f"Risk Score      : {int(score_row.get('risk_score', 0))}/100 ({score_row.get('band', 'Low')})",
        f"Primary Case ID : {score_row.get('case_id') or 'None'}",
        f"Stoppable (est.): INR {float(score_row.get('stoppable_value', 0.0)):,.2f}",
        f"Freeze Priority : INR {float(score_row.get('freeze_priority', 0.0)):,.2f}",
        f"Top Signals     : {score_row.get('top_signals', '')}",
        "",
        "WHY SUSPICIOUS:",
        f"  {score_row.get('explanation_suspicious', '')}",
        "",
        "INNOCENT-EXPLANATION CHECK:",
        f"  {score_row.get('explanation_innocent', '')}",
        "",
        "LINKED PATTERN DETECTIONS:",
    ]
    my_dets = [d for d in detections if account_id in d.accounts]
    if not my_dets:
        lines.append("  - None directly attached (flagged via peer/ML/propagation signals).")
    else:
        for d in my_dets:
            lines.append(
                f"  - [{d.detector}] {d.group_id} | strength={d.strength:.2f} | members={len(d.accounts)} | txns={len(d.txn_ids)}"
            )
    return "\n".join(lines)


def render_3d_network_html(
    nodes_data: list[dict[str, Any]],
    edges_data: list[dict[str, Any]],
    height: int = 460,
    title: str = "3D Transaction Network Spotlight",
    theme: str = "light",
) -> str:
    """Build an offline-safe interactive 3D rotating network canvas matching Option 2 GovTech."""
    is_light = theme == "light"
    bg_css = (
        "radial-gradient(circle at 50% 50%, #F8FAFC 0%, #EEF2F7 65%, #E2E8F0 100%)"
        if is_light
        else "radial-gradient(circle at 30% 25%, #102A43 0%, #091526 100%)"
    )
    hud_color = "#0F172A" if is_light else "#E2E8F0"
    pill_bg = "rgba(255, 255, 255, 0.88)" if is_light else "rgba(15, 23, 42, 0.72)"
    pill_border = "rgba(203, 213, 225, 0.95)" if is_light else "rgba(148, 163, 184, 0.25)"
    label_color = "#0B192C" if is_light else "#E2E8F0"
    ring_stroke = "rgba(15, 76, 129, 0.08)" if is_light else "rgba(56, 189, 248, 0.12)"
    payload = json.dumps({"nodes": nodes_data, "edges": edges_data, "title": title, "isLight": is_light})
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        html, body {{
          margin: 0; padding: 0; width: 100%; height: 100%;
          overflow: hidden; background: {bg_css};
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          border-radius: 14px;
        }}
        #wrap {{
          position: relative; width: 100%; height: {height}px;
          border: 1px solid #CBD5E1; border-radius: 14px; box-sizing: border-box;
        }}
        canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
        canvas:active {{ cursor: grabbing; }}
        #hud {{
          position: absolute; top: 10px; left: 12px; right: 12px;
          display: flex; justify-content: space-between; align-items: center;
          pointer-events: none; color: {hud_color}; font-size: 11.5px;
        }}
        .pill {{
          background: {pill_bg}; border: 1px solid {pill_border};
          padding: 4px 10px; border-radius: 999px;
          box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
        }}
        #tooltip {{
          position: absolute; display: none; pointer-events: none;
          background: rgba(11, 25, 44, 0.95); color: #F8FAFC;
          border: 1px solid rgba(245, 158, 11, 0.65); border-radius: 9px;
          padding: 7px 10px; font-size: 11.5px; line-height: 1.45;
          box-shadow: 0 10px 24px rgba(15, 23, 42, 0.25);
        }}
      </style>
    </head>
    <body>
      <div id="wrap">
        <canvas id="c"></canvas>
        <div id="hud">
          <div class="pill"><strong>{title}</strong></div>
          <div class="pill">Drag to rotate 3D · Scroll to zoom · Hover node</div>
        </div>
        <div id="tooltip"></div>
      </div>
      <script>
        const DATA = {payload};
        const canvas = document.getElementById("c");
        const ctx = canvas.getContext("2d");
        const tip = document.getElementById("tooltip");

        let W = canvas.clientWidth, H = canvas.clientHeight;
        function resize() {{
          const dpr = window.devicePixelRatio || 1;
          W = canvas.clientWidth; H = canvas.clientHeight;
          canvas.width = W * dpr; canvas.height = H * dpr;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        resize();
        window.addEventListener("resize", resize);

        const nodes = DATA.nodes.map((n, i) => {{
          const phi = Math.acos(1 - 2 * (i + 0.5) / Math.max(1, DATA.nodes.length));
          const theta = Math.PI * (1 + Math.sqrt(5)) * i;
          const r = 132;
          return {{
            ...n,
            x: (n.x !== undefined ? n.x * 135 : r * Math.sin(phi) * Math.cos(theta)),
            y: (n.y !== undefined ? n.y * 135 : r * Math.sin(phi) * Math.sin(theta)),
            z: (n.z !== undefined ? n.z * 135 : r * Math.cos(phi)),
          }};
        }});

        let rotY = 0.45, rotX = 0.30, zoom = 1.0, autoSpin = true;
        let dragging = false, lastX = 0, lastY = 0, mouseX = -999, mouseY = -999;

        canvas.addEventListener("mousedown", e => {{ dragging = true; autoSpin = false; lastX = e.clientX; lastY = e.clientY; }});
        window.addEventListener("mouseup", () => {{ dragging = false; }});
        window.addEventListener("mousemove", e => {{
          const rect = canvas.getBoundingClientRect();
          mouseX = e.clientX - rect.left; mouseY = e.clientY - rect.top;
          if (!dragging) return;
          rotY += (e.clientX - lastX) * 0.008;
          rotX += (e.clientY - lastY) * 0.008;
          lastX = e.clientX; lastY = e.clientY;
        }});
        canvas.addEventListener("wheel", e => {{
          e.preventDefault();
          zoom = Math.max(0.45, Math.min(2.4, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
        }}, {{ passive: false }});

        function project(p) {{
          const cy = Math.cos(rotY), sy = Math.sin(rotY);
          const cx = Math.cos(rotX), sx = Math.sin(rotX);
          const x1 = p.x * cy - p.z * sy;
          const z1 = p.z * cy + p.x * sy;
          const y2 = p.y * cx - z1 * sx;
          const z2 = z1 * cx + p.y * sx;
          const fov = 470 * zoom;
          const scale = fov / (fov + z2 + 225);
          return {{ sx: W / 2 + x1 * scale, sy: H / 2 + y2 * scale, z: z2, scale }};
        }}

        function fmtInr(v) {{
          if (v >= 100000) return "₹" + (v / 100000).toFixed(1) + "L";
          if (v >= 1000) return "₹" + (v / 1000).toFixed(1) + "K";
          return "₹" + Math.round(v);
        }}

        let tick = 0;
        function draw() {{
          tick += 0.015;
          if (autoSpin) rotY += 0.0032;
          ctx.clearRect(0, 0, W, H);

          // Option 2 subtle orbital depth rings
          [115, 175, 235].forEach((rad, ri) => {{
            ctx.beginPath();
            ctx.ellipse(W / 2, H / 2 + 8, rad * zoom, rad * 0.52 * zoom, 0, 0, Math.PI * 2);
            ctx.strokeStyle = "{ring_stroke}";
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }});

          const proj = {{}};
          nodes.forEach(n => proj[n.id] = project(n));

          // Edges with arrowheads + animated rupee flow pulses + edge badges (for compact graphs)
          const showPills = DATA.edges.length <= 24;
          DATA.edges.forEach((e, idx) => {{
            const a = proj[e.src], b = proj[e.dst];
            if (!a || !b) return;
            const edgeCol = DATA.isLight ? "rgba(220, 38, 38, 0.42)" : "rgba(148, 163, 184, 0.40)";
            ctx.beginPath();
            ctx.moveTo(a.sx, a.sy);
            ctx.lineTo(b.sx, b.sy);
            ctx.strokeStyle = edgeCol;
            ctx.lineWidth = Math.max(1.2, Math.min(3.5, (e.amount || 5000) / 30000));
            ctx.stroke();

            // Directional arrowhead near midpoint->target
            const ang = Math.atan2(b.sy - a.sy, b.sx - a.sx);
            const tipX = a.sx + (b.sx - a.sx) * 0.72;
            const tipY = a.sy + (b.sy - a.sy) * 0.72;
            ctx.beginPath();
            ctx.moveTo(tipX, tipY);
            ctx.lineTo(tipX - 7 * Math.cos(ang - 0.42), tipY - 7 * Math.sin(ang - 0.42));
            ctx.lineTo(tipX - 7 * Math.cos(ang + 0.42), tipY - 7 * Math.sin(ang + 0.42));
            ctx.closePath();
            ctx.fillStyle = DATA.isLight ? "#DC2626" : "#F59E0B";
            ctx.fill();

            // Animated flow pulse dot
            const t = (tick * 0.72 + idx * 0.19) % 1;
            const px = a.sx + (b.sx - a.sx) * t;
            const py = a.sy + (b.sy - a.sy) * t;
            ctx.beginPath();
            ctx.arc(px, py, 2.8, 0, Math.PI * 2);
            ctx.fillStyle = DATA.isLight ? "#D97706" : "#38BDF8";
            ctx.fill();

            if (showPills && e.amount > 0) {{
              const mx = (a.sx + b.sx) / 2, my = (a.sy + b.sy) / 2;
              const txt = fmtInr(e.amount);
              ctx.font = "bold 9.5px sans-serif";
              const tw = ctx.measureText(txt).width + 10;
              ctx.fillStyle = DATA.isLight ? "rgba(220, 38, 38, 0.90)" : "rgba(15, 76, 129, 0.88)";
              ctx.beginPath();
              ctx.roundRect(mx - tw / 2, my - 9, tw, 17, 6);
              ctx.fill();
              ctx.fillStyle = "#FFFFFF";
              ctx.fillText(txt, mx - tw / 2 + 5, my + 3);
            }}
          }});

          // Painter's algorithm sort by depth z
          const sorted = [...nodes].sort((u, v) => proj[v.id].z - proj[u.id].z);
          let hovered = null;

          sorted.forEach(n => {{
            const p = proj[n.id];
            const rad = Math.max(7, (9 + (n.score || 10) * 0.12) * p.scale);
            const dist = Math.hypot(mouseX - p.sx, mouseY - p.sy);
            if (dist <= rad + 6) hovered = {{ n, p }};

            // 3D sphere gradient + shadow
            if (DATA.isLight) {{
              ctx.beginPath();
              ctx.ellipse(p.sx, p.sy + rad * 0.95, rad * 0.85, rad * 0.28, 0, 0, Math.PI * 2);
              ctx.fillStyle = "rgba(15, 23, 42, 0.14)";
              ctx.fill();
            }}
            const grad = ctx.createRadialGradient(p.sx - rad * 0.32, p.sy - rad * 0.32, rad * 0.15, p.sx, p.sy, rad);
            grad.addColorStop(0, "#FFFFFF");
            grad.addColorStop(0.35, n.color || "#0F4C81");
            grad.addColorStop(1, DATA.isLight ? "#0F172A" : "#091526");
            ctx.beginPath();
            ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
            ctx.fillStyle = grad;
            ctx.fill();
            ctx.strokeStyle = DATA.isLight ? "#FFFFFF" : "rgba(255,255,255,0.45)";
            ctx.lineWidth = 1.6;
            ctx.stroke();

            if (p.scale > 0.65 || (n.score || 0) >= 50 || nodes.length <= 15) {{
              ctx.fillStyle = "{label_color}";
              ctx.font = "bold 10.5px sans-serif";
              ctx.fillText(n.id, p.sx + rad + 5, p.sy + 3);
            }}
          }});

          if (hovered) {{
            tip.style.display = "block";
            tip.style.left = Math.min(W - 200, hovered.p.sx + 14) + "px";
            tip.style.top = Math.max(44, hovered.p.sy - 30) + "px";
            tip.innerHTML = `<strong>${{hovered.n.id}}</strong> (${{hovered.n.account_type || "individual"}})<br>Bank: ${{hovered.n.bank || "UPI"}} · Score: ${{hovered.n.score}}/100 (${{hovered.n.band}})<br>Case: ${{hovered.n.case_id || "None"}}`;
          }} else {{
            tip.style.display = "none";
          }}
          requestAnimationFrame(draw);
        }}
        draw();
      </script>
    </body>
    </html>
    """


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

    run_params = dict(params)
    run_params.setdefault("devices_path", config.DATA_DIR / "devices.csv")
    detections = run_all_detectors(G_multi, G_agg, accounts_df, txns_df, run_params)
    scores_df, signals_df, peer_df = score_accounts(
        G_agg=G_agg,
        accounts_df=accounts_df,
        txns_df=txns_df,
        detections=detections,
        weights=weights,
        params=run_params,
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
            signals_df=signals_df,
        )

    return {
        "scores_df": scores_df,
        "signals_df": signals_df,
        "peer_df": peer_df,
        "cases_df": cases_df,
        "detections": detections,
        "metrics": metrics,
    }

