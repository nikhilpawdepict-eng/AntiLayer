"""Page 2: Suspicious Accounts Directory (Spec Section 9)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st

from app.ui_helpers import (
    apply_score_filters,
    check_outputs_ready,
    format_inr,
    load_scores,
    load_transactions,
    render_sidebar_filters,
    setup_page,
)

setup_page("Suspicious Accounts", icon="📋")
st.title("2. Suspicious Accounts")
st.caption(
    "Sortable, searchable account risk register with both-sides explanations and CSV export. "
    "Synthetic data only; rupee values are flow-based estimates and flags are investigative leads."
)

if not check_outputs_ready():
    st.stop()

scores_df = load_scores()
txns_df = load_transactions()
filters = render_sidebar_filters(scores_df, txns_df)
filtered = apply_score_filters(scores_df, filters)

c1, c2, c3 = st.columns([2, 1, 1])
search = c1.text_input("Search account ID, case ID, or signal", placeholder="e.g. ACC00193, HUB_01, cycle")
sort_col = c2.selectbox("Sort by", ["risk_score", "freeze_priority", "stoppable_value", "account_id"])
sort_asc = c3.checkbox("Ascending", value=False)

if search.strip():
    q = search.strip().lower()
    mask = (
        filtered["account_id"].str.lower().str.contains(q, na=False)
        | filtered["case_id"].str.lower().str.contains(q, na=False)
        | filtered["top_signals"].str.lower().str.contains(q, na=False)
        | filtered["explanation"].str.lower().str.contains(q, na=False)
    )
    filtered = filtered[mask]

filtered = filtered.sort_values(sort_col, ascending=sort_asc).reset_index(drop=True)

st.markdown(f"**{len(filtered)}** accounts matching filters.")
if filtered.empty:
    st.info("No accounts match your search/filter criteria.")
    st.stop()

display = filtered[
    [
        "account_id",
        "risk_score",
        "band",
        "case_id",
        "stoppable_value",
        "freeze_priority",
        "top_signals",
        "explanation_suspicious",
        "explanation_innocent",
    ]
].copy()
display["stoppable_value"] = display["stoppable_value"].map(format_inr)
display["freeze_priority"] = display["freeze_priority"].map(format_inr)
display = display.rename(
    columns={
        "stoppable_value": "stoppable_value (est.)",
        "freeze_priority": "freeze_priority (est.)",
    }
)

st.dataframe(display, width="stretch", hide_index=True, height=480)

st.download_button(
    label="Download filtered scores CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="antilayer_suspicious_accounts.csv",
    mime="text/csv",
)

