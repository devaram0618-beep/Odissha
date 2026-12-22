"""TriageGrid Streamlit Dashboard — Home & Ranking Screen (Section 13.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_client import api_get

st.set_page_config(page_title="TriageGrid — DT Predictive Maintenance", layout="wide")

st.title("TriageGrid: Risk-Ranked Sensing for Distribution Transformers")
st.caption("Local-only decision support | Priority Tiers: P1 (Critical), P2 (Elevated), P3 (Normal)")

ok_health, health_data = api_get("/health")
if not ok_health:
    st.error(f"Backend offline — {health_data}. Start FastAPI (`uvicorn app.main:app --app-dir backend`).")
    st.stop()

ok_rank, rank_data = api_get("/ranking", params={"limit": 500})
if not ok_rank:
    st.info("No ranking run imported yet. Import a ranking file via `/api/v1/ranking/import` once ML ranking is generated.")
    st.stop()

rows = rank_data.get("rows", [])
if not rows:
    st.warning("Ranking run is empty.")
    st.stop()

df = pd.DataFrame(rows)
if any(df.get("stand_in", pd.Series(dtype=bool)).fillna(False)):
    st.warning("BENCH STAND-IN ACTIVE: One or more masked DT IDs are bound to a bench transformer node for demonstration.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Ranked DTs", len(df))
col2.metric("P1 (Red — Immediate)", int((df["tier"] == "P1").sum()))
col3.metric("P2 (Amber — Inspect)", int((df["tier"] == "P2").sum()))
col4.metric("P3 (Neutral — Normal)", int((df["tier"] == "P3").sum()))

tier_filter = st.multiselect("Filter by Priority Tier", ["P1", "P2", "P3"], default=["P1", "P2", "P3"])
search_id = st.text_input("Search DT ID", "")

filtered = df[df["tier"].isin(tier_filter)]
if search_id.strip():
    filtered = filtered[filtered["dt_id"].str.contains(search_id.strip(), case=False, na=False)]

display_df = filtered[["rank", "dt_id", "tier", "risk_percentile", "risk_score", "node_level", "confidence_flag", "reasons"]].copy()
display_df["reasons"] = display_df["reasons"].apply(lambda r: "; ".join(r) if isinstance(r, list) else str(r))

st.dataframe(display_df, width="stretch", hide_index=True)
