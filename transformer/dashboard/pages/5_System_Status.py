"""Screen 5: System Status (Section 13.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get

st.set_page_config(page_title="System Status — TriageGrid", layout="wide")
st.title("System Status")

ok_h, health = api_get("/health")
ok_n, nodes_data = api_get("/nodes")

c1, c2 = st.columns(2)
c1.metric("Backend API", "ONLINE" if ok_h else "OFFLINE")
c2.metric("Database", "OK" if (ok_h and health.get("db_ok")) else "UNAVAILABLE")

if ok_n:
    st.subheader("Registered Edge Nodes")
    nodes = nodes_data.get("nodes", [])
    if nodes:
        st.dataframe(nodes, width="stretch", hide_index=True)
    else:
        st.info("No edge nodes registered.")
