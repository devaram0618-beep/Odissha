"""Screen 4: Alerts Event List (Section 13.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, api_post

st.set_page_config(page_title="Alerts — TriageGrid", layout="wide")
st.title("Alert Events")

ok, data = api_get("/alerts")
if not ok:
    st.error(f"Could not fetch alerts: {data}")
    st.stop()

events = data.get("events", [])
if not events:
    st.success("No alert events recorded.")
    st.stop()

for ev in events:
    col1, col2, col3, col4 = st.columns([2, 2, 4, 2])
    col1.write(f"**{ev['severity'].upper()}** — `{ev['type']}`")
    col2.write(f"Node: `{ev['node_id']}`")
    col3.write(f"Time: {ev['ts']}")
    if ev["acked"]:
        col4.write("Acknowledged")
    else:
        if col4.button("Acknowledge", key=f"ack_{ev['id']}"):
            ok_ack, _ = api_post(f"/alerts/{ev['id']}/ack")
            if ok_ack:
                st.rerun()
