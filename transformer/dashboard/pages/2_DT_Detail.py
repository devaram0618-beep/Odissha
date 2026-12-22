"""Screen 2: DT Detail & Node Binding (Section 13.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, api_put, get_default_dt_id

st.set_page_config(page_title="DT Detail — TriageGrid", layout="wide")
st.title("Distribution Transformer Detail")

dt_id = st.text_input("Enter DT ID", get_default_dt_id())
if not dt_id.strip():
    st.stop()

ok, detail = api_get(f"/ranking/{dt_id.strip()}")
if not ok:
    st.warning(f"Could not load DT detail: {detail}")
    st.stop()

if detail.get("stand_in"):
    st.warning("BENCH STAND-IN: This DT ID is bound to a physical bench transformer node for demonstration.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Priority Tier", detail["tier"])
c2.metric("ML Rank", detail["rank"])
c3.metric("ML Risk Percentile", f"{detail['risk_percentile']:.1f}%")
c4.metric("Node Stress", detail.get("node_level") or "ABSENT")

st.subheader("Reason Codes (Records-Based)")
for r in detail.get("reasons", []):
    st.markdown(f"- `{r}`")

st.subheader("Bind Physical Sensor Node")
ok_nodes, nodes_data = api_get("/nodes")
node_ids = [n["node_id"] for n in nodes_data.get("nodes", [])] if ok_nodes else []
if node_ids:
    sel_node = st.selectbox("Select Node", node_ids)
    stand_in_flag = st.checkbox("Mark as Bench Stand-In", value=True)
    if st.button("Bind Node to DT"):
        ok_b, resp_b = api_put(f"/nodes/{sel_node}/dt", {"dt_id": dt_id.strip(), "stand_in": stand_in_flag})
        if ok_b:
            st.success(f"Bound {sel_node} -> {dt_id.strip()}")
        else:
            st.error(f"Bind failed: {resp_b}")
else:
    st.info("No sensor nodes registered yet.")
