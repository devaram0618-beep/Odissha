"""Screen 3: Live & Software Digital Twin Node Telemetry (Section 13.1 & FR-024)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, api_post

st.set_page_config(page_title="Live Node — TriageGrid", layout="wide")
st.title("Live & Digital Twin Edge Node Telemetry")
st.caption("Hardware-compatible telemetry view (Physical ESP32 over Wi-Fi OR Software IEC 60076-7 Digital Twin).")

if "live_node_feedback" in st.session_state:
    kind, msg = st.session_state.pop("live_node_feedback")
    if kind == "success":
        st.success(msg)
    else:
        st.info(msg)

ok_nodes, nodes_data = api_get("/nodes")
if not ok_nodes:
    st.error(f"Backend unreachable: {nodes_data}")
    st.stop()

with st.expander("Software Digital Twin Node Simulator (No Physical Hardware Needed)", expanded=True):
    ok_rank, rank_resp = api_get("/ranking", params={"limit": 60})
    rank_rows = rank_resp.get("rows", []) if ok_rank else []
    ok_scen, scen_resp = api_get("/simulator/scenarios")
    scenarios = scen_resp.get("scenarios", {}) if ok_scen else {}

    if rank_rows and scenarios:
        p2_default = next((i for i, r in enumerate(rank_rows) if r.get("tier") == "P2"), 0)
        dt_labels = {
            r["dt_id"]: f"Rank #{r['rank']} | {r['dt_id']} ({r['tier']})" for r in rank_rows
        }
        col_s1, col_s2, col_s3 = st.columns([3, 3, 2])
        target_dt = col_s1.selectbox(
            "Target Distribution Transformer",
            options=list(dt_labels.keys()),
            index=p2_default,
            format_func=lambda d: dt_labels[d],
        )
        scen_key = col_s2.selectbox(
            "IEC 60076-7 Operating / Fault Scenario",
            options=list(scenarios.keys()),
            format_func=lambda k: scenarios[k],
        )
        steps = int(col_s3.number_input("Samples (2 s step)", min_value=5, max_value=60, value=20))

        b1, b2, b3 = st.columns(3)
        if b1.button("Run Virtual Sensor Scenario", type="primary", width="stretch"):
            ok_sim, sim_res = api_post(
                "/simulator/run",
                json_body={"dt_id": target_dt, "scenario": scen_key, "n_steps": steps, "step_seconds": 2.0},
            )
            if ok_sim:
                tier_msg = f" | Effective Tier: {sim_res['effective_tier']}" if "effective_tier" in sim_res else ""
                st.session_state["live_node_feedback"] = (
                    "success",
                    (
                        f"Simulated {sim_res['samples_inserted']} samples on {sim_res['node_id']} -> "
                        f"Stress: {sim_res['node_level']}{tier_msg}"
                    ),
                )
                st.session_state["live_node_source"] = "live"
                st.session_state["live_node_selected"] = sim_res["node_id"]
                st.rerun()
            else:
                st.error(f"Simulation failed: {sim_res}")
        if b2.button("Seed Demo Replay Session", width="stretch"):
            ok_rp, rp_res = api_post("/replay/seed")
            if ok_rp:
                st.session_state["live_node_feedback"] = (
                    "info",
                    f"Replay session ready: {rp_res['session_id']} (displaying recorded trace in 'replay' mode).",
                )
                st.session_state["live_node_source"] = "replay"
                st.session_state["live_node_selected"] = "TG-REPLAY-01"
                st.rerun()
            else:
                st.error(f"Replay seed failed: {rp_res}")
        if b3.button("Reset Virtual Node & Alerts", width="stretch"):
            ok_rs, rs_res = api_post("/simulator/reset")
            if ok_rs:
                st.session_state["live_node_feedback"] = (
                    "info",
                    (
                        f"Cleared {rs_res['cleared_nodes']} simulated nodes, "
                        f"{rs_res['cleared_telemetry']} samples, {rs_res['cleared_alerts']} alerts."
                    ),
                )
                st.session_state["live_node_source"] = "live"
                st.session_state.pop("live_node_selected", None)
                st.rerun()
            else:
                st.error(f"Reset failed: {rs_res}")
    else:
        st.info("Import ML ranking first so the Digital Twin can bind to ranked DTs.")

nodes = nodes_data.get("nodes", [])
if not nodes:
    st.info("No sensor nodes have reported yet. Click 'Run Virtual Sensor Scenario' above or power on the ESP32 node.")
    st.stop()

node_ids = [n["node_id"] for n in nodes]
pref_node = st.session_state.get("live_node_selected")
node_idx = node_ids.index(pref_node) if pref_node in node_ids else 0
sel_node = st.selectbox("Select Node", node_ids, index=node_idx)
node_info = next(n for n in nodes if n["node_id"] == sel_node)

is_sim = str(node_info.get("fw_version", "")).startswith("sim-")
if is_sim:
    st.warning(
        "SOFTWARE DIGITAL TWIN ACTIVE: Telemetry is computed from shared IEC 60076-7 / IEEE C57.91 physics "
        "(NOT physical ESP32 hardware). Physical ESP32 swaps in via the same `/api/v1/telemetry` endpoint."
    )
elif node_info.get("stand_in"):
    st.warning("BENCH STAND-IN: Physical node bound to a masked DT ID on the demo bench.")

source_opts = ["live", "replay"]
pref_src = st.session_state.get("live_node_source", "live")
src_idx = source_opts.index(pref_src) if pref_src in source_opts else 0
source_mode = st.radio("Data Source", source_opts, index=src_idx, horizontal=True)
if source_mode == "replay":
    st.error("DEMO / REPLAY MODE: Displaying recorded session data, NOT live telemetry.")

ok_stress, stress = api_get(f"/nodes/{sel_node}/stress", params={"source": source_mode})
ok_tel, tel = api_get(f"/nodes/{sel_node}/telemetry", params={"limit": 120, "source": source_mode})

samples = tel.get("samples", []) if ok_tel else []
if not samples:
    hint = " Switch Data Source above to 'replay' to inspect its recorded trace." if source_mode == "live" and "REPLAY" in sel_node else ""
    st.info(f"No {source_mode} samples stored for {sel_node}.{hint}")
    st.stop()

if ok_stress and stress.get("level") == "INVALID":
    st.error("DATA QUALITY WARNING: Node is stale or reporting invalid sensors (`E02`). Tier falls back to ML percentile.")

latest = samples[-1]
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Stress Level", stress.get("level", "UNKNOWN") if ok_stress else "UNKNOWN")
c2.metric("Current (A)", f"{latest.get('i') or 0.0:.2f}")
c3.metric("Loading K", f"{latest.get('k') or 0.0:.2f}")
c4.metric("Body Temp (°C)", f"{latest['t_body']:.1f}" if latest.get("t_body") is not None else "FAULT (E02)")
c5.metric("Ageing Factor FAA", f"{latest.get('faa') or 0.0:.3f}")
lol_h = stress.get("lol_hours") if ok_stress else None
c6.metric("Window LoL (hrs)", f"{lol_h:.4f}" if lol_h is not None else "N/A")

df = pd.DataFrame(samples)
for num_col in ("k", "t_body", "t_amb", "theta_h", "faa"):
    if num_col in df.columns:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

col_a, col_b = st.columns(2)
with col_a:
    fig_k = px.line(df, x="seq", y="k", title="Per-Unit Loading (K = I / I_rated)", markers=True)
    fig_k.add_hline(y=1.0, line_dash="dash", annotation_text="K = 1.0 (Elevated)")
    fig_k.add_hline(y=1.2, line_dash="dot", annotation_text="K = 1.2 (High >= 30s)")
    st.plotly_chart(fig_k, width="stretch")
with col_b:
    fig_t = px.line(df, x="seq", y=["t_body", "t_amb", "theta_h"], title="Oil/Body, Ambient & Hot-Spot Temp (°C)")
    fig_t.add_hline(y=85.0, line_dash="dot", annotation_text="85°C Safe Limit")
    st.plotly_chart(fig_t, width="stretch")

fig_faa = px.area(df, x="seq", y="faa", title="IEEE C57.91 / IEC 60076-7 Ageing Acceleration Factor (FAA)")
st.plotly_chart(fig_faa, width="stretch")
