"""Screen 7: Settings & Thermal Configuration (Section 13.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, api_put, get_default_dt_id

st.set_page_config(page_title="Settings — TriageGrid", layout="wide")
st.title("Thermal Parameters & Settings")

dt_id = st.text_input("DT ID for Thermal Parameters", get_default_dt_id())
ok, cfg = api_get(f"/config/thermal/{dt_id.strip()}")
defaults = cfg["params"] if ok else {
    "d_to_r": 45.0,
    "d_h_r": 25.0,
    "r_loss": 5.0,
    "n_exp": 0.8,
    "m_exp": 0.8,
    "tau_to_s": 1800.0,
    "i_rated_a": 1.0,
}

with st.form("thermal_form"):
    d_to_r = st.number_input("d_to_r (K)", value=float(defaults["d_to_r"]), min_value=1.0)
    d_h_r = st.number_input("d_h_r (K)", value=float(defaults["d_h_r"]), min_value=1.0)
    r_loss = st.number_input("R (loss ratio)", value=float(defaults["r_loss"]), min_value=0.1)
    n_exp = st.number_input("n exponent", value=float(defaults["n_exp"]), min_value=0.1)
    m_exp = st.number_input("m exponent", value=float(defaults["m_exp"]), min_value=0.1)
    tau_to_s = st.number_input("tau_to_s (seconds)", value=float(defaults["tau_to_s"]), min_value=10.0)
    i_rated_a = st.number_input("i_rated_a (A)", value=float(defaults.get("i_rated_a", 1.0)), min_value=0.1)
    submitted = st.form_submit_button("Save Thermal Parameters")
    if submitted:
        ok_p, resp_p = api_put(
            f"/config/thermal/{dt_id.strip()}",
            {
                "d_to_r": d_to_r,
                "d_h_r": d_h_r,
                "r_loss": r_loss,
                "n_exp": n_exp,
                "m_exp": m_exp,
                "tau_to_s": tau_to_s,
                "i_rated_a": i_rated_a,
                "param_source": "dashboard_ui",
            },
        )
        if ok_p:
            st.success("Saved.")
        else:
            st.error(f"Save failed: {resp_p}")
