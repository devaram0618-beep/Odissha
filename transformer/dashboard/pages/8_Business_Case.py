"""Screen 8: Business Case Calculator (Section 13.1 & 23.3)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, api_post

st.set_page_config(page_title="Business Case — TriageGrid", layout="wide")
st.title("Business-Case & ROI Calculator")
st.caption("Distinguish measured inputs (failure rate, capture@k) from assumed utility inputs.")

ok_d, d_resp = api_get("/business-case")
if not ok_d:
    st.error(f"Backend unreachable: {d_resp}")
    st.stop()

defaults = d_resp["assumptions"]

with st.form("bc_form"):
    c1, c2, c3 = st.columns(3)
    n_dts = c1.number_input("N (DTs in pilot)", value=int(defaults["n_dts"]), min_value=1)
    f_rate = c1.number_input("f (Annual failure rate)", value=float(defaults["annual_failure_rate"]), min_value=0.0, max_value=1.0, format="%.4f")
    capture_k = c1.number_input("capture(k) (Measured)", value=float(defaults["capture_k"]), min_value=0.0, max_value=1.0, format="%.2f")
    k_frac = c1.number_input("k fraction inspected", value=float(defaults["k_fraction"]), min_value=0.01, max_value=1.0, format="%.2f")

    s_share = c2.number_input("s (Preventable share, assumed)", value=float(defaults["preventable_share_s"]), min_value=0.0, max_value=1.0, format="%.2f")
    c_f = c2.number_input("c_f (Avoidable breakdown cost)", value=float(defaults["avoidable_cost_cf"]), min_value=0.0)
    c_i = c2.number_input("c_i (Inspection cost)", value=float(defaults["inspection_cost_ci"]), min_value=0.0)
    b_i = c2.number_input("B_i (Budgeted inspection)", value=float(defaults["budgeted_inspection_bi"]), min_value=0.0)

    n_nodes = c3.number_input("n_s (Number of sensor nodes)", value=int(defaults["n_nodes"]), min_value=0)
    c_n = c3.number_input("c_n (Installed cost/node)", value=float(defaults["installed_cost_per_node_cn"]), min_value=0.0)
    c_dev = c3.number_input("c_dev (One-off dev cost)", value=float(defaults["dev_cost_cdev"]), min_value=0.0)
    c_om = c3.number_input("c_om (Annual O&M)", value=float(defaults["annual_om_com"]), min_value=0.0)

    run_btn = st.form_submit_button("Run Business Case")

if run_btn:
    payload = {
        "n_dts": int(n_dts),
        "annual_failure_rate": float(f_rate),
        "capture_k": float(capture_k),
        "k_fraction": float(k_frac),
        "preventable_share_s": float(s_share),
        "avoidable_cost_cf": float(c_f),
        "inspection_cost_ci": float(c_i),
        "budgeted_inspection_bi": float(b_i),
        "n_nodes": int(n_nodes),
        "installed_cost_per_node_cn": float(c_n),
        "node_life_years": float(defaults["node_life_years"]),
        "dev_cost_cdev": float(c_dev),
        "annual_om_com": float(c_om),
        "horizon_years": int(defaults["horizon_years"]),
        "discount_rate": float(defaults["discount_rate"]),
    }
    ok_r, r_resp = api_post("/business-case", json_body=payload)
    if ok_r:
        res = r_resp["results"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("NPV", f"{res['npv']:,.0f}")
        m2.metric("ROI", f"{res['roi'] * 100:.1f}%" if res["roi"] is not None else "N/A")
        m3.metric("Payback (yrs)", f"{res['payback_years']:.2f}" if res["payback_years"] is not None else "N/A")
        m4.metric("IRR", f"{res['irr'] * 100:.1f}%" if res["irr"] is not None else "N/A")

        cf_df = pd.DataFrame(res["cash_flows"])
        st.plotly_chart(px.bar(cf_df, x="year", y="cash_flow", title="Cash Flow by Year"), width="stretch")
    else:
        st.error(f"Calculation failed: {r_resp}")
