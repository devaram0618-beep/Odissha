"""Streamlit Control Room Dashboard for FeederCast."""

from __future__ import annotations

import os
import sys
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.cost import interpolate_quantile, newsvendor_tau

OUT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "outputs"))

st.set_page_config(page_title="FeederCast Control Room", layout="wide")
st.title("FeederCast — 11 kV Feeder Demand & Grid Balancing")

oct_path = os.path.join(OUT_DIR, "dashboard_oct_sample.parquet")
val_path = os.path.join(OUT_DIR, "dashboard_sep_val_sample.parquet")
if not os.path.exists(oct_path):
    st.warning("Run `python run_pipeline.py` first to generate forecast outputs.")
    st.stop()

oct_df = pd.read_parquet(oct_path)
oct_df["date_str"] = pd.to_datetime(oct_df["date"]).dt.strftime("%Y-%m-%d")

val_df = pd.read_parquet(val_path) if os.path.exists(val_path) else pd.DataFrame()
if not val_df.empty:
    val_df["date_str"] = pd.to_datetime(val_df["date"]).dt.strftime("%Y-%m-%d")

with st.sidebar:
    st.header("Controls")
    period_mode = st.radio(
        "Period View",
        ["October 2026 (Test Forecast)", "September 2026 (Validation w/ Actuals)"],
    )
    active_df = oct_df if period_mode.startswith("October") or val_df.empty else val_df

    feeder = st.selectbox("Select 11 kV Feeder", sorted(active_df["METER_CODE"].unique()))
    dates = sorted(active_df.loc[active_df["METER_CODE"] == feeder, "date_str"].unique())
    sel_date = st.selectbox("Select Date", dates)

    st.subheader("CERC / OERC Deviation Cost (Editable)")
    cu = st.slider("Under-forecast cost Cu (INR/kWh)", 1.0, 15.0, 6.0, 0.5)
    co = st.slider("Over-forecast cost Co (INR/kWh)", 1.0, 15.0, 4.0, 0.5)
    tau = newsvendor_tau(cu, co)
    st.metric("Optimal Planning Quantile (tau)", f"{tau:.2f}")

    st.subheader("Operator Override")
    override_pct = st.number_input("Manual Schedule Override (%)", -50.0, 50.0, 0.0, 1.0)
    override_note = st.text_input("Override Reason (logged)", "")

sub = active_df[(active_df["METER_CODE"] == feeder) & (active_df["date_str"] == sel_date)].sort_values("slot").copy()
q_dict = {q: sub[f"q{int(q * 100)}"].values for q in (0.10, 0.25, 0.50, 0.75, 0.90)}
sub["planned_kwh"] = interpolate_quantile(q_dict, tau) * (1.0 + override_pct / 100.0)

st.subheader(f"15-Minute Forecast — {feeder} on {sel_date}")
chart_cols = ["cqr_lo", "pred_kwh_import", "planned_kwh", "cqr_hi"]
if "actual_kwh" in sub.columns:
    chart_cols.append("actual_kwh")
st.line_chart(sub.set_index("slot")[chart_cols])

if override_pct != 0.0:
    st.warning(f"Operator override active: {override_pct:+.1f}% ({override_note or 'no note provided'})")

if "why" in sub.columns:
    reasons = [r for r in sub["why"].tolist() if isinstance(r, str) and r.strip()]
    if reasons:
        st.info(f"**Why this forecast:** {reasons[0]}")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Daily Peak Forecasts (Selected Feeder)")
    f_all = active_df[active_df["METER_CODE"] == feeder]
    p_idx = f_all.groupby("date_str")["pred_kwh_import"].idxmax()
    st.dataframe(
        f_all.loc[p_idx, ["date_str", "slot", "pred_kwh_import", "cqr_lo", "cqr_hi"]].head(15),
        width="stretch",
    )

with col2:
    st.subheader("Abnormal Meter Flags")
    flags_path = os.path.join(OUT_DIR, "abnormal_flags.parquet")
    if os.path.exists(flags_path):
        flags = pd.read_parquet(flags_path)
        f_flags = flags[flags["METER_CODE"] == feeder].sort_values("date", ascending=False).head(15)
        st.dataframe(
            f_flags[["date", "slots_present", "outage_slots", "stuck_slots", "spike_slots", "reason_code"]],
            width="stretch",
        )

st.subheader("Grid Roll-Up (Oct 2026 Reconciled Totals)")
hier_level = st.selectbox("Hierarchy Level", ["circle", "division", "substation"])
hier_path = os.path.join(OUT_DIR, f"oct2026_{hier_level}_totals.parquet")
if os.path.exists(hier_path):
    hdf = pd.read_parquet(hier_path)
    top_entities = hdf.groupby(hier_level)["pred_kwh_import"].sum().nlargest(10).index
    piv = hdf[hdf[hier_level].isin(top_entities)].pivot(
        index="INTERVAL_END_TIME", columns=hier_level, values="pred_kwh_import"
    ).head(96 * 7)
    st.line_chart(piv)

folds_path = os.path.join(OUT_DIR, "backtest_folds.csv")
if os.path.exists(folds_path):
    with st.expander("Rolling Backtest Summary (Jun–Sep 2026)"):
        st.dataframe(pd.read_csv(folds_path), width="stretch")
