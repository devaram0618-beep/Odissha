"""Screen 9: Budgeted Crew-Day Maintenance Planner & Fleet Loading Hotspots."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get, api_post

st.set_page_config(page_title="Maintenance Plan & Fleet Loading — TriageGrid", layout="wide")
st.title("Crew-Day Maintenance Plan & Fleet Loading")
st.caption("Turns ML rankings into an actionable field dispatch schedule alongside May 2026 feeder loading hotspots.")

tab_plan, tab_fleet = st.tabs(["Crew-Day Maintenance Plan (329 Candidates)", "Fleet Loading & 11 kV Feeders (1,151 Master DTs)"])

with tab_plan:
    ok_def, plan_def = api_get("/maintenance-plan")
    if not ok_def:
        st.warning(f"Maintenance plan unavailable: {plan_def}")
    else:
        assump = plan_def.get("assumptions", {})
        with st.form("crew_plan_form"):
            c1, c2, c3, c4 = st.columns(4)
            budget = c1.number_input("Budget (INR)", value=float(assump.get("budget_inr", 50000.0)), min_value=5000.0, step=10000.0)
            crew_cost = c1.number_input("Cost / Crew-Day (INR)", value=float(assump.get("cost_per_crew_day_inr", 5000.0)), min_value=500.0, step=500.0)
            insp_per_day = c2.number_input("Inspections / Crew-Day", value=int(assump.get("inspections_per_crew_day", 4)), min_value=1, max_value=20)
            pm_cost = c2.number_input("Planned Maint Cost / DT (INR)", value=float(assump.get("planned_maint_cost_inr", 6000.0)), min_value=0.0, step=1000.0)
            em_cost = c3.number_input("Emergency Breakdown Cost (INR)", value=float(assump.get("emergency_breakdown_cost_inr", 150000.0)), min_value=1000.0, step=10000.0)
            prev_s = c3.number_input("Preventable Share (s)", value=float(assump.get("preventable_share_s", 0.30)), min_value=0.0, max_value=1.0, step=0.05)
            pm_hrs = c4.number_input("Planned Outage (hrs)", value=float(assump.get("planned_outage_hours", 4.0)), min_value=0.0, step=1.0)
            em_hrs = c4.number_input("Emergency Outage (hrs)", value=float(assump.get("emergency_outage_hours", 48.0)), min_value=1.0, step=4.0)
            submitted = st.form_submit_button("Generate Crew-Day Dispatch Plan", type="primary")

        if submitted:
            ok_p, custom_plan = api_post(
                "/maintenance-plan",
                json_body={
                    "budget_inr": float(budget),
                    "cost_per_crew_day_inr": float(crew_cost),
                    "inspections_per_crew_day": int(insp_per_day),
                    "planned_maint_cost_inr": float(pm_cost),
                    "emergency_breakdown_cost_inr": float(em_cost),
                    "preventable_share_s": float(prev_s),
                    "planned_outage_hours": float(pm_hrs),
                    "emergency_outage_hours": float(em_hrs),
                },
            )
            if ok_p:
                st.session_state["custom_crew_plan"] = custom_plan
            else:
                st.error(f"Plan calculation failed: {custom_plan}")
        active_plan = st.session_state.get("custom_crew_plan", plan_def)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Crew-Days Allocated", int(active_plan.get("crew_days_allocated", 0)))
        m2.metric("DTs Scheduled", int(active_plan.get("dt_count_scheduled", 0)))
        m3.metric("Avoided Breakdowns", f"{active_plan.get('expected_avoided_breakdowns', 0.0):.2f}")
        m4.metric("Downtime Avoided", f"{active_plan.get('expected_downtime_avoided_hours', 0.0):.1f} hrs")
        m5.metric("Net Expected Benefit", f"Rs {active_plan.get('net_expected_benefit_inr', 0.0):,.0f}")

        if "marginal_breakeven_score" in active_plan:
            st.caption(
                f"Economic ROI threshold: risk score >= {active_plan['marginal_breakeven_score']:.4f} "
                f"({active_plan.get('marginal_positive_dt_count', 0)} DTs clear positive marginal net savings)."
            )

        sched = active_plan.get("schedule", [])
        if sched:
            df_s = pd.DataFrame(sched)
            st.dataframe(df_s, width="stretch", hide_index=True)
            st.download_button(
                "Download Dispatch Schedule (CSV)",
                data=df_s.to_csv(index=False).encode("utf-8"),
                file_name="triagegrid_crew_dispatch_plan.csv",
                mime="text/csv",
            )

with tab_fleet:
    ok_f, fleet_resp = api_get("/fleet-loading")
    if not ok_f:
        st.info("Fleet loading summary not generated yet. Run `python scripts/run_real_p4_pipeline.py`.")
    else:
        summary = fleet_resp.get("summary", {})
        st.info(
            "**Honest Schema Linkage Disclosure:** Utility maintenance records (`dt_maint_id`) and the asset/loading master (`dt_id` / `dt_loading_key`) "
            "use separate masked ID systems with **0 overlapping keys**. TriageGrid models risk separately on the 329 maintenance candidates "
            "while surfacing full May 2026 loading & feeder hotspots across all joined master assets below."
        )
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Master DTs (`dt_master`)", int(summary.get("master_dt_count", 0)))
        f2.metric("Joined to May 2026 Loading", int(summary.get("joined_master_dt_count", 0)))
        f3.metric("11 kV Feeders", int(summary.get("master_feeder_count", 0)))
        f4.metric("Feeders With Overload Events", int(summary.get("feeders_with_overloaded_dts", 0)))

        bands = summary.get("loading_bands", {})
        ratings = summary.get("rating_kva_distribution", {})
        c_b, c_r = st.columns(2)
        if bands:
            with c_b:
                band_df = pd.DataFrame([{"Loading Band": k, "Observations": v} for k, v in bands.items()])
                st.plotly_chart(px.bar(band_df, x="Loading Band", y="Observations", title="May 2026 Persistent Loading Bands"), width="stretch")
        if ratings:
            with c_r:
                rat_df = pd.DataFrame([{"Rating (kVA)": k, "DT Count": v} for k, v in ratings.items()])
                st.plotly_chart(px.bar(rat_df, x="Rating (kVA)", y="DT Count", title="Fleet Rating Distribution (dt_master)"), width="stretch")

        hotspots = fleet_resp.get("feeder_hotspots", [])
        if hotspots:
            st.subheader("Top 11 kV Feeder Hotspots (Ranked by Overloaded DTs in May 2026)")
            st.dataframe(pd.DataFrame(hotspots), width="stretch", hide_index=True)
