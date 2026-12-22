"""Screen 6: ML Evaluation Evidence (Section 13.1 & Applicant Guide Appendix 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import api_get

st.set_page_config(page_title="Evaluation — TriageGrid", layout="wide")
st.title("ML Model Evaluation & Leakage Audit")

ok, data = api_get("/evaluation")
if not ok:
    if isinstance(data, str) and data.startswith("HTTP 404"):
        st.info("No evaluation metrics file found yet (`data/artifacts/metrics.json`). Run the ML evaluation pipeline first.")
    else:
        st.error(f"Could not fetch evaluation metrics: {data}")
    st.stop()

if data.get("id_linkage_note"):
    st.info(f"**Dataset ID-Linkage Audit:** {data['id_linkage_note']}")


def _render_window_section(title: str, window_dict: dict) -> None:
    st.subheader(title)
    rows = [
        {
            "Model": name,
            "Average Precision (PR-AUC)": round(float(m.get("average_precision", m.get("pr_auc", 0.0))), 4),
            "Precision@20": round(float(m.get("precision_at_20", 0.0)), 4),
            "Recall@50": round(float(m.get("recall_at_50", 0.0)), 4),
            "ROC-AUC": round(float(m.get("roc_auc", 0.0)), 4),
            "Brier Score": round(float(m.get("brier_score", 0.0)), 4),
        }
        for name, m in window_dict.items()
    ]
    df_m = pd.DataFrame(rows)
    st.dataframe(df_m, width="stretch", hide_index=True)
    fig = px.bar(
        df_m,
        x="Model",
        y=["Average Precision (PR-AUC)", "Precision@20", "Recall@50"],
        barmode="group",
        title=f"{title}: Model vs Baselines",
    )
    st.plotly_chart(fig, width="stretch")


col1, col2 = st.columns(2)
with col1:
    if data.get("official_val_window"):
        _render_window_section("Official Val Split (Apr–May 2026)", data["official_val_window"])
with col2:
    if data.get("latest_window"):
        _render_window_section("90-Day Unseen Window (Feb–May 2026)", data["latest_window"])

bt_col1, bt_col2 = st.columns(2)
for container, key, label in [
    (bt_col1, "rolling_backtest_model", "Rolling Expanding-Origin Backtest (ML Blend)"),
    (bt_col2, "rolling_backtest_rule", "Rolling Backtest (Rule Baseline)"),
]:
    bt = data.get(key, {})
    if bt and bt.get("aggregate"):
        with container:
            st.subheader(label)
            agg = bt["aggregate"]
            t10 = agg.get("top_10_capture", {})
            t20 = agg.get("top_20_capture", {})
            st.write(
                f"- **Top-10% Capture:** `{t10.get('mean', 0)*100:.1f}%` "
                f"(95% CI: `{t10.get('ci_low', 0)*100:.1f}%` – `{t10.get('ci_high', 0)*100:.1f}%`)\n"
                f"- **Top-20% Capture:** `{t20.get('mean', 0)*100:.1f}%` "
                f"(95% CI: `{t20.get('ci_low', 0)*100:.1f}%` – `{t20.get('ci_high', 0)*100:.1f}%`)"
            )
            if bt.get("windows"):
                w_rows = [
                    {
                        "Cutoff": w["cutoff"][:10],
                        "DTs": w["n_dts"],
                        "Positives": w["n_positives"],
                        "Top-10% Capture": f"{w['top_10_capture']['mean']*100:.1f}%",
                        "Top-20% Capture": f"{w['top_20_capture']['mean']*100:.1f}%",
                    }
                    for w in bt["windows"]
                ]
                st.dataframe(pd.DataFrame(w_rows), width="stretch", hide_index=True)

ablation = data.get("ablation", {})
subgroups = data.get("subgroup_robustness", {})
c_ab, c_sg = st.columns(2)
with c_ab:
    if ablation:
        st.subheader("Feature Ablation")
        ab_rows = [
            {
                "Feature Set": k,
                "Average Precision": round(float(v.get("average_precision", 0.0)), 4),
                "Precision@20": round(float(v.get("precision_at_20", 0.0)), 4),
                "Recall@50": round(float(v.get("recall_at_50", 0.0)), 4),
            }
            for k, v in ablation.items()
        ]
        st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)

with c_sg:
    if subgroups:
        st.subheader("Subgroup Robustness (ML-T08)")
        sg_rows = [
            {
                "Subgroup": k,
                "Samples": v["n_samples"],
                "Positives": v["n_positives"],
                "AP": round(float(v["average_precision"]), 4) if v.get("average_precision") is not None else "N/A",
                "ROC-AUC": round(float(v["roc_auc"]), 4) if v.get("roc_auc") is not None else "N/A",
            }
            for k, v in subgroups.items()
        ]
        st.dataframe(pd.DataFrame(sg_rows), width="stretch", hide_index=True)

c_leak, c_fm = st.columns(2)
with c_leak:
    top_coefs = data.get("top_coefficients_leakage_audit", [])
    if top_coefs:
        st.subheader("Leakage Audit: Top Logistic Weights")
        st.dataframe(pd.DataFrame(top_coefs), width="stretch", hide_index=True)

with c_fm:
    fm = data.get("failure_modes_summary", {})
    if fm:
        st.subheader("Fleet Failure-Mode Distribution (Work Notes)")
        fm_df = pd.DataFrame([{"Failure Mode": k.replace("_", " "), "Count": v} for k, v in fm.items()])
        st.plotly_chart(px.bar(fm_df, x="Failure Mode", y="Count", title="Mined Failure Modes"), width="stretch")

with st.expander("Raw Evaluation JSON"):
    st.json(data)
