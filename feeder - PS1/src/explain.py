"""SHAP plain-language explanations and abnormal-reading daily flags."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest

from .features import FEATURE_COLS

SHAP_BUCKETS = {
    "weekday pattern": ["slot", "weekday", "is_weekend", "ws_med_scaled", "ws_mean_scaled", "ws_slot_ratio"],
    "festival effect": [
        "is_any_festival", "is_durga_puja", "is_diwali", "is_bridge",
        "days_to_festival", "days_since_festival", "is_festival_eve",
        "is_festival_post", "days_to_durga_puja", "days_since_durga_puja",
    ],
    "recent level": [
        "feeder_level", "level_7d_ratio", "level_14d_ratio",
        "v_mean_7d", "i_mean_7d", "thd_v_7d", "term_temp_7d", "outage_rate_28d", "horizon_days",
    ],
    "feeder type": ["feeder_cluster", "circle_id", "division_id", "substation_id", "multiplying_factor"],
}

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def slot_period_label(slot: int) -> str:
    if 24 <= slot < 48:
        return "morning"
    if 48 <= slot < 72:
        return "afternoon"
    if 72 <= slot < 92:
        return "evening"
    return "night"


def explain_sample_rows(model, feat_df: pd.DataFrame, max_rows: int = 200) -> list[str]:
    """Compute bucketed SHAP values and format plain-language 'why' sentences."""
    sub = feat_df.head(max_rows)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(sub[FEATURE_COLS])
    col_idx = {c: i for i, c in enumerate(FEATURE_COLS)}

    reasons = []
    for r_i in range(len(sub)):
        row = sub.iloc[r_i]
        bucket_scores = {}
        for b_name, cols in SHAP_BUCKETS.items():
            idxs = [col_idx[c] for c in cols if c in col_idx]
            bucket_scores[b_name] = float(np.sum(np.abs(sv[r_i, idxs])))
        top2 = sorted(bucket_scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
        wd = WEEKDAY_NAMES[int(row["weekday"]) % 7]
        tod = slot_period_label(int(row["slot"]))
        fest_tag = "festival day" if row["is_any_festival"] == 1 else ("festival eve" if row["is_festival_eve"] == 1 else "non-festival")
        pct_vs_lvl = (float(row["ws_med_scaled"]) - 1.0) * 100.0
        sign = "+" if pct_vs_lvl >= 0 else ""
        reasons.append(
            f"{wd} {tod}, {fest_tag}, {sign}{pct_vs_lvl:.0f}% vs feeder level (top drivers: {top2[0][0]}, {top2[1][0]})"
        )
    return reasons


def build_abnormal_daily_flags(
    daily_flags: pd.DataFrame,
    master: pd.DataFrame,
    oof_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Combine rule-based cleaning flags with IsolationForest on daily OOF residuals."""
    out = daily_flags.copy()
    out["reason_code"] = "normal"
    out.loc[out["is_level_shift"] == 1, "reason_code"] = "level_shift"
    out.loc[out["spike_slots"] > 0, "reason_code"] = "spike"
    out.loc[out["stuck_slots"] > 0, "reason_code"] = "stuck"
    out.loc[out["outage_slots"] > 0, "reason_code"] = "outage"
    out.loc[out["is_long_gap"] == 1, "reason_code"] = "long_gap"

    if oof_df is not None and not oof_df.empty:
        oof_daily = oof_df.groupby(["meter_idx", "date"], as_index=False).agg(
            act_mean=("kwh", "mean"),
            pred_mean=("pred_blend", "mean"),
        )
        oof_daily["res"] = oof_daily["act_mean"] - oof_daily["pred_mean"]
        oof_daily["rel_res"] = np.abs(oof_daily["res"]) / oof_daily["act_mean"].clip(lower=0.05)
        iso = IsolationForest(contamination=0.02, random_state=42)
        oof_daily["iso_anom"] = (iso.fit_predict(oof_daily[["res", "rel_res"]].fillna(0.0)) == -1).astype(np.int8)
        out = out.merge(oof_daily[["meter_idx", "date", "iso_anom"]], on=["meter_idx", "date"], how="left")
        out["iso_anom"] = out["iso_anom"].fillna(0).astype(np.int8)
        mask_iso = (out["reason_code"] == "normal") & (out["iso_anom"] == 1)
        out.loc[mask_iso, "reason_code"] = "residual_anomaly"

    out = out.merge(master[["meter_idx", "METER_CODE"]], on="meter_idx", how="left")
    return out[out["reason_code"] != "normal"].reset_index(drop=True)
