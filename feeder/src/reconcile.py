"""Hierarchical bottom-up reconciliation and daily peak evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_hierarchy(
    pred_df: pd.DataFrame,
    master: pd.DataFrame,
    value_col: str = "pred_kwh_import",
) -> dict[str, pd.DataFrame]:
    """Sum feeder forecasts bottom-up to substation, division, and circle totals."""
    merged = pred_df.merge(
        master[["METER_CODE", "substation", "division", "circle"]],
        on="METER_CODE",
        how="left",
    )
    time_col = "INTERVAL_END_TIME" if "INTERVAL_END_TIME" in merged.columns else "date"
    return {
        "substation": merged.groupby(["substation", time_col], as_index=False)[value_col].sum(),
        "division": merged.groupby(["division", time_col], as_index=False)[value_col].sum(),
        "circle": merged.groupby(["circle", time_col], as_index=False)[value_col].sum(),
    }


def evaluate_daily_peaks(
    df: pd.DataFrame,
    actual_col: str = "kwh",
    pred_col: str = "pred_blend",
) -> dict[str, float]:
    """Compute daily peak kWh MAE and peak timing error in 15-min slots."""
    valid = df[df[actual_col].notna() & df[pred_col].notna()]
    act_idx = valid.groupby(["meter_idx", "date"])[actual_col].idxmax()
    pred_idx = valid.groupby(["meter_idx", "date"])[pred_col].idxmax()

    act_peaks = valid.loc[act_idx, ["meter_idx", "date", "slot", actual_col]].rename(
        columns={"slot": "act_slot", actual_col: "act_peak"}
    )
    pred_peaks = valid.loc[pred_idx, ["meter_idx", "date", "slot", pred_col]].rename(
        columns={"slot": "pred_slot", pred_col: "pred_peak"}
    )
    m = act_peaks.merge(pred_peaks, on=["meter_idx", "date"], how="inner")
    peak_mae = float(np.abs(m["act_peak"] - m["pred_peak"]).mean())
    slot_mae = float(np.abs(m["act_slot"] - m["pred_slot"]).mean())
    return {"peak_kwh_mae": peak_mae, "peak_slot_mae": slot_mae, "feeder_days": int(len(m))}
