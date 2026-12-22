"""Anchor-based, leak-free feature builder for 1-to-31-day horizon forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import build_calendar_df

FEATURE_COLS = [
    "horizon_days",
    "slot",
    "weekday",
    "is_weekend",
    "is_any_festival",
    "is_durga_puja",
    "is_diwali",
    "is_bridge",
    "days_to_festival",
    "days_since_festival",
    "is_festival_eve",
    "is_festival_post",
    "days_to_durga_puja",
    "days_since_durga_puja",
    "ws_med_scaled",
    "ws_mean_scaled",
    "ws_slot_ratio",
    "feeder_level",
    "level_7d_ratio",
    "level_14d_ratio",
    "v_mean_7d",
    "i_mean_7d",
    "thd_v_7d",
    "term_temp_7d",
    "outage_rate_28d",
    "feeder_cluster",
    "circle_id",
    "division_id",
    "substation_id",
    "multiplying_factor",
]

CAT_COLS = ["weekday", "feeder_cluster", "circle_id", "division_id"]


def build_daily_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Precompute daily clean feeder statistics for fast anchor lookups."""
    daily = (
        df.groupby(["meter_idx", "date"], as_index=False)
        .agg(
            kwh_clean_mean=("kwh_clean", "mean"),
            v_mean=("v_mean", "mean"),
            i_mean=("i_mean", "mean"),
            thd_v=("thd_v", "mean"),
            term_temp=("term_temp", "mean"),
            outage_rate=("is_outage", "mean"),
        )
        .sort_values(["meter_idx", "date"])
        .reset_index(drop=True)
    )
    return daily


def _date_slice(df: pd.DataFrame, dates_sorted: np.ndarray, start_incl: pd.Timestamp, end_incl: pd.Timestamp) -> pd.DataFrame:
    """O(log N) slice on a date-sorted DataFrame."""
    i0 = int(np.searchsorted(dates_sorted, start_incl.to_datetime64(), side="left"))
    i1 = int(np.searchsorted(dates_sorted, end_incl.to_datetime64(), side="right"))
    return df.iloc[i0:i1]


def compute_anchor_feeder_state(
    df: pd.DataFrame,
    daily: pd.DataFrame,
    master: pd.DataFrame,
    clusters: pd.DataFrame,
    anchor_date: pd.Timestamp,
    dates_sorted: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute feeder-level and weekday-slot features using ONLY data <= anchor_date."""
    d_hist = daily[daily["date"] <= anchor_date]

    def _window_mean(days: int, col: str) -> pd.Series:
        w = d_hist[d_hist["date"] > (anchor_date - pd.Timedelta(days=days))]
        return w.groupby("meter_idx")[col].mean()

    state = master[["meter_idx", "circle_id", "division_id", "substation_id", "multiplying_factor"]].copy()
    state = state.merge(clusters, on="meter_idx", how="left")
    state["feeder_cluster"] = state["feeder_cluster"].fillna(4).astype(np.int8)

    lvl_7 = _window_mean(7, "kwh_clean_mean").rename("level_7d")
    lvl_14 = _window_mean(14, "kwh_clean_mean").rename("level_14d")
    lvl_28 = _window_mean(28, "kwh_clean_mean").rename("level_28d")
    lvl_90 = _window_mean(90, "kwh_clean_mean").rename("level_90d")
    lvl_all = d_hist.groupby("meter_idx")["kwh_clean_mean"].mean().rename("level_all")

    v_7 = _window_mean(28, "v_mean").rename("v_mean_7d")
    i_7 = _window_mean(28, "i_mean").rename("i_mean_7d")
    thd_7 = _window_mean(28, "thd_v").rename("thd_v_7d")
    temp_7 = _window_mean(28, "term_temp").rename("term_temp_7d")
    out_28 = _window_mean(28, "outage_rate").rename("outage_rate_28d")

    for s in (lvl_7, lvl_14, lvl_28, lvl_90, lvl_all, v_7, i_7, thd_7, temp_7, out_28):
        state = state.merge(s, on="meter_idx", how="left")

    global_med = float(state["level_all"].median()) if state["level_all"].notna().any() else 1.0
    sub_med = state.groupby("substation_id")["level_all"].transform("median")
    state["feeder_level"] = (
        state["level_28d"]
        .fillna(state["level_90d"])
        .fillna(state["level_all"])
        .fillna(sub_med)
        .fillna(global_med)
        .clip(lower=0.05)
        .astype(np.float32)
    )
    state["level_7d_ratio"] = (state["level_7d"].fillna(state["feeder_level"]) / state["feeder_level"]).clip(0.1, 5.0).astype(np.float32)
    state["level_14d_ratio"] = (state["level_14d"].fillna(state["feeder_level"]) / state["feeder_level"]).clip(0.1, 5.0).astype(np.float32)

    for col in ("v_mean_7d", "i_mean_7d", "thd_v_7d", "term_temp_7d", "outage_rate_28d"):
        med_val = float(state[col].median()) if state[col].notna().any() else 0.0
        state[col] = state[col].fillna(med_val).astype(np.float32)

    # 4-week weekday-slot profile (O(log N) slice + fast bincount mean & fallback)
    if dates_sorted is not None:
        w28 = _date_slice(df, dates_sorted, anchor_date - pd.Timedelta(days=27), anchor_date)
    else:
        w28 = df[(df["date"] <= anchor_date) & (df["date"] > (anchor_date - pd.Timedelta(days=28)))]

    w28 = w28[w28["kwh_clean"].notna()]
    n_m = int(master["meter_idx"].max()) + 1
    n_bins = n_m * 7 * 96
    k28 = (w28["meter_idx"].values.astype(np.int32) * 7 + w28["weekday"].values.astype(np.int32)) * 96 + w28["slot"].values.astype(np.int32)
    vals28 = w28["kwh_clean"].values.astype(np.float64)
    cnt28 = np.bincount(k28, minlength=n_bins)
    sum28 = np.bincount(k28, weights=vals28, minlength=n_bins)
    nz = np.flatnonzero(cnt28 > 0)
    mean28 = (sum28[nz] / cnt28[nz]).astype(np.float32)

    ws28 = pd.DataFrame({
        "meter_idx": (nz // (7 * 96)).astype(np.int16),
        "weekday": ((nz // 96) % 7).astype(np.int8),
        "slot": (nz % 96).astype(np.int16),
        "ws_med": mean28,
        "ws_mean": mean28,
    })

    # Fallback ONLY for meters missing in last 28 days (e.g., Sep 2026 missing batch)
    present_m = set(ws28["meter_idx"].unique())
    missing_m = np.array([m for m in master["meter_idx"].values if m not in present_m], dtype=np.int16)
    if len(missing_m) > 0:
        if dates_sorted is not None:
            w90 = _date_slice(df, dates_sorted, anchor_date - pd.Timedelta(days=89), anchor_date)
        else:
            w90 = df[(df["date"] <= anchor_date) & (df["date"] > (anchor_date - pd.Timedelta(days=90)))]
        w90 = w90[w90["meter_idx"].isin(missing_m) & w90["kwh_clean"].notna()]
        if not w90.empty:
            slot90 = w90.groupby(["meter_idx", "slot"], as_index=False)["kwh_clean"].mean().rename(
                columns={"kwh_clean": "ws_med"}
            )
            slot90["ws_mean"] = slot90["ws_med"]
            wd_df = pd.DataFrame({"weekday": np.arange(7, dtype=np.int8)})
            slot90 = slot90.merge(wd_df, how="cross")
            ws = pd.concat([ws28, slot90[ws28.columns]], ignore_index=True)
        else:
            ws = ws28
    else:
        ws = ws28

    ws = ws.merge(state[["meter_idx", "feeder_level"]], on="meter_idx", how="left")
    ws["ws_med_scaled"] = (ws["ws_med"] / ws["feeder_level"].clip(lower=0.05)).clip(0.0, 10.0).astype(np.float32)
    ws["ws_mean_scaled"] = (ws["ws_mean"] / ws["feeder_level"].clip(lower=0.05)).clip(0.0, 10.0).astype(np.float32)
    ws["ws_slot_ratio"] = (ws["ws_mean_scaled"] / ws["ws_med_scaled"].clip(lower=0.05)).clip(0.2, 5.0).astype(np.float32)

    return state, ws[["meter_idx", "weekday", "slot", "ws_med_scaled", "ws_mean_scaled", "ws_slot_ratio"]]


def build_horizon_frame(
    targets_df: pd.DataFrame,
    state: pd.DataFrame,
    ws: pd.DataFrame,
    cal: pd.DataFrame,
    anchor_date: pd.Timestamp,
) -> pd.DataFrame:
    """Attach anchor state, weekday-slot profiles, and calendar features to target rows."""
    out = targets_df.copy()
    out["horizon_days"] = (out["date"] - anchor_date).dt.days.astype(np.int16)
    out["weekday"] = out["date"].dt.dayofweek.astype(np.int8)

    cal_sub = cal.copy()
    cal_sub["date_ts"] = pd.to_datetime(cal_sub["date"])
    out = out.merge(
        cal_sub.drop(columns=["date", "weekday"]),
        left_on="date",
        right_on="date_ts",
        how="left",
    ).drop(columns=["date_ts"])

    out = out.merge(state, on="meter_idx", how="left")
    out = out.merge(ws, on=["meter_idx", "weekday", "slot"], how="left")

    out["ws_med_scaled"] = out["ws_med_scaled"].fillna(1.0).astype(np.float32)
    out["ws_mean_scaled"] = out["ws_mean_scaled"].fillna(1.0).astype(np.float32)
    out["ws_slot_ratio"] = out["ws_slot_ratio"].fillna(1.0).astype(np.float32)
    return out


def build_training_dataset(
    df: pd.DataFrame,
    daily: pd.DataFrame,
    master: pd.DataFrame,
    clusters: pd.DataFrame,
    anchors: list[pd.Timestamp],
    max_date_excl: pd.Timestamp,
    max_horizon_days: int = 31,
    sample_frac: float = 0.08,
    seed: int = 42,
    dates_sorted: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build leak-free multi-anchor training frame with target_date < max_date_excl."""
    cal = build_calendar_df()
    rng = np.random.default_rng(seed)
    parts = []

    for anchor in anchors:
        end_target = min(anchor + pd.Timedelta(days=max_horizon_days), max_date_excl - pd.Timedelta(days=1))
        if end_target <= anchor:
            continue
        if dates_sorted is not None:
            tgt_raw = _date_slice(df, dates_sorted, anchor + pd.Timedelta(days=1), end_target)
        else:
            tgt_raw = df[(df["date"] > anchor) & (df["date"] <= end_target)]
        tgt = tgt_raw[tgt_raw["kwh"].notna()][["meter_idx", "date", "slot", "kwh"]]
        if tgt.empty:
            continue
        if 0.0 < sample_frac < 1.0:
            keep_mask = rng.random(len(tgt)) < sample_frac
            tgt = tgt.loc[keep_mask]
        if tgt.empty:
            continue

        state, ws = compute_anchor_feeder_state(df, daily, master, clusters, anchor, dates_sorted=dates_sorted)
        frame = build_horizon_frame(tgt, state, ws, cal, anchor)
        frame["y_scaled"] = (frame["kwh"] / frame["feeder_level"].clip(lower=0.05)).clip(0.0, 15.0).astype(np.float32)
        frame["sample_weight"] = frame["feeder_level"].clip(lower=0.05).astype(np.float32)
        parts.append(frame[FEATURE_COLS + ["date", "y_scaled", "sample_weight"]])

    return pd.concat(parts, ignore_index=True)
