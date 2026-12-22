"""Cleaning flags (outage, stuck meter, spike, level shift) and leak-free feeder clustering."""

from __future__ import annotations

import os
import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def flag_and_clean_survey(
    survey_dir: str,
    interim_dir: str,
    n_meters: int,
    outage_v_thr: float = 10.0,
    outage_kwh_thr: float = 0.001,
    stuck_slots: int = 12,
    spike_mad_k: float = 6.0,
    batch_size: int = 150,
) -> tuple[str, str, str]:
    """Flag outages, stuck meters, spikes, and level shifts in feeder batches."""
    flagged_dir = os.path.join(interim_dir, "survey_flagged")
    os.makedirs(flagged_dir, exist_ok=True)
    daily_flags_out = os.path.join(interim_dir, "daily_flags.parquet")
    daily_stats_out = os.path.join(interim_dir, "daily_stats.parquet")

    src_glob = os.path.join(survey_dir, "*.parquet").replace("\\", "/")
    con = duckdb.connect()
    con.sql("SET threads TO 2;")

    daily_flag_parts = []
    daily_stat_parts = []

    for b_idx, start_id in enumerate(range(0, n_meters, batch_size)):
        end_id = start_id + batch_size - 1
        df = con.sql(
            f"""
            SELECT meter_idx, INTERVAL_END_TIME, date, slot, kwh, v_mean, i_mean, thd_v, term_temp
            FROM read_parquet('{src_glob}')
            WHERE meter_idx BETWEEN {start_id} AND {end_id}
            ORDER BY meter_idx, INTERVAL_END_TIME
            """
        ).df()
        if df.empty:
            continue

        df["date"] = pd.to_datetime(df["date"])
        df["weekday"] = df["date"].dt.dayofweek.astype(np.int8)

        # 1. Outage: near-zero import and near-zero voltage
        df["is_outage"] = (
            (df["kwh"] <= outage_kwh_thr) & (df["v_mean"] < outage_v_thr)
        ).astype(np.int8)

        # 2. Stuck meter: identical positive kwh repeated for >= stuck_slots consecutive readings
        same_prev = (
            (df["meter_idx"] == df["meter_idx"].shift(1))
            & (df["kwh"] == df["kwh"].shift(1))
            & (df["kwh"] > outage_kwh_thr)
        )
        run_id = (~same_prev).cumsum()
        run_len = same_prev.groupby(run_id).transform("sum") + 1
        df["is_stuck"] = (same_prev & (run_len >= stuck_slots)).astype(np.int8)

        # 3. Spike: > K MADs from feeder's non-outage weekday-slot median
        valid = (df["is_outage"] == 0) & (df["is_stuck"] == 0) & df["kwh"].notna()
        key = (df["meter_idx"].astype(np.int32) * 7 + df["weekday"].astype(np.int32)) * 96 + df["slot"].astype(np.int32)
        ws_med_map = df.loc[valid, "kwh"].groupby(key[valid]).median()
        ws_med_vals = key[valid].map(ws_med_map).astype(np.float32).values

        abs_dev = np.abs(df.loc[valid, "kwh"].values - ws_med_vals)
        abs_dev_s = pd.Series(abs_dev, index=df.index[valid])
        feeder_mad_map = abs_dev_s.groupby(df.loc[valid, "meter_idx"]).median().clip(lower=0.05)
        feeder_mad_vals = df.loc[valid, "meter_idx"].map(feeder_mad_map).astype(np.float32).values

        df["is_spike"] = np.int8(0)
        df.loc[valid, "is_spike"] = (abs_dev > (spike_mad_k * 1.4826 * feeder_mad_vals)).astype(np.int8)

        is_bad = (df["is_outage"] == 1) | (df["is_stuck"] == 1) | (df["is_spike"] == 1)
        df["kwh_clean"] = np.where(is_bad, np.nan, df["kwh"]).astype(np.float32)

        # Daily flags & daily stats for this batch
        d_agg = (
            df.groupby(["meter_idx", "date"], as_index=False)
            .agg(
                slots_present=("kwh", "count"),
                outage_slots=("is_outage", "sum"),
                stuck_slots=("is_stuck", "sum"),
                spike_slots=("is_spike", "sum"),
                kwh_clean_mean=("kwh_clean", "mean"),
                kwh_raw_mean=("kwh", "mean"),
                v_mean=("v_mean", "mean"),
                i_mean=("i_mean", "mean"),
                thd_v=("thd_v", "mean"),
                term_temp=("term_temp", "mean"),
                outage_rate=("is_outage", "mean"),
            )
            .sort_values(["meter_idx", "date"])
            .reset_index(drop=True)
        )
        roll7 = d_agg.groupby("meter_idx")["kwh_clean_mean"].transform(lambda s: s.rolling(7, min_periods=3).mean())
        roll7_prev = d_agg.groupby("meter_idx")["kwh_clean_mean"].transform(lambda s: s.shift(7).rolling(7, min_periods=3).mean())
        rel_jump = np.abs(roll7 - roll7_prev) / roll7_prev.clip(lower=0.05)
        d_agg["is_level_shift"] = (rel_jump > 0.60).fillna(False).astype(np.int8)
        d_agg["is_long_gap"] = (d_agg["slots_present"] < 48).astype(np.int8)

        daily_flag_parts.append(
            d_agg[["meter_idx", "date", "slots_present", "outage_slots", "stuck_slots", "spike_slots", "kwh_clean_mean", "kwh_raw_mean", "is_level_shift", "is_long_gap"]]
        )
        daily_stat_parts.append(
            d_agg[["meter_idx", "date", "kwh_clean_mean", "v_mean", "i_mean", "thd_v", "term_temp", "outage_rate"]]
        )

        # Keep only lightweight columns needed for features/backtest
        keep_cols = ["meter_idx", "INTERVAL_END_TIME", "date", "weekday", "slot", "kwh", "kwh_clean", "is_outage"]
        df[keep_cols].to_parquet(os.path.join(flagged_dir, f"batch_{b_idx:02d}.parquet"), index=False)

    con.close()
    pd.concat(daily_flag_parts, ignore_index=True).to_parquet(daily_flags_out, index=False)
    pd.concat(daily_stat_parts, ignore_index=True).to_parquet(daily_stats_out, index=False)
    return flagged_dir, daily_flags_out, daily_stats_out


def cluster_feeders(
    df: pd.DataFrame,
    cutoff_date: str,
    n_clusters: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute leak-free, canonically ordered k-means feeder clusters up to cutoff_date."""
    sub = df[(df["date"] <= pd.Timestamp(cutoff_date)) & df["kwh_clean"].notna()]
    counts = sub.groupby("meter_idx")["kwh_clean"].count()
    prof = sub.groupby(["meter_idx", "slot"])["kwh_clean"].mean().unstack(fill_value=0.0)
    for s in range(96):
        if s not in prof.columns:
            prof[s] = 0.0
    prof = prof[range(96)]
    row_mean = prof.mean(axis=1).replace(0, 1.0)
    norm_prof = prof.div(row_mean, axis=0).fillna(1.0).clip(0.0, 4.0)

    # Fit centroids only on well-observed feeders (>= 96 clean slots), then assign all feeders
    well_obs = norm_prof.index.isin(counts[counts >= 96].index)
    fit_data = norm_prof.loc[well_obs].values if well_obs.sum() >= n_clusters else norm_prof.values
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km.fit(fit_data)
    raw_labels = km.predict(norm_prof.values)

    # Canonical ordering by evening-peak ratio (slots 72..88) so cluster IDs stay consistent across folds
    evening_score = km.cluster_centers_[:, 72:88].mean(axis=1)
    order = np.argsort(evening_score)
    remap = {int(old): int(new) for new, old in enumerate(order)}
    labels = np.array([remap[int(l)] for l in raw_labels], dtype=np.int8)
    return pd.DataFrame({"meter_idx": norm_prof.index.astype(np.int16), "feeder_cluster": labels})
