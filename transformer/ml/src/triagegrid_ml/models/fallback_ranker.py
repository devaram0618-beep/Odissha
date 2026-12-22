"""Fallback ranker for unlinked IDs: May 2026 loading %, rating, and feeder."""

from __future__ import annotations

import json

import pandas as pd


def rank_unlinked_candidates(
    dt_master: pd.DataFrame,
    dt_peak_loading: pd.DataFrame,
    candidate_dt_ids: list[str] | None = None,
    cutoff_before: str = "2026-06-01",
    failure_mode_stats: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Rank candidate DTs using only pre-June-1 loading % (May peak / rating), rating, and feeder."""
    cutoff_ts = pd.Timestamp(cutoff_before, tz="UTC")
    load_df = dt_peak_loading.copy()
    if "date" in load_df.columns:
        load_df = load_df[load_df["date"] < cutoff_ts]

    # Aggregate to latest/max May loading per DT
    if not load_df.empty:
        load_agg = load_df.groupby("dt_id", as_index=False)["load_ratio"].max()
    else:
        load_agg = pd.DataFrame(columns=["dt_id", "load_ratio"])

    df = dt_master.copy()
    if candidate_dt_ids is not None:
        cand_set = {str(x) for x in candidate_dt_ids}
        df = df[df["dt_id"].astype(str).isin(cand_set)].copy()

    df = df.merge(load_agg, on="dt_id", how="left")
    df["rating_kva"] = pd.to_numeric(df.get("rating_kva"), errors="coerce")

    # Compute loading percentage: if load_ratio > 2.0 and rating_kva > 0, treat load_ratio as kVA/kW and divide by rating
    def _loading_pct(row) -> float | None:
        val = row.get("load_ratio")
        if pd.isna(val):
            return None
        val_f = float(val)
        rat = row.get("rating_kva")
        if val_f > 2.5 and pd.notna(rat) and float(rat) > 0:
            return val_f / float(rat)
        return val_f

    df["loading_pct"] = df.apply(_loading_pct, axis=1)
    df["loading_missing"] = df["loading_pct"].isna()

    # Feeder-level mean loading (captures feeder stress when individual loading is missing)
    if "feeder" in df.columns:
        feeder_mean = df.groupby("feeder")["loading_pct"].transform("mean").fillna(0.0)
    else:
        feeder_mean = pd.Series(0.0, index=df.index)

    eff_load = df["loading_pct"].fillna(feeder_mean)
    rating_norm = df["rating_kva"].fillna(df["rating_kva"].median() if df["rating_kva"].notna().any() else 100.0)
    # Higher loading % and higher capacity (more consumers impacted) rank higher; deterministic tie-break
    df["risk_score"] = (0.75 * eff_load + 0.15 * feeder_mean + 0.10 * (rating_norm / (rating_norm.max() or 1.0))).clip(0.0, 1.0)
    df = df.sort_values(["risk_score", "dt_id"], ascending=[False, True]).reset_index(drop=True)
    df["rank"] = df.index + 1
    n = len(df)
    df["risk_percentile"] = 100.0 * (n - df["rank"] + 1) / n if n > 0 else 0.0
    df["confidence_flag"] = df["loading_missing"].map(lambda m: "low_confidence" if m else "ok")

    top_mode = (
        max(failure_mode_stats.items(), key=lambda kv: kv[1]["count"])[0]
        if failure_mode_stats
        else "unknown"
    )
    reasons_list = []
    for _, r in df.iterrows():
        rs = []
        if pd.notna(r["loading_pct"]):
            rs.append(f"May 2026 loading={r['loading_pct']:.2f}")
        else:
            rs.append("May 2026 loading missing (feeder proxy used)")
        if pd.notna(r.get("rating_kva")):
            rs.append(f"rating={int(r['rating_kva'])} kVA")
        rs.append(f"fleet top failure mode={top_mode}")
        reasons_list.append(json.dumps(rs))

    df["reasons"] = reasons_list
    df["model_label"] = "unlinked_loading_rating_feeder_fallback"
    return df[["dt_id", "rank", "risk_score", "risk_percentile", "confidence_flag", "reasons", "model_label"]]
