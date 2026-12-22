"""Time-safe feature builders for history, loading, and work notes (FR-003..FR-005)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_history_features(
    dt_id: str,
    cutoff: pd.Timestamp,
    maintenance_events: pd.DataFrame,
    breakdown_events: pd.DataFrame,
) -> dict[str, float]:
    """Compute maintenance-history features strictly from records dated < cutoff (L1)."""
    m_sub = maintenance_events[
        (maintenance_events["dt_id"] == dt_id) & (maintenance_events["date"] < cutoff)
    ]
    b_sub = breakdown_events[
        (breakdown_events["dt_id"] == dt_id) & (breakdown_events["date"] < cutoff)
    ]

    def _count_days(df: pd.DataFrame, days: int) -> float:
        if df.empty:
            return 0.0
        start = cutoff - pd.Timedelta(days=days)
        return float((df["date"] >= start).sum())

    days_since_maint = (
        float((cutoff - m_sub["date"].max()).days) if not m_sub.empty else -1.0
    )
    days_since_bd = (
        float((cutoff - b_sub["date"].max()).days) if not b_sub.empty else -1.0
    )

    corrective_365d = (
        float(((m_sub["date"] >= (cutoff - pd.Timedelta(days=365))) & (m_sub["event_type"] == "corrective")).sum())
        if not m_sub.empty and "event_type" in m_sub.columns
        else 0.0
    )
    preventive_365d = (
        float(((m_sub["date"] >= (cutoff - pd.Timedelta(days=365))) & (m_sub["event_type"] == "preventive")).sum())
        if not m_sub.empty and "event_type" in m_sub.columns
        else 0.0
    )

    return {
        "maint_count_90d": _count_days(m_sub, 90),
        "maint_count_180d": _count_days(m_sub, 180),
        "maint_count_365d": _count_days(m_sub, 365),
        "corrective_count_365d": corrective_365d,
        "preventive_count_365d": preventive_365d,
        "days_since_last_maint": days_since_maint,
        "maint_missing": 1.0 if m_sub.empty else 0.0,
        "prior_breakdowns": float(len(b_sub)),
        "days_since_last_bd": days_since_bd,
        "repeat_failure_flag": 1.0 if len(b_sub) >= 2 else 0.0,
    }


def compute_loading_features(
    dt_id: str,
    cutoff: pd.Timestamp,
    loading_obs: pd.DataFrame,
    lookback_days: int = 180,
) -> dict[str, float]:
    """Compute loading features strictly from observations dated < cutoff (L1)."""
    start = cutoff - pd.Timedelta(days=lookback_days)
    l_sub = loading_obs[
        (loading_obs["dt_id"] == dt_id)
        & (loading_obs["date"] < cutoff)
        & (loading_obs["date"] >= start)
    ].sort_values("date")

    if l_sub.empty or l_sub["load_ratio"].dropna().empty:
        return {
            "load_mean": 0.0,
            "load_p95": 0.0,
            "load_peak": 0.0,
            "load_overload_frac": 0.0,
            "load_factor": 0.0,
            "load_trend": 0.0,
            "load_missing": 1.0,
        }

    vals = l_sub["load_ratio"].dropna().clip(lower=0.0, upper=3.0).to_numpy(dtype=float)
    peak = float(np.max(vals))
    mean = float(np.mean(vals))
    p95 = float(np.percentile(vals, 95))
    overload_frac = float(np.mean(vals > 1.0))
    load_factor = (mean / peak) if peak > 0 else 0.0
    trend = float(vals[-1] - vals[0]) if len(vals) >= 2 else 0.0

    return {
        "load_mean": mean,
        "load_p95": p95,
        "load_peak": peak,
        "load_overload_frac": overload_frac,
        "load_factor": load_factor,
        "load_trend": trend,
        "load_missing": 0.0,
    }


def collect_safe_notes_text(
    dt_id: str,
    cutoff: pd.Timestamp,
    work_notes: pd.DataFrame,
    breakdown_events: pd.DataFrame,
    keywords: list[str],
) -> tuple[str, dict[str, float]]:
    """Collect work notes strictly < cutoff and NOT on a breakdown date (L1, L2)."""
    bd_dates = set(
        breakdown_events[
            (breakdown_events["dt_id"] == dt_id) & (breakdown_events["date"] < cutoff)
        ]["date"]
    )
    n_sub = work_notes[
        (work_notes["dt_id"] == dt_id) & (work_notes["date"] < cutoff)
    ]
    if bd_dates and not n_sub.empty:
        n_sub = n_sub[~n_sub["date"].isin(bd_dates)]

    joined = " ".join(n_sub["text"].astype(str).tolist()) if not n_sub.empty else ""
    feats: dict[str, float] = {
        "note_count": float(len(n_sub)),
        "note_len": float(len(joined)),
    }
    for kw in keywords:
        feats[f"kw_{kw}"] = 1.0 if kw in joined else 0.0
    return joined, feats
