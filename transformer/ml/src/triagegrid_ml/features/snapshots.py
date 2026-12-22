"""Time-safe snapshot & label builder with right-censoring guard (FR-002 / ML-T02)."""

from __future__ import annotations

import pandas as pd


def build_snapshots(
    dt_ids: list[str],
    breakdown_events: pd.DataFrame,
    cutoffs: list[pd.Timestamp],
    horizon_days: int,
    max_observed_date: pd.Timestamp,
) -> pd.DataFrame:
    """Build (dt_id, cutoff, label) snapshots with strict right-censoring guard.

    Label y(i, t0) = 1 if a breakdown for DT i falls in (t0, t0 + horizon_days], else 0.
    Cutoffs where t0 + horizon_days > max_observed_date are dropped.
    """
    rows = []
    horizon = pd.Timedelta(days=horizon_days)

    bd_by_dt: dict[str, list[pd.Timestamp]] = {}
    if not breakdown_events.empty:
        for dt_id, grp in breakdown_events.groupby("dt_id"):
            bd_by_dt[str(dt_id)] = sorted(grp["date"].dropna().tolist())

    for t0 in cutoffs:
        if t0 + horizon > max_observed_date:
            continue
        window_end = t0 + horizon
        for dt_id in dt_ids:
            dates = bd_by_dt.get(str(dt_id), [])
            y = int(any(t0 < d <= window_end for d in dates))
            rows.append({"dt_id": str(dt_id), "cutoff": t0, "y": y})

    return pd.DataFrame(rows)
