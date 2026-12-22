"""Odisha holiday and festival calendar features for 2025-2026."""

from __future__ import annotations

import datetime as dt
import numpy as np
import pandas as pd


# Verified Odisha Government & major festival dates (Oct 2025 - Nov 2026)
FESTIVALS: dict[str, list[str]] = {
    "durga_puja": [
        "2025-09-29", "2025-09-30", "2025-10-01", "2025-10-02",
        "2026-10-17", "2026-10-18", "2026-10-19", "2026-10-20",
    ],
    "diwali": ["2025-10-20", "2025-10-21", "2026-11-08"],
    "kumar_purnima": ["2025-10-07", "2026-10-25"],
    "holi": ["2026-03-04"],
    "raja": ["2026-06-14", "2026-06-15", "2026-06-16"],
    "rath_yatra": ["2026-07-16"],
    "nuakhai": ["2026-09-15", "2026-09-16"],
    "public_holiday": [
        "2025-10-02", "2025-12-25",
        "2026-01-26", "2026-04-01", "2026-04-14", "2026-05-01",
        "2026-08-15", "2026-10-02",
    ],
}

# 2025 festival dates to mask when building the October 2025 weekday prior
OCT_2025_FESTIVAL_DATES = {
    dt.date(2025, 9, 29), dt.date(2025, 9, 30),
    dt.date(2025, 10, 1), dt.date(2025, 10, 2),
    dt.date(2025, 10, 7),
    dt.date(2025, 10, 20), dt.date(2025, 10, 21),
}


def build_calendar_df(start_date: str = "2025-09-25", end_date: str = "2026-11-15") -> pd.DataFrame:
    """Build daily Odisha calendar and festival-offset features."""
    dates = pd.date_range(start_date, end_date, freq="D")
    cal = pd.DataFrame({"date": dates.date})
    cal["weekday"] = dates.dayofweek.astype(np.int8)
    cal["is_weekend"] = (cal["weekday"] >= 5).astype(np.int8)

    all_fest_dates: set[dt.date] = set()
    parsed: dict[str, np.ndarray] = {}
    for name, date_strs in FESTIVALS.items():
        d_list = sorted(dt.date.fromisoformat(s) for s in date_strs)
        parsed[name] = np.array([d.toordinal() for d in d_list], dtype=np.int32)
        all_fest_dates.update(d_list)
        cal[f"is_{name}"] = cal["date"].isin(d_list).astype(np.int8)

    cal["is_any_festival"] = cal["date"].isin(all_fest_dates).astype(np.int8)

    # Bridge holiday: weekday sandwiched between a holiday/weekend and another holiday/weekend
    off_day = (cal["is_weekend"] == 1) | (cal["is_any_festival"] == 1)
    cal["is_bridge"] = (
        (~off_day) & off_day.shift(1, fill_value=False) & off_day.shift(-1, fill_value=False)
    ).astype(np.int8)

    ordinals = np.array([d.toordinal() for d in cal["date"]], dtype=np.int32)
    all_ord = np.array(sorted(d.toordinal() for d in all_fest_dates), dtype=np.int32)

    # Days to next / since last overall festival (clipped to [-30, 30])
    idx_next = np.searchsorted(all_ord, ordinals, side="left")
    days_to = np.where(idx_next < len(all_ord), all_ord[np.minimum(idx_next, len(all_ord) - 1)] - ordinals, 60)
    idx_prev = np.searchsorted(all_ord, ordinals, side="right") - 1
    days_since = np.where(idx_prev >= 0, ordinals - all_ord[np.maximum(idx_prev, 0)], 60)

    cal["days_to_festival"] = np.clip(days_to, 0, 45).astype(np.int16)
    cal["days_since_festival"] = np.clip(days_since, 0, 45).astype(np.int16)
    cal["is_festival_eve"] = (cal["days_to_festival"] == 1).astype(np.int8)
    cal["is_festival_post"] = (cal["days_since_festival"] == 1).astype(np.int8)

    # Per-major-festival proximity for Durga Puja & Diwali
    for major in ("durga_puja", "diwali"):
        m_ord = parsed[major]
        i_n = np.searchsorted(m_ord, ordinals, side="left")
        d_to = np.where(i_n < len(m_ord), m_ord[np.minimum(i_n, len(m_ord) - 1)] - ordinals, 90)
        i_p = np.searchsorted(m_ord, ordinals, side="right") - 1
        d_since = np.where(i_p >= 0, ordinals - m_ord[np.maximum(i_p, 0)], 90)
        cal[f"days_to_{major}"] = np.clip(d_to, 0, 60).astype(np.int16)
        cal[f"days_since_{major}"] = np.clip(d_since, 0, 60).astype(np.int16)

    return cal
