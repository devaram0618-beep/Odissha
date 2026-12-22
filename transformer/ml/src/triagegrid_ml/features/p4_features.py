"""Problem 4 feature engineering, fleet loading aggregation, and submission validation."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from triagegrid_ml.features.failure_modes import FAILURE_MODE_RULES

FAILURE_TYPES = {"Breakdown Maintenance", "Corrective Maintenance"}

SPARES_BY_FAILURE_MODE: dict[str, str] = {
    "oil_leakage": "Transformer oil top-up, breather, silica gel & gasket kit",
    "bushing_terminal": "HT/LT bushings, bi-metallic lugs & connector kit",
    "overload_heating": "Load balancing check, tap position & IR thermography",
    "fuse_protection": "HG/DO fuse links, isolator contacts & MCCB check",
    "winding_core": "Megger IR test, winding resistance & oil BDV/DGA kit",
    "lightning_surge": "Lightning arrestor (LA) check & earthing continuity test",
    "other": "General PM kit (oil BDV sample, silica gel & torque check)",
}


def recommend_spares(failure_mode: str, reasons: list[str] | None = None) -> str:
    """Return practical field-crew spares kit suggestion for a scheduled transformer."""
    mode = str(failure_mode or "").strip().lower()
    if mode in SPARES_BY_FAILURE_MODE and mode != "other":
        return SPARES_BY_FAILURE_MODE[mode]
    joined = " ".join(reasons or []).lower()
    if any(k in joined for k in ("oil", "breather", "silica")):
        return SPARES_BY_FAILURE_MODE["oil_leakage"]
    if any(k in joined for k in ("overload", "loading")):
        return SPARES_BY_FAILURE_MODE["overload_heating"]
    return SPARES_BY_FAILURE_MODE["other"]


def parse_kva(equipment_text: object) -> float:
    """Extract numeric kVA rating from equipment_text; return NaN if unavailable."""
    match = re.search(r"(\d+)\s*kva", str(equipment_text).lower())
    return float(match.group(1)) if match else np.nan


def build_p4_notif_features(
    dt_ids: list[str],
    cutoff: pd.Timestamp,
    notif_df: pd.DataFrame,
    vectorizer: TfidfVectorizer | None = None,
    fit_tfidf: bool = False,
) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Compute strictly time-safe features from notifications with malfunct_start < cutoff.

    Leakage guards enforced:
    - Filter rows strictly to malfunct_start < cutoff.
    - Exclude notification_text on any Breakdown/Corrective failure date (L2).
    - Compute prior repair duration and parts_serviced only for records with malfunct_end < cutoff.
    """
    hist = notif_df[notif_df["malfunct_start"] < cutoff].copy()
    rows: list[dict[str, float]] = []
    texts: list[str] = []

    for dt_id in dt_ids:
        sub = hist[hist["dt_maint_id"].astype(str) == str(dt_id)]
        fail_sub = sub[sub["notification_type"].isin(FAILURE_TYPES)]
        prev_sub = sub[sub["notification_type"] == "Preventive Maintenance"]

        def _cnt(df: pd.DataFrame, days: int) -> float:
            if df.empty:
                return 0.0
            return float((df["malfunct_start"] >= cutoff - pd.Timedelta(days=days)).sum())

        fail_dates = set(fail_sub["malfunct_start"])
        safe_notes = sub[~sub["malfunct_start"].isin(fail_dates)] if fail_dates else sub
        joined_text = " ".join(safe_notes["notification_text"].fillna("").astype(str)).lower()
        texts.append(joined_text)

        if "malfunct_end" in fail_sub.columns and not fail_sub.empty:
            end_dt = pd.to_datetime(fail_sub["malfunct_end"], errors="coerce")
            completed = fail_sub[end_dt.notna() & (end_dt < cutoff)]
            if not completed.empty:
                dur_days = (
                    (pd.to_datetime(completed["malfunct_end"]) - completed["malfunct_start"])
                    .dt.total_seconds()
                    / 86400.0
                ).clip(lower=0.0)
                mean_dur_days = float(dur_days.mean())
            else:
                mean_dur_days = 0.0
            parts = " ".join(completed["parts_serviced"].fillna("").astype(str)).lower()
        else:
            mean_dur_days = 0.0
            parts = ""

        kvas = [k for k in (parse_kva(x) for x in sub["equipment_text"].dropna()) if not np.isnan(k)]
        mean_kva = float(np.mean(kvas)) if kvas else 250.0

        decay_fail_90d = (
            float(np.sum(np.exp(-((cutoff - fail_sub["malfunct_start"]).dt.days.clip(lower=0)) / 90.0)))
            if not fail_sub.empty
            else 0.0
        )

        row: dict[str, float] = {
            "total_notifs": float(len(sub)),
            "fail_count_total": float(len(fail_sub)),
            "prev_count_total": float(len(prev_sub)),
            "fail_count_90d": _cnt(fail_sub, 90),
            "fail_count_180d": _cnt(fail_sub, 180),
            "prev_count_180d": _cnt(prev_sub, 180),
            "decay_fail_90d": decay_fail_90d,
            "days_since_any": float((cutoff - sub["malfunct_start"].max()).days) if not sub.empty else 365.0,
            "days_since_fail": float((cutoff - fail_sub["malfunct_start"].max()).days) if not fail_sub.empty else 365.0,
            "days_since_prev": float((cutoff - prev_sub["malfunct_start"].max()).days) if not prev_sub.empty else 365.0,
            "repeat_fail_flag": 1.0 if len(fail_sub) >= 2 else 0.0,
            "prior_dur_days_mean": mean_dur_days,
            "equip_kva": mean_kva,
            "never_seen_before": 1.0 if sub.empty else 0.0,
            "has_oil_part": 1.0 if any(w in parts for w in ("oil", "breather", "silica", "gasket")) else 0.0,
            "has_dss_css": 1.0 if ("dss" in joined_text or "css" in joined_text) else 0.0,
        }
        for mode, kws in FAILURE_MODE_RULES.items():
            row[f"fm_{mode}"] = 1.0 if any(kw in joined_text for kw in kws) else 0.0
        rows.append(row)

    num_df = pd.DataFrame(rows)
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=20, ngram_range=(1, 2), min_df=2)
    if fit_tfidf:
        mat = vectorizer.fit_transform(texts) if any(texts) else np.zeros((len(texts), 0))
    else:
        mat = (
            vectorizer.transform(texts)
            if hasattr(vectorizer, "vocabulary_") and len(vectorizer.vocabulary_) > 0
            else np.zeros((len(texts), 0))
        )
    if mat.shape[1] > 0:
        t_df = pd.DataFrame(mat.toarray(), columns=[f"tfidf_{c}" for c in vectorizer.get_feature_names_out()])
        return pd.concat([num_df, t_df], axis=1), vectorizer
    return num_df, vectorizer


def rule_baseline_p4(feat_df: pd.DataFrame) -> np.ndarray:
    """Transparent heuristic baseline combining prior failure count and recency."""
    fail_norm = np.tanh(feat_df["fail_count_total"] / 2.0)
    recency = np.exp(-feat_df["days_since_fail"] / 180.0)
    return np.clip(0.65 * fail_norm + 0.35 * recency, 0.0, 1.0).to_numpy(dtype=float)


def compute_fleet_loading_summary(
    master_df: pd.DataFrame,
    peak_df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Summarize Track B fleet loading (dt_master + May 2026 peak loading) and feeder hotspots.

    Note: Masked feeder names are returned cleanly aggregated; raw dt_id hashes are excluded from exports.
    """
    joined = peak_df.merge(
        master_df[["dt_loading_key", "dt_id", "feeder_name", "rating_kva"]],
        on="dt_loading_key",
        how="inner",
    )
    band_counts = {str(k): int(v) for k, v in peak_df["persistent_loading_band"].value_counts().to_dict().items()}
    rating_counts = {str(int(k)): int(v) for k, v in master_df["rating_kva"].value_counts().sort_index().items()}

    if not joined.empty:
        dt_max = joined.groupby(["dt_id", "feeder_name", "rating_kva"], as_index=False).agg(
            max_loading_fraction=("loading_fraction", "max"),
            overloaded_days=("persistent_loading_band", lambda s: int((s == "Overloaded").sum())),
        )
        feeder_hotspots = (
            dt_max.groupby("feeder_name", as_index=False)
            .agg(
                matched_dts=("dt_id", "nunique"),
                overloaded_dt_events=("overloaded_days", "sum"),
                dts_ever_overloaded=("overloaded_days", lambda s: int((s > 0).sum())),
                max_loading_fraction=("max_loading_fraction", "max"),
                mean_loading_fraction=("max_loading_fraction", "mean"),
                total_kva=("rating_kva", "sum"),
            )
            .sort_values(
                ["dts_ever_overloaded", "overloaded_dt_events", "max_loading_fraction"],
                ascending=[False, False, False],
            )
            .reset_index(drop=True)
        )
    else:
        feeder_hotspots = pd.DataFrame(
            columns=[
                "feeder_name",
                "matched_dts",
                "overloaded_dt_events",
                "dts_ever_overloaded",
                "max_loading_fraction",
                "mean_loading_fraction",
                "total_kva",
            ]
        )

    time_slots = (
        {str(k): int(v) for k, v in peak_df["time_slot"].value_counts().head(8).to_dict().items()}
        if "time_slot" in peak_df.columns
        else {}
    )

    summary = {
        "master_dt_count": int(master_df["dt_id"].nunique()),
        "master_feeder_count": int(master_df["feeder_name"].nunique()),
        "peak_loading_rows": len(peak_df),
        "peak_unique_loading_keys": int(peak_df["dt_loading_key"].nunique()),
        "joined_master_dt_count": int(joined["dt_id"].nunique()) if not joined.empty else 0,
        "id_overlap_with_maintenance": 0,
        "loading_bands": band_counts,
        "rating_kva_distribution": rating_counts,
        "top_peak_time_slots": time_slots,
        "feeders_with_overloaded_dts": int((feeder_hotspots["dts_ever_overloaded"] > 0).sum())
        if not feeder_hotspots.empty
        else 0,
    }
    return summary, feeder_hotspots


def validate_submission_df(
    sub_df: pd.DataFrame,
    expected_ids: list[str],
) -> list[str]:
    """Validate Stage 2 Problem 4 submission DataFrame against Data Guide p. 12 & p. 14 rules."""
    errors: list[str] = []
    if list(sub_df.columns) != ["dt_maint_id", "failure_score"]:
        errors.append(f"Expected columns ['dt_maint_id', 'failure_score'], got {list(sub_df.columns)}")
        return errors

    expected_set = {str(x) for x in expected_ids}
    if len(sub_df) != len(expected_set):
        errors.append(f"Row count mismatch: got {len(sub_df)}, expected {len(expected_set)}")

    ids = sub_df["dt_maint_id"].astype(str)
    if ids.duplicated().any():
        errors.append(f"Found {int(ids.duplicated().sum())} duplicate dt_maint_id keys")

    missing = expected_set - set(ids)
    extra = set(ids) - expected_set
    if missing:
        errors.append(f"{len(missing)} expected test keys missing")
    if extra:
        errors.append(f"{len(extra)} unexpected test keys present")

    scores = pd.to_numeric(sub_df["failure_score"], errors="coerce")
    if scores.isna().any() or not np.all(np.isfinite(scores.to_numpy(dtype=float))):
        errors.append("failure_score contains NaN or non-finite values")
    elif scores.nunique() != len(sub_df):
        errors.append(f"Scores are not unique: {scores.nunique()} unique of {len(sub_df)}")

    return errors
