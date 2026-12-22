#!/usr/bin/env python3
"""Day-1 Data Probe (P0-06) on Problem 4 parquet files in data/raw/statement_4/."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from triagegrid_ml.features.failure_modes import (
    diagnose_id_linkage,
    summarize_failure_modes,
)


def main() -> None:
    base = ROOT / "data" / "raw" / "statement_4"
    master = pd.read_parquet(base / "reference" / "dt_master.parquet")
    peak = pd.read_parquet(base / "reference" / "dt_peak_loading_2026_05.parquet")
    train_n = pd.read_parquet(base / "train" / "maintenance_notifications.parquet")
    val_n = pd.read_parquet(base / "val" / "maintenance_notifications.parquet")
    cand = pd.read_parquet(base / "test" / "prediction_candidates.parquet")

    all_n = pd.concat([train_n.assign(split="train"), val_n.assign(split="val")], ignore_index=True)

    c_ids = set(cand["dt_maint_id"].dropna().astype(str))
    n_ids = set(all_n["dt_maint_id"].dropna().astype(str))

    linkage_dt_id = diagnose_id_linkage(master["dt_id"].tolist(), list(n_ids))
    linkage_lkey = diagnose_id_linkage(master["dt_loading_key"].tolist(), list(n_ids))

    # Check dt_name overlap with functional_location_text (substring/exact)
    master_names = {str(x).strip().lower() for x in master["dt_name"].dropna() if len(str(x).strip()) >= 4}
    loc_texts = all_n["functional_location_text"].dropna().astype(str).str.lower().tolist()
    name_hits = sum(1 for loc in loc_texts if any(nm in loc for nm in master_names))

    fm = summarize_failure_modes(all_n.rename(columns={"notification_text": "text"}))

    print("=== SHAPES ===")
    print("dt_master:", master.shape, "| unique dt_id:", master["dt_id"].nunique(), "| unique dt_loading_key:", master["dt_loading_key"].nunique())
    print("dt_peak_loading_2026_05:", peak.shape, "| unique dt_loading_key:", peak["dt_loading_key"].nunique())
    print("peak joined to master:", len(set(peak["dt_loading_key"]) & set(master["dt_loading_key"])))
    print("train_notif:", train_n.shape, "| val_notif:", val_n.shape, "| candidates:", cand.shape)
    print("candidates seen in train+val:", len(c_ids & n_ids), "of", len(c_ids))

    print("\n=== NOTIFICATION TYPES ===")
    print(all_n.groupby(["split", "notification_type"]).size())

    print("\n=== DATE RANGES (malfunct_start) ===")
    print(all_n.groupby("split")["malfunct_start"].agg(["min", "max", "count"]))

    print("\n=== ID LINKAGE ===")
    print("dt_id vs dt_maint_id:", linkage_dt_id.note)
    print("dt_loading_key vs dt_maint_id:", linkage_lkey.note)
    print("functional_location_text containing master dt_name:", name_hits, "of", len(loc_texts))

    print("\n=== FAILURE MODES (train+val notification_text) ===")
    for k, v in fm.items():
        print(f"  {k}: {v['count']} ({v['share']*100:.1f}%)")

    print("\n=== PEAK LOADING BANDS ===")
    print(peak["persistent_loading_band"].value_counts(dropna=False))

    print("\n=== PARTS SERVICED ===")
    print(all_n["parts_serviced"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
