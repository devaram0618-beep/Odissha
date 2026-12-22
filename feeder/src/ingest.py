"""Data ingestion, deduplication, and compact monthly Parquet storage using DuckDB."""

from __future__ import annotations

import glob
import os
import duckdb
import pandas as pd


def run_ingest(raw_dir: str, interim_dir: str) -> tuple[str, str]:
    """Ingest train/val Parquet files month-by-month into compact deduplicated Parquet."""
    os.makedirs(interim_dir, exist_ok=True)
    monthly_out_dir = os.path.join(interim_dir, "survey_monthly")
    os.makedirs(monthly_out_dir, exist_ok=True)
    master_out = os.path.join(interim_dir, "feeder_master.parquet")

    master_src = os.path.join(raw_dir, "reference", "feeder_master.parquet")
    master = pd.read_parquet(master_src)
    master = master.drop_duplicates(subset=["METER_CODE"]).reset_index(drop=True)
    master["meter_idx"] = master.index.astype("int16")
    for col in ("circle", "division", "substation"):
        master[f"{col}_id"] = master[col].astype("category").cat.codes.astype("int16")
    master.to_parquet(master_out, index=False)

    train_files = sorted(glob.glob(os.path.join(raw_dir, "train", "feeder_load_survey", "*.parquet")))
    val_files = sorted(glob.glob(os.path.join(raw_dir, "val", "feeder_load_survey", "*.parquet")))
    all_files = train_files + val_files

    con = duckdb.connect()
    con.sql("SET threads TO 2;")
    con.sql("SET preserve_insertion_order = false;")
    master_sql = master_out.replace("\\", "/")

    for src in all_files:
        fname = os.path.basename(src)
        dest = os.path.join(monthly_out_dir, fname)
        if os.path.exists(dest):
            continue
        src_sql = src.replace("\\", "/")
        dest_sql = dest.replace("\\", "/")
        query = f"""
        COPY (
            SELECT
                m.meter_idx,
                s.INTERVAL_END_TIME,
                CAST(s.INTERVAL_END_TIME - INTERVAL '15 minutes' AS DATE) AS date,
                CAST(
                    EXTRACT(HOUR FROM (s.INTERVAL_END_TIME - INTERVAL '15 minutes')) * 4
                    + FLOOR(EXTRACT(MINUTE FROM (s.INTERVAL_END_TIME - INTERVAL '15 minutes')) / 15)
                    AS TINYINT
                ) AS slot,
                CAST(s."Int-kWh-I" AS FLOAT) AS kwh,
                CAST((s.VR + s.VY + s.VB) / 3.0 AS FLOAT) AS v_mean,
                CAST((s.IR + s.IY + s.IB) / 3.0 AS FLOAT) AS i_mean,
                CAST((s."THD-VR" + s."THD-VY" + s."THD-VB") / 3.0 AS FLOAT) AS thd_v,
                CAST(s.TermTemp AS FLOAT) AS term_temp
            FROM (
                SELECT
                    METER_CODE,
                    INTERVAL_END_TIME,
                    "Int-kWh-I",
                    VR, VY, VB,
                    IR, IY, IB,
                    "THD-VR", "THD-VY", "THD-VB",
                    TermTemp
                FROM read_parquet('{src_sql}')
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY METER_CODE, INTERVAL_END_TIME
                    ORDER BY INTERVAL_END_TIME
                ) = 1
            ) s
            INNER JOIN read_parquet('{master_sql}') m
                ON s.METER_CODE = m.METER_CODE
            WHERE CAST(s.INTERVAL_END_TIME - INTERVAL '15 minutes' AS DATE)
                BETWEEN DATE '2025-10-01' AND DATE '2026-09-30'
        ) TO '{dest_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
        con.sql(query)

    con.close()
    return monthly_out_dir, master_out
