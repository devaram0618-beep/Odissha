#!/usr/bin/env python3
"""Export telemetry, stress summaries, and calibration runs to CSV (Section 12.3 & P7-05)."""

from __future__ import annotations

import csv
import os
import sqlite3
from pathlib import Path


def export_table(conn: sqlite3.Connection, table: str, out_dir: Path) -> Path:
    cur = conn.execute(f"SELECT * FROM {table};")
    cols = [d[0] for d in cur.description]
    out_path = out_dir / f"{table}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(cur.fetchall())
    return out_path


def main() -> int:
    default_db = Path(__file__).resolve().parents[1] / "data" / "triagegrid.db"
    db_path = Path(os.getenv("TG_DB_PATH", str(default_db)))
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return 1

    out_dir = db_path.parent / "artifacts" / "evidence"
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        for table in ("telemetry", "stress_summary", "alert_event", "calibration_run"):
            p = export_table(conn, table, out_dir)
            print(f"Exported {p}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
