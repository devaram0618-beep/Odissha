#!/usr/bin/env python3
"""Reset demo state: archive SQLite DB and clear live/replay telemetry & alerts (P8-04)."""

from __future__ import annotations

import os
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def main() -> int:
    default_db = Path(__file__).resolve().parents[1] / "data" / "triagegrid.db"
    db_path = Path(os.getenv("TG_DB_PATH", str(default_db)))
    if not db_path.exists():
        print(f"No database at {db_path}; nothing to reset.")
        return 0

    archive_dir = db_path.parent / "artifacts" / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = archive_dir / f"triagegrid_{stamp}.db"
    shutil.copy2(db_path, backup)
    print(f"Archived DB to {backup}")

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DELETE FROM telemetry;")
        conn.execute("DELETE FROM stress_summary;")
        conn.execute("DELETE FROM alert_event;")
        conn.commit()
    finally:
        conn.close()
    print("Cleared telemetry, stress_summary, and alert_event tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
