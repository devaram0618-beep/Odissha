#!/usr/bin/env python3
"""Pre-commit data-leak guard (P0-08 / REPO-T01).

Blocks staged files under data/, secret files (.env), binary artifacts (*.db, *.joblib),
and large CSV/tabular files (> 100 KB).
"""

from __future__ import annotations

import os
import sys

MAX_CSV_BYTES = 100 * 1024
ALLOWED_CSV_PATHS = {"hardware/bom.csv"}
BLOCKED_EXTENSIONS = {".db", ".sqlite", ".sqlite3", ".joblib", ".parquet", ".xlsx", ".xls"}


def check_files(paths: list[str]) -> list[str]:
    errors: list[str] = []
    for raw_path in paths:
        norm = raw_path.replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if norm.startswith("data/") or "/data/" in norm:
            errors.append(f"BLOCKED (data directory): {raw_path}")
            continue
        basename = os.path.basename(norm)
        if basename == ".env" or (basename.startswith(".env.") and basename != ".env.example"):
            errors.append(f"BLOCKED (secret env file): {raw_path}")
            continue
        _, ext = os.path.splitext(basename.lower())
        if ext in BLOCKED_EXTENSIONS:
            errors.append(f"BLOCKED (forbidden artifact extension {ext}): {raw_path}")
            continue
        if ext == ".csv" and norm not in ALLOWED_CSV_PATHS:
            if os.path.exists(raw_path) and os.path.getsize(raw_path) > MAX_CSV_BYTES:
                errors.append(f"BLOCKED (large CSV > 100 KB): {raw_path}")
            elif not norm.startswith(("ml/tests/", "backend/tests/", "tests/")):
                errors.append(f"BLOCKED (CSV outside allowed test/BOM paths): {raw_path}")
    return errors


def main(argv: list[str]) -> int:
    errors = check_files(argv[1:])
    if errors:
        print("TriageGrid data-guard check failed (REPO-T01):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
