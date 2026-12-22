#!/usr/bin/env python3
"""Validate <TeamID>_S4_predictions.csv against Data Guide Stage 2 rules (p. 12 & p. 14)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from triagegrid_ml.features.p4_features import validate_submission_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Stage 2 Problem 4 submission CSV")
    parser.add_argument(
        "--submission",
        type=Path,
        default=ROOT / "data" / "artifacts" / "TESTBENCHERS_S4_predictions.csv",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "data" / "raw" / "statement_4" / "test" / "prediction_candidates.parquet",
    )
    args = parser.parse_args()

    if not args.submission.exists():
        print(f"FAIL: Submission file not found: {args.submission}", file=sys.stderr)
        return 1
    if not args.candidates.exists():
        print(f"FAIL: Candidates parquet not found: {args.candidates}", file=sys.stderr)
        return 1

    sub_df = pd.read_csv(args.submission)
    cand_df = pd.read_parquet(args.candidates)
    expected_ids = cand_df["dt_maint_id"].astype(str).tolist()
    errors = validate_submission_df(sub_df, expected_ids)
    if errors:
        print("Submission validation FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"Submission OK: {args.submission.name} ({len(sub_df)} rows, "
        f"{sub_df['failure_score'].nunique()} unique finite scores, "
        f"range [{sub_df['failure_score'].min():.6f}, {sub_df['failure_score'].max():.6f}])"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
