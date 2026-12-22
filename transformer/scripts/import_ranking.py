#!/usr/bin/env python3
"""Import a ranking CSV/JSON file into the local FastAPI backend (Section 18)."""

from __future__ import annotations

import argparse
import os

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description="Import ranking file into TriageGrid backend")
    parser.add_argument("--file", required=True, help="Path to ranking.csv or ranking.json")
    parser.add_argument("--url", default=os.getenv("TG_BACKEND_URL", "http://127.0.0.1:8000/api/v1"))
    parser.add_argument("--model-version", default="v1")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--cutoff", default="2026-12-01")
    args = parser.parse_args()

    with httpx.Client(trust_env=False, timeout=30.0) as client:
        resp = client.post(
            f"{args.url}/ranking/import",
            json={
                "file_path": args.file,
                "model_version": args.model_version,
                "horizon_months": args.horizon,
                "data_cutoff": args.cutoff,
            },
        )
    print(resp.status_code, resp.text)
    return 0 if resp.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
