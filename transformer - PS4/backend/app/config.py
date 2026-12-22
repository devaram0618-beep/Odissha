"""Backend configuration from environment variables (Section 11.3)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables (never hardcoded)."""

    api_key: str
    db_path: str
    log_level: str
    ranking_dir: str
    stale_seconds: int
    persistence_seconds: int = 30


def get_settings() -> Settings:
    """Read settings dynamically from environment variables."""
    default_db = str(_REPO_ROOT / "data" / "triagegrid.db")
    default_ranking_dir = str(_REPO_ROOT / "data" / "artifacts")
    return Settings(
        api_key=os.getenv("TG_API_KEY", "change-me-local-dev-key"),
        db_path=os.getenv("TG_DB_PATH", default_db),
        log_level=os.getenv("TG_LOG_LEVEL", "INFO"),
        ranking_dir=os.getenv("TG_RANKING_DIR", default_ranking_dir),
        stale_seconds=int(os.getenv("TG_STALE_SECONDS", "15")),
    )
