"""Configurable schema adapter for Problem 4 official tables (FR-001 / ML-T01)."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml


class SchemaValidationError(ValueError):
    """Structured schema error naming file, column, and reason."""


@dataclass(frozen=True)
class CanonicalDataset:
    dt_asset: pd.DataFrame
    maintenance_event: pd.DataFrame
    work_note: pd.DataFrame
    loading_obs: pd.DataFrame
    breakdown_event: pd.DataFrame
    unmatched_notifications: int = 0


def normalize_text(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = unicodedata.normalize("NFKC", str(val)).lower()
    return " ".join(s.split())


def _load_csv_mapped(
    raw_dir: Path,
    entity_name: str,
    spec: dict,
    date_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    file_path = raw_dir / spec["file"]
    if not file_path.exists():
        raise SchemaValidationError(f"{entity_name}: missing file {file_path}")

    df = pd.read_csv(file_path)
    col_map: dict[str, str] = spec.get("columns", {})
    rename_map = {src: canon for canon, src in col_map.items() if src in df.columns}
    df = df.rename(columns=rename_map)

    for req_col in spec.get("required", []):
        if req_col not in df.columns:
            raise SchemaValidationError(
                f"{file_path.name}: missing required column '{req_col}'"
            )

    for dc in date_cols:
        if dc in df.columns:
            parsed = pd.to_datetime(df[dc], errors="coerce", utc=True)
            bad = parsed.isna() & df[dc].notna()
            if bad.any():
                first_bad = int(bad.idxmax()) + 2
                raise SchemaValidationError(
                    f"{file_path.name}: invalid date in column '{dc}' at row {first_bad}"
                )
            df[dc] = parsed

    return df.drop_duplicates().reset_index(drop=True)


def load_canonical_dataset(raw_dir: Path, schema_map_path: Path) -> CanonicalDataset:
    """Load official 3-table Problem 4 schema into canonical entities.

    Handles the Applicant Guide p. 17 reality:
    - dt_master & dt_peak_loading join on dt_id (masked transformer name).
    - maintenance_notifications uses its own record_dt_id; only exact/case-insensitive
      matches to dt_master are linked, and unmatched rows are counted honestly without
      fabricating joins.
    """
    cfg = yaml.safe_load(schema_map_path.read_text(encoding="utf-8"))
    entities = cfg["entities"]

    dt_master = _load_csv_mapped(raw_dir, "dt_master", entities["dt_master"])
    dt_master["dt_id"] = dt_master["dt_id"].astype(str)

    peak_df = _load_csv_mapped(
        raw_dir, "dt_peak_loading", entities["dt_peak_loading"], date_cols=("date",)
    )
    peak_df["dt_id"] = peak_df["dt_id"].astype(str)
    if "date" not in peak_df.columns:
        peak_df["date"] = pd.Timestamp("2026-05-31", tz="UTC")
    if "load_ratio" not in peak_df.columns and "peak_loading" in peak_df.columns:
        peak_df["load_ratio"] = pd.to_numeric(peak_df["peak_loading"], errors="coerce")

    notif_df = _load_csv_mapped(
        raw_dir,
        "maintenance_notifications",
        entities["maintenance_notifications"],
        date_cols=("notif_date",),
    )
    notif_df["record_dt_id_norm"] = notif_df["record_dt_id"].astype(str).str.strip().str.lower()
    master_lookup = {d.strip().lower(): d for d in dt_master["dt_id"].tolist()}
    notif_df["dt_id"] = notif_df["record_dt_id_norm"].map(master_lookup)
    unmatched_count = int(notif_df["dt_id"].isna().sum())

    linked_notif = notif_df.dropna(subset=["dt_id"]).copy()
    linked_notif["date"] = linked_notif["notif_date"]
    linked_notif["event_type"] = linked_notif["notif_type"].astype(str).str.strip().str.lower()
    linked_notif["text"] = linked_notif["work_notes"].map(normalize_text)

    maint = linked_notif[["dt_id", "date", "event_type"]].copy()
    notes = linked_notif[["dt_id", "date", "text"]].copy()
    breakdowns = linked_notif[linked_notif["event_type"] == "breakdown"][["dt_id", "date"]].copy()

    return CanonicalDataset(
        dt_asset=dt_master,
        maintenance_event=maint,
        work_note=notes,
        loading_obs=peak_df,
        breakdown_event=breakdowns,
        unmatched_notifications=unmatched_count,
    )
