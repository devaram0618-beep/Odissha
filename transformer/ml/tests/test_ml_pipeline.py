"""ML pipeline tests aligned with official 3-table Problem 4 schema (Applicant Guide p. 17)."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml
from triagegrid_ml.adapter.loader import SchemaValidationError, load_canonical_dataset
from triagegrid_ml.eval.metrics import evaluate_predictions
from triagegrid_ml.features.builders import (
    collect_safe_notes_text,
    compute_history_features,
    compute_loading_features,
)
from triagegrid_ml.features.snapshots import build_snapshots
from triagegrid_ml.models.pipeline import build_feature_table, train_models
from triagegrid_ml.predict import run_predict

SCHEMA_MAP = Path("ml/configs/schema_map.yaml")
LEXICON = Path("ml/configs/lexicon.yaml")


def _write_synthetic_dataset(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"masked_transformer_name": "DT-1", "feeder": "F1", "rating": 100},
            {"masked_transformer_name": "DT-2", "feeder": "F1", "rating": 63},
            {"masked_transformer_name": "DT-3", "feeder": "F2", "rating": 100},
            {"masked_transformer_name": "DT-4", "feeder": "F2", "rating": 25},
        ]
    ).to_csv(root / "dt_master.csv", index=False)

    # May 2026 peak loading (some DTs missing, as in Applicant Guide p. 17)
    pd.DataFrame(
        [
            {"masked_transformer_name": "DT-1", "date": "2026-05-31", "peak_loading": 1.25},
            {"masked_transformer_name": "DT-2", "date": "2026-05-31", "peak_loading": 0.50},
            {"masked_transformer_name": "DT-1", "date": "2026-08-01", "peak_loading": 0.20},  # future row
        ]
    ).to_csv(root / "dt_peak_loading.csv", index=False)

    # maintenance_notifications: includes linked & unlinked transformer_id
    pd.DataFrame(
        [
            {"transformer_id": "DT-1", "notification_date": "2026-01-10", "type": "preventive", "work_notes": "Routine check"},
            {"transformer_id": "DT-1", "notification_date": "2026-02-01", "type": "corrective", "work_notes": "Oil seepage near bushing"},
            {"transformer_id": "DT-1", "notification_date": "2026-06-15", "type": "breakdown", "work_notes": "Burnt winding replaced"},
            {"transformer_id": "DT-2", "notification_date": "2026-03-01", "type": "preventive", "work_notes": "Normal sound"},
            {"transformer_id": "DT-3", "notification_date": "2026-07-10", "type": "breakdown", "work_notes": "Fuse blown"},
            {"transformer_id": "UNLINKED-999", "notification_date": "2026-03-15", "type": "corrective", "work_notes": "Unlinked record"},
        ]
    ).to_csv(root / "maintenance_notifications.csv", index=False)


def test_ml_t01_schema_adapter_valid_and_malformed(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_synthetic_dataset(raw_dir)
    ds = load_canonical_dataset(raw_dir, SCHEMA_MAP)
    assert len(ds.dt_asset) == 4
    assert ds.unmatched_notifications == 1

    # Malformed: remove required column
    pd.DataFrame([{"transformer_id": "DT-1"}]).to_csv(
        raw_dir / "maintenance_notifications.csv", index=False
    )
    with pytest.raises(SchemaValidationError, match="missing required column"):
        load_canonical_dataset(raw_dir, SCHEMA_MAP)


def test_ml_t02_t03_t04_time_safe_features_and_leakage(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_synthetic_dataset(raw_dir)
    ds = load_canonical_dataset(raw_dir, SCHEMA_MAP)
    cutoff = pd.Timestamp("2026-06-01", tz="UTC")

    h1 = compute_history_features("DT-1", cutoff, ds.maintenance_event, ds.breakdown_event)
    l1 = compute_loading_features("DT-1", cutoff, ds.loading_obs)
    txt1, n1 = collect_safe_notes_text(
        "DT-1", cutoff, ds.work_note, ds.breakdown_event, ["oil", "burnt"]
    )

    assert h1["corrective_count_365d"] == 1.0
    assert h1["preventive_count_365d"] == 1.0
    assert "oil" in txt1
    assert l1["load_peak"] == pytest.approx(1.25)
    assert n1["kw_oil"] == 1.0
    assert n1["kw_burnt"] == 0.0  # future / breakdown-day note excluded

    # Mutate future rows (>= cutoff) and verify features are identical (L1)
    ds_mut_loading = ds.loading_obs.copy()
    ds_mut_loading.loc[ds_mut_loading["date"] >= cutoff, "load_ratio"] = 2.99
    l1_mut = compute_loading_features("DT-1", cutoff, ds_mut_loading)
    assert l1 == l1_mut

    # Breakdown-day note exclusion (L2) even when cutoff is AFTER breakdown date
    later_cutoff = pd.Timestamp("2026-07-01", tz="UTC")
    _, n1_later = collect_safe_notes_text(
        "DT-1", later_cutoff, ds.work_note, ds.breakdown_event, ["oil", "burnt"]
    )
    assert n1_later["kw_burnt"] == 0.0

    # Right-censoring guard on snapshots
    snaps = build_snapshots(
        ["DT-1", "DT-2", "DT-3", "DT-4"],
        ds.breakdown_event,
        cutoffs=[pd.Timestamp("2026-05-01", tz="UTC"), pd.Timestamp("2026-07-01", tz="UTC")],
        horizon_days=120,
        max_observed_date=pd.Timestamp("2026-09-15", tz="UTC"),
    )
    assert len(snaps) == 4


def test_ml_t05_t07_and_fail_t06_train_eval_predict_determinism(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_synthetic_dataset(raw_dir)
    ds = load_canonical_dataset(raw_dir, SCHEMA_MAP)
    keywords = yaml.safe_load(LEXICON.read_text(encoding="utf-8"))["keywords"]

    snaps = build_snapshots(
        ["DT-1", "DT-2", "DT-3", "DT-4"],
        ds.breakdown_event,
        cutoffs=[pd.Timestamp("2026-04-15", tz="UTC"), pd.Timestamp("2026-05-01", tz="UTC")],
        horizon_days=90,
        max_observed_date=pd.Timestamp("2026-08-15", tz="UTC"),
    )
    X, vec = build_feature_table(ds, snaps, keywords, fit_tfidf=True)
    bundle = train_models(X, snaps["y"].to_numpy())
    bundle["vectorizer"] = vec
    bundle["model_version"] = "gb_test"
    model_path = tmp_path / "model.joblib"
    joblib.dump(bundle, model_path)

    metrics = evaluate_predictions(snaps["y"].to_numpy(), bundle["gb"].predict_proba(X)[:, 1])
    assert 0.0 <= metrics["pr_auc"] <= 1.0

    # ML-T07: Predict CLI deterministic across two runs
    out1 = run_predict(raw_dir, tmp_path / "r1.csv", model_path=model_path)
    out2 = run_predict(raw_dir, tmp_path / "r2.csv", model_path=model_path)
    assert out1.equals(out2)

    # FAIL-T06: Missing model falls back to labelled rule baseline
    out_fb = run_predict(raw_dir, tmp_path / "fb.csv", model_path=tmp_path / "missing.joblib")
    assert (out_fb["model_label"] == "baseline_rule_fallback").all()
