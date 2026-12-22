"""Tests for failure-mode mining, ID-linkage probe, rolling backtest, fallback ranker, and crew planner."""

from __future__ import annotations

import pandas as pd
import pytest
from triagegrid_ml.eval.backtest import rolling_window_backtest
from triagegrid_ml.features.failure_modes import (
    classify_failure_mode,
    diagnose_id_linkage,
    summarize_failure_modes,
)
from triagegrid_ml.models.fallback_ranker import rank_unlinked_candidates

from finance.crew_planner import CrewPlanAssumptions, build_crew_day_plan


def test_failure_mode_classification_and_summary():
    assert classify_failure_mode("Oil seepage near gasket") == "oil_leakage"
    assert classify_failure_mode("HV bushing terminal sparked") == "bushing_terminal"
    assert classify_failure_mode("Severe overload heating") == "overload_heating"
    assert classify_failure_mode("HG fuse blown") == "fuse_protection"
    assert classify_failure_mode("Burnt winding coil") == "winding_core"
    assert classify_failure_mode("Lightning surge arrestor") == "lightning_surge"
    assert classify_failure_mode("Painted tank") == "other"

    df = pd.DataFrame({"text": ["Oil leak", "Oil seepage", "HG fuse blown"]})
    summary = summarize_failure_modes(df)
    assert summary["oil_leakage"]["count"] == 2
    assert summary["oil_leakage"]["share"] == pytest.approx(2 / 3)


def test_id_linkage_probe_detects_unlinked_and_suffix6():
    unlinked = diagnose_id_linkage(["DT_A_001", "DT_A_002"], ["MNT_991", "MNT_992"])
    assert unlinked.linkable is False
    assert unlinked.exact_matches == 0

    suffix6 = diagnose_id_linkage(
        [f"FDR_X1234{i}" for i in range(6)],
        [f"MNT_X1234{i}" for i in range(6)],
    )
    assert suffix6.suffix6_matches == 6
    assert suffix6.linkable is True


def test_rolling_window_backtest_with_bootstrap_cis():
    rows = []
    for cutoff in ("2026-01-01", "2026-02-01"):
        for i in range(20):
            rows.append(
                {
                    "cutoff": cutoff,
                    "y": 1 if i < 2 else 0,
                    "y_score": 0.9 - i * 0.04,
                }
            )
    df = pd.DataFrame(rows)
    res = rolling_window_backtest(df, n_boot=100, seed=42)
    assert res["aggregate"]["n_windows"] == 2
    ci10 = res["aggregate"]["top_10_capture"]
    assert ci10["ci_low"] <= ci10["mean"] <= ci10["ci_high"]
    assert ci10["mean"] == pytest.approx(1.0)


def test_unlinked_fallback_ranker_and_crew_day_plan():
    master = pd.DataFrame(
        [
            {"dt_id": "DT-1", "feeder": "F1", "rating_kva": 100},
            {"dt_id": "DT-2", "feeder": "F1", "rating_kva": 100},
            {"dt_id": "DT-3", "feeder": "F2", "rating_kva": 63},
        ]
    )
    loading = pd.DataFrame(
        [
            {"dt_id": "DT-1", "date": pd.Timestamp("2026-05-31", tz="UTC"), "load_ratio": 120.0},  # 120/100 = 1.20
            {"dt_id": "DT-2", "date": pd.Timestamp("2026-05-31", tz="UTC"), "load_ratio": 40.0},   # 40/100 = 0.40
            {"dt_id": "DT-2", "date": pd.Timestamp("2026-06-15", tz="UTC"), "load_ratio": 999.0},  # post-June-1 ignored!
        ]
    )
    ranked = rank_unlinked_candidates(
        master,
        loading,
        candidate_dt_ids=["DT-1", "DT-2", "DT-3"],
        cutoff_before="2026-06-01",
        failure_mode_stats={"oil_leakage": {"count": 10, "share": 0.5}},
    )
    assert ranked.iloc[0]["dt_id"] == "DT-1"
    assert ranked.iloc[0]["model_label"] == "unlinked_loading_rating_feeder_fallback"

    plan = build_crew_day_plan(
        ranked,
        CrewPlanAssumptions(budget_inr=10000.0, cost_per_crew_day_inr=5000.0, inspections_per_crew_day=2),
    )
    assert plan["crew_days_allocated"] == 2
    assert plan["dt_count_scheduled"] == 3
    assert plan["schedule"][0]["dt_id"] == "DT-1"
