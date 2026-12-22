"""Stage 2 end-to-end software tests: Digital Twin simulator, crew planner, fleet summary, and submission validation."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import pandas as pd
import pytest
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient
from triagegrid_ml.features.p4_features import (
    compute_fleet_loading_summary,
    parse_kva,
    recommend_spares,
    validate_submission_df,
)

from finance.crew_planner import CrewPlanAssumptions, build_crew_day_plan


@pytest.fixture()
def client(tmp_path):
    summary = {
        "master_dt_count": 2,
        "master_feeder_count": 1,
        "peak_loading_rows": 2,
        "peak_unique_loading_keys": 2,
        "joined_master_dt_count": 2,
        "id_overlap_with_maintenance": 0,
        "loading_bands": {"Overloaded": 1, "Optimally Loaded": 1},
        "rating_kva_distribution": {"250": 2},
        "top_peak_time_slots": {"19:00:00": 2},
        "feeders_with_overloaded_dts": 1,
    }
    (tmp_path / "fleet_loading_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "feeder_name": "FEEDER-A",
                "matched_dts": 2,
                "overloaded_dt_events": 1,
                "dts_ever_overloaded": 1,
                "max_loading_fraction": 0.92,
                "mean_loading_fraction": 0.72,
                "total_kva": 500,
            }
        ]
    ).to_csv(tmp_path / "feeder_hotspots.csv", index=False)

    settings = Settings(
        api_key="test-key",
        db_path=str(tmp_path / "stage2.db"),
        log_level="INFO",
        ranking_dir=str(tmp_path),
        stale_seconds=15,
    )
    app = create_app(settings=settings)
    with TestClient(app) as c:
        c.post(
            "/api/v1/ranking/import",
            json={
                "model_version": "p4_blend_test",
                "horizon_months": 4,
                "data_cutoff": "2026-06-01",
                "rows": [
                    {
                        "dt_id": "DT-P1",
                        "rank": 1,
                        "risk_score": 0.24,
                        "risk_percentile": 97.0,
                        "reasons": ["prior failures=2", "oil leak"],
                    },
                    {
                        "dt_id": "DT-P3",
                        "rank": 2,
                        "risk_score": 0.08,
                        "risk_percentile": 40.0,
                        "reasons": ["preventive history only"],
                    },
                ],
            },
        )
        yield c


def test_p4_features_helpers_and_submission_validator():
    assert parse_kva("250 KVA TRANSFORMER") == 250.0
    assert pd.isna(parse_kva("UNKNOWN ASSET"))
    assert "silica gel" in recommend_spares("oil_leakage").lower()
    assert "bushings" in recommend_spares("bushing_terminal").lower()

    master = pd.DataFrame(
        [
            {"dt_id": "D1", "dt_loading_key": "K1", "feeder_name": "FDR-1", "rating_kva": 250},
            {"dt_id": "D2", "dt_loading_key": "K2", "feeder_name": "FDR-1", "rating_kva": 100},
        ]
    )
    peak = pd.DataFrame(
        [
            {
                "dt_loading_key": "K1",
                "loading_fraction": 0.91,
                "persistent_loading_band": "Overloaded",
                "time_slot": "20:00:00",
            },
            {
                "dt_loading_key": "K2",
                "loading_fraction": 0.55,
                "persistent_loading_band": "Optimally Loaded",
                "time_slot": "20:00:00",
            },
        ]
    )
    summary, hotspots = compute_fleet_loading_summary(master, peak)
    assert summary["joined_master_dt_count"] == 2
    assert summary["feeders_with_overloaded_dts"] == 1
    assert hotspots.iloc[0]["feeder_name"] == "FDR-1"

    good_sub = pd.DataFrame({"dt_maint_id": ["A", "B"], "failure_score": [0.21, 0.11]})
    assert validate_submission_df(good_sub, ["A", "B"]) == []

    dup_score_sub = pd.DataFrame({"dt_maint_id": ["A", "B"], "failure_score": [0.2, 0.2]})
    assert any("not unique" in e for e in validate_submission_df(dup_score_sub, ["A", "B"]))

    missing_key_sub = pd.DataFrame({"dt_maint_id": ["A", "C"], "failure_score": [0.2, 0.1]})
    errs = validate_submission_df(missing_key_sub, ["A", "B"])
    assert len(errs) >= 2


def test_crew_planner_downtime_and_spares():
    ranked = pd.DataFrame(
        [
            {
                "rank": 1,
                "dt_id": "DT-1",
                "risk_score": 0.24,
                "risk_percentile": 98.0,
                "failure_mode": "oil_leakage",
                "reasons": '["prior failures=2"]',
            },
            {
                "rank": 2,
                "dt_id": "DT-2",
                "risk_score": 0.05,
                "risk_percentile": 20.0,
                "failure_mode": "other",
                "reasons": '["preventive history only"]',
            },
        ]
    )
    plan = build_crew_day_plan(ranked, CrewPlanAssumptions(budget_inr=10000.0, cost_per_crew_day_inr=5000.0, inspections_per_crew_day=2))
    assert plan["expected_downtime_avoided_hours"] > 0.0
    assert plan["marginal_positive_dt_count"] == 1
    assert plan["schedule"][0]["tier"] == "P1"
    assert "silica gel" in plan["schedule"][0]["spares_recommended"].lower()


def test_simulator_overload_fault_reset_and_maintenance_api(client):
    scen_list = client.get("/api/v1/simulator/scenarios")
    assert scen_list.status_code == 200
    assert "sustained_overload" in scen_list.json()["scenarios"]

    # 1. Sustained overload escalates ML P3 -> P1 and creates STRESS_HIGH alert
    sim_over = client.post(
        "/api/v1/simulator/run",
        json={"dt_id": "DT-P3", "scenario": "sustained_overload", "n_steps": 20, "step_seconds": 2.0},
    )
    assert sim_over.status_code == 200
    body_over = sim_over.json()
    assert body_over["node_level"] == "HIGH"
    assert body_over["effective_tier"] == "P1"

    alerts = client.get("/api/v1/alerts").json()["events"]
    assert any(a["type"] == "STRESS_HIGH" for a in alerts)

    # 2. Thermal runaway creates OVER_SAFE_LIMIT alert
    sim_hot = client.post(
        "/api/v1/simulator/run",
        json={"dt_id": "DT-P3", "scenario": "thermal_runaway", "n_steps": 15, "step_seconds": 2.0},
    )
    assert sim_hot.status_code == 200
    assert any(a["type"] == "OVER_SAFE_LIMIT" for a in client.get("/api/v1/alerts").json()["events"])

    # 3. Probe fault E02 sets DEGRADED / INVALID and preserves ML P3 tier fallback
    sim_fault = client.post(
        "/api/v1/simulator/run",
        json={"dt_id": "DT-P3", "scenario": "probe_fault_e02", "n_steps": 10, "step_seconds": 2.0},
    )
    assert sim_fault.status_code == 200
    assert sim_fault.json()["node_level"] == "INVALID"
    assert sim_fault.json()["node_status"] == "DEGRADED"
    assert sim_fault.json()["effective_tier"] == "P3"

    # 4. Reset simulator cleans simulated node/alerts
    rst = client.post("/api/v1/simulator/reset")
    assert rst.status_code == 200
    assert rst.json()["cleared_nodes"] >= 1
    assert client.get("/api/v1/nodes").json()["nodes"] == []

    # 5. Seed replay session and read replay stress
    seed_rp = client.post("/api/v1/replay/seed")
    assert seed_rp.status_code == 200
    rp_stress = client.get("/api/v1/nodes/TG-REPLAY-01/stress", params={"source": "replay"})
    assert rp_stress.status_code == 200
    assert rp_stress.json()["level"] == "HIGH"

    # 6. Maintenance plan & fleet loading endpoints
    plan_resp = client.post("/api/v1/maintenance-plan", json={"budget_inr": 50000.0})
    assert plan_resp.status_code == 200
    assert plan_resp.json()["dt_count_scheduled"] == 2
    assert plan_resp.json()["expected_downtime_avoided_hours"] > 0.0

    fleet_resp = client.get("/api/v1/fleet-loading")
    assert fleet_resp.status_code == 200
    assert fleet_resp.json()["summary"]["master_dt_count"] == 2


def test_all_dashboard_scripts_compile():
    root = Path(__file__).resolve().parents[1] / "dashboard"
    py_files = [root / "app.py", root / "api_client.py", *(root / "pages").glob("*.py")]
    assert len(py_files) >= 10
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
