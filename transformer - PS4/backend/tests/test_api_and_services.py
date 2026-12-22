"""Backend API and service tests: BE-T01 through BE-T07 (Section 19.4)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.config import Settings
from app.main import create_app
from app.services.stress import StressThresholds, classify_node_stress
from app.services.tiering import assign_priority_tier
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path):
    settings = Settings(
        api_key="test-secret-key",
        db_path=str(tmp_path / "test_tg.db"),
        log_level="INFO",
        ranking_dir=str(tmp_path),
        stale_seconds=15,
    )
    app = create_app(settings=settings)
    with TestClient(app) as c:
        yield c


def _sample_payload(seq: int = 1, k: float = 0.7, t_body: float = 42.0, valid_body: bool = True):
    return {
        "schema": "tg.telemetry.v1",
        "node_id": "TG-NODE-01",
        "fw_version": "0.1.0",
        "boot_id": "boot001",
        "rssi": -55,
        "samples": [
            {
                "seq": seq,
                "ts": "2026-12-12T10:00:00Z",
                "ts_src": "ntp",
                "uptime_ms": 10000 + seq * 2000,
                "v": 230.1,
                "i": 0.7,
                "p": 145.0,
                "pf": 0.9,
                "f": 50.0,
                "e_wh": 12.0,
                "t_body": t_body,
                "t_amb": 28.0,
                "k": k,
                "faa": 0.25,
                "theta_h": 50.0,
                "valid": {"elec": True, "body": valid_body, "amb": True},
                "flags": [],
            }
        ],
    }


def test_health_ok(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["db_ok"] is True


def test_be_t01_t02_t03_ingest_auth_validation_dedupe(client):
    # BE-T02: bad API key -> 401
    r_bad_key = client.post(
        "/api/v1/telemetry",
        json=_sample_payload(seq=1),
        headers={"X-API-Key": "wrong"},
    )
    assert r_bad_key.status_code == 401

    # BE-T02: out of range valid reading -> 422
    bad_schema = _sample_payload(seq=1)
    bad_schema["samples"][0]["v"] = 500.0
    r_bad_schema = client.post(
        "/api/v1/telemetry",
        json=bad_schema,
        headers={"X-API-Key": "test-secret-key"},
    )
    assert r_bad_schema.status_code == 422

    # BE-T01: valid ingest -> 202
    r_ok = client.post(
        "/api/v1/telemetry",
        json=_sample_payload(seq=1),
        headers={"X-API-Key": "test-secret-key"},
    )
    assert r_ok.status_code == 202
    assert r_ok.json() == {"accepted": 1, "duplicates": 0, "acked_upto_seq": 1}

    # BE-T03: duplicate batch -> idempotent 202, stored once
    r_dup = client.post(
        "/api/v1/telemetry",
        json=_sample_payload(seq=1),
        headers={"X-API-Key": "test-secret-key"},
    )
    assert r_dup.status_code == 202
    assert r_dup.json() == {"accepted": 0, "duplicates": 1, "acked_upto_seq": 1}

    ts_resp = client.get("/api/v1/nodes/TG-NODE-01/telemetry")
    assert ts_resp.status_code == 200
    assert len(ts_resp.json()["samples"]) == 1


def test_be_t04_stress_classification_persistence_and_stale():
    now = datetime(2026, 12, 12, 10, 1, 0, tzinfo=UTC)
    th = StressThresholds()

    # Empty or stale -> INVALID
    assert classify_node_stress([], now_utc=now, thresholds=th) == "INVALID"
    stale_samples = [
        {
            "recv_ts": (now - timedelta(seconds=20)).isoformat(),
            "k": 0.5,
            "t_body": 35.0,
            "valid_elec": True,
            "valid_body": True,
        }
    ]
    assert classify_node_stress(stale_samples, now_utc=now, thresholds=th) == "INVALID"

    # K >= 1.2 for < 30 s -> LOW, for >= 30 s -> HIGH
    short_overload = [
        {
            "recv_ts": (now - timedelta(seconds=10)).isoformat(),
            "k": 1.25,
            "t_body": 45.0,
            "valid_elec": True,
            "valid_body": True,
        },
        {
            "recv_ts": (now - timedelta(seconds=2)).isoformat(),
            "k": 1.25,
            "t_body": 46.0,
            "valid_elec": True,
            "valid_body": True,
        },
    ]
    assert classify_node_stress(short_overload, now_utc=now, thresholds=th) == "LOW"

    sustained_overload = [
        {
            "recv_ts": (now - timedelta(seconds=35)).isoformat(),
            "k": 1.25,
            "t_body": 45.0,
            "valid_elec": True,
            "valid_body": True,
        },
        {
            "recv_ts": (now - timedelta(seconds=2)).isoformat(),
            "k": 1.25,
            "t_body": 46.0,
            "valid_elec": True,
            "valid_body": True,
        },
    ]
    assert classify_node_stress(sustained_overload, now_utc=now, thresholds=th) == "HIGH"


@pytest.mark.parametrize(
    "pct,node_lvl,expected_tier",
    [
        (96.0, None, "P1"),
        (85.0, None, "P2"),
        (40.0, None, "P3"),
        (40.0, "LOW", "P3"),
        (40.0, "ELEVATED", "P2"),
        (40.0, "HIGH", "P1"),
        (97.0, "LOW", "P1"),  # Node LOW never lowers ML P1
        (82.0, "INVALID", "P2"),  # INVALID falls back to ML
    ],
)
def test_be_t06_tier_rules(pct, node_lvl, expected_tier):
    tier, _ = assign_priority_tier(pct, node_lvl)
    assert tier == expected_tier


def test_be_t05_t07_ranking_import_bind_and_alerts(client):
    r_imp = client.post(
        "/api/v1/ranking/import",
        json={
            "model_version": "gb_v1",
            "horizon_months": 3,
            "data_cutoff": "2026-11-01",
            "rows": [
                {
                    "dt_id": "DT-001",
                    "rank": 1,
                    "risk_score": 0.42,
                    "risk_percentile": 96.0,
                    "reasons": ["repeated overload months"],
                },
                {
                    "dt_id": "DT-002",
                    "rank": 2,
                    "risk_score": 0.12,
                    "risk_percentile": 50.0,
                    "reasons": ["normal history"],
                },
            ],
        },
    )
    assert r_imp.status_code == 200
    assert r_imp.json()["rows_imported"] == 2

    # Ingest high-temp sample -> triggers STRESS_HIGH alert once (BE-T07)
    client.post(
        "/api/v1/telemetry",
        json=_sample_payload(seq=1, k=1.3, t_body=78.0),
        headers={"X-API-Key": "test-secret-key"},
    )
    client.post(
        "/api/v1/telemetry",
        json=_sample_payload(seq=2, k=1.3, t_body=79.0),
        headers={"X-API-Key": "test-secret-key"},
    )

    alerts = client.get("/api/v1/alerts").json()["events"]
    assert len(alerts) == 1
    assert alerts[0]["type"] == "STRESS_HIGH"
    assert alerts[0]["severity"] == "critical"

    # Bind node to DT-002 (ML P3) -> live node HIGH escalates DT-002 to P1
    r_bind = client.put(
        "/api/v1/nodes/TG-NODE-01/dt",
        json={"dt_id": "DT-002", "stand_in": True},
    )
    assert r_bind.status_code == 200

    ranking = client.get("/api/v1/ranking").json()["rows"]
    dt2 = next(r for r in ranking if r["dt_id"] == "DT-002")
    assert dt2["tier"] == "P1"
    assert dt2["stand_in"] is True

    # Ack alert
    r_ack = client.post(f"/api/v1/alerts/{alerts[0]['id']}/ack")
    assert r_ack.status_code == 200
    assert r_ack.json()["acked"] is True
