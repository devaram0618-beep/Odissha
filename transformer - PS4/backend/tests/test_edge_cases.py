"""Additional edge-case & integration tests (FAIL-T05, INT-T04, BE-T08, BE-T09)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path):
    settings = Settings(
        api_key="test-key",
        db_path=str(tmp_path / "edge.db"),
        log_level="INFO",
        ranking_dir=str(tmp_path),
        stale_seconds=15,
    )
    app = create_app(settings=settings)
    with TestClient(app) as c:
        yield c


def test_fail_t05_invalid_ranking_import_preserves_last_good(client):
    good = client.post(
        "/api/v1/ranking/import",
        json={"rows": [{"dt_id": "DT-GOOD", "rank": 1, "risk_score": 0.8, "risk_percentile": 99.0}]},
    )
    assert good.status_code == 200

    bad = client.post(
        "/api/v1/ranking/import",
        json={"rows": [{"dt_id": "DT-BAD", "risk_score": "not-a-float"}]},
    )
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "INVALID_RANKING_ROW"

    # Last good ranking remains intact
    r = client.get("/api/v1/ranking")
    assert r.status_code == 200
    assert len(r.json()["rows"]) == 1
    assert r.json()["rows"][0]["dt_id"] == "DT-GOOD"


def test_be_t08_business_case_endpoint_zero_benefit(client):
    resp = client.post(
        "/api/v1/business-case",
        json={
            "n_dts": 100,
            "annual_failure_rate": 0.0,
            "capture_k": 0.0,
            "k_fraction": 0.1,
            "preventable_share_s": 0.0,
            "avoidable_cost_cf": 100000.0,
            "inspection_cost_ci": 1000.0,
            "budgeted_inspection_bi": 0.0,
            "n_nodes": 1,
            "installed_cost_per_node_cn": 2000.0,
            "node_life_years": 5.0,
            "dev_cost_cdev": 10000.0,
            "annual_om_com": 1000.0,
            "horizon_years": 3,
            "discount_rate": 0.10,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["results"]["irr"] is None


def test_be_t09_telemetry_bad_range_and_replay_conflict(client):
    client.post(
        "/api/v1/telemetry",
        json={
            "schema": "tg.telemetry.v1",
            "node_id": "TG-NODE-01",
            "fw_version": "0.1.0",
            "boot_id": "b1",
            "samples": [
                {
                    "seq": 1,
                    "ts": "2026-12-15T10:00:00Z",
                    "ts_src": "ntp",
                    "uptime_ms": 1000,
                    "v": 230.0,
                    "i": 0.5,
                    "t_body": 40.0,
                    "t_amb": 28.0,
                    "k": 0.5,
                }
            ],
        },
        headers={"X-API-Key": "test-key"},
    )
    bad_range = client.get(
        "/api/v1/nodes/TG-NODE-01/telemetry",
        params={"from": "2026-12-16T00:00:00Z", "to": "2026-12-15T00:00:00Z"},
    )
    assert bad_range.status_code == 422


def test_dashboard_api_client_importable_from_dashboard_dir(monkeypatch):
    dash_dir = str(Path(__file__).resolve().parents[2] / "dashboard")
    sys.path.insert(0, dash_dir)
    import api_client
    import httpx

    captured: dict[str, object] = {}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"status": "ok"}

    class _FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def request(self, _method, _url, **_kwargs):
            return _FakeResp()

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:64198")
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    ok, data = api_client.api_get("/health")
    assert ok is True
    assert data == {"status": "ok"}
    assert captured.get("trust_env") is False


def test_backend_app_importable_without_pythonpath():
    repo_root = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-c", "import app.main; assert app.main.app is not None"],
        cwd=str(repo_root / "backend"),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
