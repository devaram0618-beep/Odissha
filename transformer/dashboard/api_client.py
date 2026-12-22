"""HTTP client for Streamlit dashboard -> FastAPI backend (Section 10 & 13)."""

from __future__ import annotations

import os

import httpx


def get_backend_url() -> str:
    return os.getenv("TG_BACKEND_URL", "http://127.0.0.1:8000/api/v1")


def _request(
    method: str,
    path: str,
    *,
    params: dict | None = None,
    json_body: dict | None = None,
    timeout: float = 5.0,
) -> tuple[bool, dict | str]:
    """Send a local-only HTTP request bypassing environment proxy variables."""
    url = f"{get_backend_url()}{path}"
    try:
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            r = client.request(method, url, params=params, json=json_body)
        if 200 <= r.status_code < 300:
            return True, r.json()
        return False, f"HTTP {r.status_code}: {r.text}"
    except httpx.HTTPError as exc:
        return False, f"Backend unreachable: {exc}"


def api_get(path: str, params: dict | None = None) -> tuple[bool, dict | str]:
    return _request("GET", path, params=params, timeout=3.0)


def api_post(path: str, json_body: dict | None = None, params: dict | None = None) -> tuple[bool, dict | str]:
    return _request("POST", path, params=params, json_body=json_body, timeout=5.0)


def api_put(path: str, json_body: dict) -> tuple[bool, dict | str]:
    return _request("PUT", path, json_body=json_body, timeout=5.0)


def get_default_dt_id() -> str:
    """Return the top-ranked DT ID when available, else a safe placeholder."""
    ok_top, top_rank = api_get("/ranking", params={"limit": 1})
    if ok_top and isinstance(top_rank, dict) and top_rank.get("rows"):
        return str(top_rank["rows"][0]["dt_id"])
    return "DT-001"
