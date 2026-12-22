"""Stress classification & thermal recomputation service (Section 11.4)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from triagegrid_ml.thermal import ThermalParams, equivalent_ageing_factor, thermal_step


@dataclass(frozen=True)
class StressThresholds:
    k_elevated: float = 1.0
    k_high: float = 1.2
    temp_elevated_c: float = 60.0
    temp_high_c: float = 75.0
    safe_limit_c: float = 85.0
    persistence_s: int = 30
    stale_seconds: int = 15


def parse_utc(ts_str: str) -> datetime:
    """Parse ISO 8601 UTC timestamp string."""
    norm = ts_str.replace("Z", "+00:00")
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


DEFAULT_THRESHOLDS = StressThresholds()
DEFAULT_THERMAL_PARAMS = ThermalParams()


def classify_instant_stress(
    k: float | None,
    t_body: float | None,
    valid_elec: bool,
    valid_body: bool,
    thresholds: StressThresholds = DEFAULT_THRESHOLDS,
) -> str:
    """Classify a single sample without persistence (helper for persistence check)."""
    if not valid_elec or not valid_body or k is None or t_body is None:
        return "INVALID"
    if t_body >= thresholds.temp_high_c or k >= thresholds.k_high:
        return "HIGH"
    if t_body >= thresholds.temp_elevated_c or k >= thresholds.k_elevated:
        return "ELEVATED"
    return "LOW"


def classify_node_stress(
    samples: list[dict],
    now_utc: datetime | None = None,
    thresholds: StressThresholds = DEFAULT_THRESHOLDS,
) -> str:
    """Classify node stress level over recent samples with 30 s persistence (Sec 11.4).

    samples: chronological list of dicts with keys:
      recv_ts (str), k (float|None), t_body (float|None), valid_elec (bool), valid_body (bool)
    """
    if not samples:
        return "INVALID"

    now = now_utc or datetime.now(UTC)
    latest = samples[-1]
    latest_ts = parse_utc(latest["recv_ts"])
    if (now - latest_ts).total_seconds() > thresholds.stale_seconds:
        return "INVALID"

    if not latest["valid_elec"] or not latest["valid_body"]:
        return "INVALID"

    # Temperature thresholds trigger immediately; K thresholds require 30 s sustained
    t_body_latest = latest["t_body"]
    if t_body_latest is not None and t_body_latest >= thresholds.temp_high_c:
        return "HIGH"

    def _sustained(check_fn) -> bool:
        earliest_ok: datetime | None = None
        for s in reversed(samples):
            if not s["valid_elec"] or not s["valid_body"]:
                break
            if check_fn(s):
                earliest_ok = parse_utc(s["recv_ts"])
            else:
                break
        if earliest_ok is None:
            return False
        return (latest_ts - earliest_ok).total_seconds() >= thresholds.persistence_s

    if _sustained(lambda s: s["k"] is not None and s["k"] >= thresholds.k_high):
        return "HIGH"

    if t_body_latest is not None and t_body_latest >= thresholds.temp_elevated_c:
        return "ELEVATED"

    if _sustained(lambda s: s["k"] is not None and s["k"] >= thresholds.k_elevated):
        return "ELEVATED"

    return "LOW"


def recompute_window_summary(
    samples: list[dict],
    params: ThermalParams = DEFAULT_THERMAL_PARAMS,
    dt_default_s: float = 2.0,
) -> dict:
    """Recompute thermal ageing (FAA, F_EQA, LoL) from valid samples in a window."""
    valid_samples = [
        s for s in samples
        if s["valid_elec"] and s["valid_body"] and s["valid_amb"]
        and s["k"] is not None and s["t_amb"] is not None
    ]
    if not valid_samples:
        return {"k_peak": None, "t_body_max": None, "faa_mean": None, "f_eqa": None, "lol_hours": None}

    d_to = 0.0
    faas: list[float] = []
    dts: list[float] = []
    prev_ts: datetime | None = None
    k_peak = 0.0
    t_body_max = -999.0

    for s in valid_samples:
        ts = parse_utc(s["recv_ts"])
        dt_s = dt_default_s if prev_ts is None else max(0.5, min(60.0, (ts - prev_ts).total_seconds()))
        prev_ts = ts
        res = thermal_step(k=s["k"], theta_a_c=s["t_amb"], d_to_prev=d_to, dt_s=dt_s, params=params)
        d_to = res.d_to
        faas.append(res.faa)
        dts.append(dt_s)
        k_peak = max(k_peak, float(s["k"]))
        if s["t_body"] is not None:
            t_body_max = max(t_body_max, float(s["t_body"]))

    f_eqa, lol_hours = equivalent_ageing_factor(faas, dts)
    return {
        "k_peak": k_peak,
        "t_body_max": None if t_body_max < -500 else t_body_max,
        "faa_mean": sum(faas) / len(faas),
        "f_eqa": f_eqa,
        "lol_hours": lol_hours,
    }
