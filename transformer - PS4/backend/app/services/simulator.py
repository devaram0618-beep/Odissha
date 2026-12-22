"""Software Digital Twin Node Simulator using shared IEC 60076-7 / IEEE C57.91 physics.

Replaces physical ESP32 hardware during software-only operation while posting into
the exact same Node / Telemetry / Stress / Alert pipeline used by real ESP32 nodes.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime, timedelta

from app.config import Settings
from app.models.db import AlertEvent, DtAsset, Node, ReplaySession, Telemetry, ThermalParamsRecord
from app.services.alerts import maybe_create_transition_alert
from app.services.stress import StressThresholds, classify_node_stress, recompute_window_summary
from app.services.tiering import assign_priority_tier
from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from triagegrid_ml.thermal import ThermalParams, thermal_step

SCENARIO_PROFILES: dict[str, dict] = {
    "normal": {
        "label": "Steady Normal Load (K ≈ 0.65)",
        "k_base": 0.65,
        "t_amb": 30.0,
        "d_to_init": 12.0,
        "body_fault": False,
    },
    "sustained_overload": {
        "label": "Sustained Overload >= 30s (K ≈ 1.28 -> HIGH Alert & P1 Escalation)",
        "k_base": 1.28,
        "t_amb": 34.0,
        "d_to_init": 38.0,
        "body_fault": False,
    },
    "thermal_runaway": {
        "label": "Thermal Over-Limit (T_body >= 85°C -> OVER_SAFE_LIMIT)",
        "k_base": 1.45,
        "t_amb": 38.0,
        "d_to_init": 50.0,
        "body_fault": False,
    },
    "probe_fault_e02": {
        "label": "Body Sensor Fault E02 (DEGRADED -> Fallback to ML Percentile)",
        "k_base": 0.90,
        "t_amb": 31.0,
        "d_to_init": 20.0,
        "body_fault": True,
    },
}


def _load_dt_thermal_params(db: Session, dt_id: str | None) -> tuple[ThermalParams, float]:
    i_rated_a = 1.0
    if not dt_id:
        return ThermalParams(), i_rated_a
    rec = db.get(ThermalParamsRecord, dt_id)
    if rec is None:
        return ThermalParams(), i_rated_a
    raw = json.loads(rec.params_json)
    i_rated_a = float(raw.get("i_rated_a", 1.0))
    return (
        ThermalParams(
            d_to_r=float(raw.get("d_to_r", 45.0)),
            d_h_r=float(raw.get("d_h_r", 25.0)),
            r_loss=float(raw.get("r_loss", 5.0)),
            n_exp=float(raw.get("n_exp", 0.8)),
            m_exp=float(raw.get("m_exp", 0.8)),
            tau_to_s=float(raw.get("tau_to_s", 1800.0)),
        ),
        i_rated_a,
    )


def run_virtual_node_scenario(
    db: Session,
    settings: Settings,
    *,
    dt_id: str,
    scenario: str,
    node_id: str = "TG-SIM-01",
    n_steps: int = 20,
    step_seconds: float = 2.0,
    source: str = "live",
) -> dict:
    """Simulate realistic transformer sensor telemetry and feed the TriageGrid pipeline."""
    if scenario not in SCENARIO_PROFILES:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {list(SCENARIO_PROFILES)}")

    dt_asset = db.get(DtAsset, dt_id)
    if dt_asset is None:
        raise LookupError(f"DT {dt_id} not found")

    profile = SCENARIO_PROFILES[scenario]
    params, i_rated_a = _load_dt_thermal_params(db, dt_id)

    now = datetime.now(UTC)
    start_ts = now - timedelta(seconds=(max(1, n_steps) - 1) * step_seconds)
    boot_id = f"sim-{uuid.uuid4().hex[:8]}"

    node = db.get(Node, node_id)
    if node is None:
        node = Node(
            node_id=node_id,
            dt_id=dt_id,
            stand_in=True,
            fw_version="sim-twin-1.0.0",
            last_seen=now.isoformat(),
            status="ONLINE",
        )
        db.add(node)
        db.flush()
    else:
        node.dt_id = dt_id
        node.stand_in = True
        node.fw_version = "sim-twin-1.0.0"
        node.last_seen = now.isoformat()

    d_to = float(profile["d_to_init"])
    t_amb = float(profile["t_amb"])
    k_base = float(profile["k_base"])
    body_fault = bool(profile["body_fault"])
    any_safe_limit = False
    energy_wh = 0.0
    dicts: list[dict] = []

    for idx in range(n_steps):
        sample_ts = (start_ts + timedelta(seconds=idx * step_seconds)).isoformat()
        # Realistic slight sinusoidal ripple across samples without non-deterministic randomness
        k_val = max(0.05, k_base + 0.02 * math.sin(idx * 0.7))
        res = thermal_step(k=k_val, theta_a_c=t_amb, d_to_prev=d_to, dt_s=step_seconds, params=params)
        d_to = res.d_to

        v_rms = 230.0 + 0.6 * math.cos(idx * 0.5)
        i_rms = k_val * i_rated_a
        pf = 0.94 if k_val < 1.0 else 0.91
        p_w = v_rms * i_rms * pf
        energy_wh += p_w * (step_seconds / 3600.0)

        t_body = None if body_fault else round(t_amb + res.d_to, 2)
        valid_body = not body_fault
        flags = ["SIMULATED_TWIN"]
        if body_fault:
            flags.append("E02_BODY_PROBE_FAULT")
        if t_body is not None and t_body >= 85.0:
            flags.append("OVER_SAFE_LIMIT")
            any_safe_limit = True

        row = Telemetry(
            node_id=node_id,
            boot_id=boot_id,
            seq=idx + 1,
            ts=sample_ts,
            ts_src="uptime",
            recv_ts=sample_ts,
            v=round(v_rms, 2),
            i=round(i_rms, 3),
            p=round(p_w, 2),
            pf=round(pf, 3),
            f=50.0,
            e_wh=round(energy_wh, 4),
            t_body=t_body,
            t_amb=round(t_amb, 2),
            k=round(k_val, 3),
            faa=round(res.faa, 4),
            theta_h=round(res.theta_h, 2),
            valid_elec=True,
            valid_body=valid_body,
            valid_amb=True,
            flags_json=json.dumps(flags),
            source=source,
        )
        db.add(row)
        dicts.append(
            {
                "recv_ts": sample_ts,
                "k": row.k,
                "t_body": row.t_body,
                "t_amb": row.t_amb,
                "valid_elec": True,
                "valid_body": valid_body,
                "valid_amb": True,
            }
        )

    db.flush()
    thresholds = StressThresholds(stale_seconds=settings.stale_seconds)
    level = classify_node_stress(dicts, now_utc=now, thresholds=thresholds)
    node.status = "DEGRADED" if level == "INVALID" else level
    if source == "live":
        maybe_create_transition_alert(
            db,
            node_id=node_id,
            new_level=level,
            over_safe_limit=any_safe_limit,
            ts_utc=now.isoformat(),
        )
    summary = recompute_window_summary(dicts, params=params, dt_default_s=step_seconds)
    db.commit()

    return {
        "node_id": node_id,
        "dt_id": dt_id,
        "scenario": scenario,
        "scenario_label": profile["label"],
        "samples_inserted": n_steps,
        "source": source,
        "node_level": level,
        "node_status": node.status,
        "summary": summary,
    }


def reset_virtual_nodes(db: Session) -> dict:
    """Remove simulated nodes, their telemetry, and their alert events without touching ML rankings."""
    sim_ids = [
        n.node_id
        for n in db.execute(select(Node).where(Node.fw_version.like("sim-%"))).scalars().all()
    ]
    if not sim_ids:
        return {"cleared_nodes": 0, "cleared_telemetry": 0, "cleared_alerts": 0}

    del_alerts = db.execute(delete(AlertEvent).where(AlertEvent.node_id.in_(sim_ids))).rowcount or 0
    del_tel = db.execute(delete(Telemetry).where(Telemetry.node_id.in_(sim_ids))).rowcount or 0
    del_nodes = db.execute(delete(Node).where(Node.node_id.in_(sim_ids))).rowcount or 0
    db.commit()
    return {
        "cleared_nodes": int(del_nodes),
        "cleared_telemetry": int(del_tel),
        "cleared_alerts": int(del_alerts),
    }


def ensure_default_replay_session(
    db: Session,
    settings: Settings,
    session_id: str = "demo-overload-01",
) -> ReplaySession:
    """Ensure a default recorded replay session & replay telemetry trace exist."""
    sess = db.get(ReplaySession, session_id)
    if sess is None:
        sess = ReplaySession(
            session_id=session_id,
            recorded_at=datetime.now(UTC).isoformat(),
            description="Recorded IEC 60076-7 overload escalation session (Demo Replay)",
            file_ref="builtin://demo-overload-01",
        )
        db.add(sess)
        db.commit()

    # Populate replay samples for first available node/DT if replay telemetry is empty
    has_replay = db.execute(select(Telemetry).where(Telemetry.source == "replay").limit(1)).scalar_one_or_none()
    if has_replay is None:
        first_dt = db.execute(select(DtAsset).limit(1)).scalar_one_or_none()
        if first_dt is not None:
            run_virtual_node_scenario(
                db,
                settings,
                dt_id=first_dt.dt_id,
                scenario="sustained_overload",
                node_id="TG-REPLAY-01",
                n_steps=20,
                step_seconds=2.0,
                source="replay",
            )
    return sess


def preview_effective_tier(ml_percentile: float, node_level: str | None) -> tuple[str, str]:
    """Expose tier engine result cleanly for simulated scenario verification."""
    return assign_priority_tier(ml_percentile, node_level)
