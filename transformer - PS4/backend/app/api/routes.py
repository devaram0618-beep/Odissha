"""FastAPI routers under /api/v1 (Section 11.2)."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from app.config import Settings
from app.models.db import (
    AlertEvent,
    BusinessCaseRun,
    DtAsset,
    Node,
    RankingItem,
    RankingRun,
    ReplaySession,
    Telemetry,
    ThermalParamsRecord,
)
from app.schemas.api import (
    BusinessCaseIn,
    MaintenancePlanIn,
    NodeBindIn,
    RankingImportIn,
    SimulatorRunIn,
    TelemetryAckOut,
    TelemetryBatchIn,
    ThermalParamsIn,
)
from app.services.alerts import maybe_create_transition_alert
from app.services.simulator import (
    SCENARIO_PROFILES,
    ensure_default_replay_session,
    reset_virtual_nodes,
    run_virtual_node_scenario,
)
from app.services.stress import (
    StressThresholds,
    classify_node_stress,
    parse_utc,
    recompute_window_summary,
)
from app.services.tiering import assign_priority_tier
from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from triagegrid_ml.thermal import ThermalParams

from finance.business_case import BusinessCaseInputs, run_business_case
from finance.crew_planner import CrewPlanAssumptions, build_crew_day_plan

router = APIRouter(prefix="/api/v1")


def api_error(status_code: int, code: str, message: str, details: list | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details or []}},
    )


def get_db(request: Request):
    session_local = request.app.state.session_local
    db = session_local()
    try:
        yield db
    finally:
        db.close()


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@router.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except SQLAlchemyError:
        return api_error(503, "DB_UNAVAILABLE", "Database connection failed")
    return {"status": "ok", "version": "0.1.0", "db_ok": db_ok}


@router.post("/telemetry", status_code=202, response_model=TelemetryAckOut)
def ingest_telemetry(
    payload: TelemetryBatchIn,
    x_api_key: str | None = Header(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    if x_api_key != settings.api_key:
        return api_error(401, "UNAUTHORIZED", "Invalid or missing X-API-Key")

    now_str = _utc_now()
    node = db.get(Node, payload.node_id)
    if node is None:
        node = Node(
            node_id=payload.node_id,
            fw_version=payload.fw_version,
            last_seen=now_str,
            status="ONLINE",
        )
        db.add(node)
        db.flush()
    else:
        node.fw_version = payload.fw_version
        node.last_seen = now_str

    accepted = 0
    duplicates = 0
    max_seq = 0
    any_safe_limit = False

    for s in payload.samples:
        max_seq = max(max_seq, s.seq)
        existing = db.execute(
            select(Telemetry).where(
                Telemetry.node_id == payload.node_id,
                Telemetry.boot_id == payload.boot_id,
                Telemetry.seq == s.seq,
            )
        ).scalar_one_or_none()
        if existing is not None:
            duplicates += 1
            continue

        row = Telemetry(
            node_id=payload.node_id,
            boot_id=payload.boot_id,
            seq=s.seq,
            ts=s.ts,
            ts_src=s.ts_src,
            recv_ts=now_str,
            v=s.v,
            i=s.i,
            p=s.p,
            pf=s.pf,
            f=s.f,
            e_wh=s.e_wh,
            t_body=s.t_body,
            t_amb=s.t_amb,
            k=s.k,
            faa=s.faa,
            theta_h=s.theta_h,
            valid_elec=s.valid.elec,
            valid_body=s.valid.body,
            valid_amb=s.valid.amb,
            flags_json=json.dumps(s.flags),
            source="live",
        )
        db.add(row)
        accepted += 1
        if "OVER_SAFE_LIMIT" in s.flags or (s.t_body is not None and s.t_body >= 85.0):
            any_safe_limit = True

    db.flush()

    # Recompute stress level and emit transition alert if needed
    recent_dicts = _load_node_dicts(db, payload.node_id, limit=30)
    thresholds = StressThresholds(stale_seconds=settings.stale_seconds)
    level = classify_node_stress(recent_dicts, thresholds=thresholds)
    node.status = "DEGRADED" if level == "INVALID" else level
    maybe_create_transition_alert(
        db,
        node_id=payload.node_id,
        new_level=level,
        over_safe_limit=any_safe_limit,
        ts_utc=now_str,
    )
    db.commit()

    return TelemetryAckOut(accepted=accepted, duplicates=duplicates, acked_upto_seq=max_seq)


@router.get("/nodes")
def list_nodes(db: Session = Depends(get_db)):
    nodes = db.execute(select(Node)).scalars().all()
    return {
        "nodes": [
            {
                "node_id": n.node_id,
                "dt_id": n.dt_id,
                "stand_in": n.stand_in,
                "fw_version": n.fw_version,
                "last_seen": n.last_seen,
                "status": n.status,
            }
            for n in nodes
        ]
    }


@router.get("/nodes/{node_id}")
def get_node(node_id: str, db: Session = Depends(get_db)):
    n = db.get(Node, node_id)
    if n is None:
        return api_error(404, "NODE_NOT_FOUND", f"Node {node_id} not found")
    return {
        "node_id": n.node_id,
        "dt_id": n.dt_id,
        "stand_in": n.stand_in,
        "fw_version": n.fw_version,
        "last_seen": n.last_seen,
        "status": n.status,
    }


@router.put("/nodes/{node_id}/dt")
def bind_node_to_dt(node_id: str, body: NodeBindIn, db: Session = Depends(get_db)):
    n = db.get(Node, node_id)
    if n is None:
        return api_error(404, "NODE_NOT_FOUND", f"Node {node_id} not found")
    dt = db.get(DtAsset, body.dt_id)
    if dt is None:
        return api_error(404, "DT_NOT_FOUND", f"DT {body.dt_id} not found")
    n.dt_id = body.dt_id
    n.stand_in = body.stand_in
    db.commit()
    return {
        "node_id": n.node_id,
        "dt_id": n.dt_id,
        "stand_in": n.stand_in,
        "status": n.status,
    }


@router.get("/nodes/{node_id}/telemetry")
def get_node_telemetry(
    node_id: str,
    from_ts: str | None = Query(default=None, alias="from"),
    to_ts: str | None = Query(default=None, alias="to"),
    limit: int = Query(default=100, ge=1, le=1000),
    source: str = Query(default="live"),
    db: Session = Depends(get_db),
):
    n = db.get(Node, node_id)
    if n is None:
        return api_error(404, "NODE_NOT_FOUND", f"Node {node_id} not found")
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        return api_error(422, "INVALID_TIME_RANGE", "'from' timestamp must be <= 'to'")
    stmt = select(Telemetry).where(Telemetry.node_id == node_id, Telemetry.source == source)
    if from_ts is not None:
        stmt = stmt.where(Telemetry.ts >= from_ts)
    if to_ts is not None:
        stmt = stmt.where(Telemetry.ts <= to_ts)
    rows = db.execute(stmt.order_by(Telemetry.id.desc()).limit(limit)).scalars().all()
    return {
        "node_id": node_id,
        "source": source,
        "samples": [
            {
                "seq": r.seq,
                "boot_id": r.boot_id,
                "ts": r.ts,
                "ts_src": r.ts_src,
                "recv_ts": r.recv_ts,
                "v": r.v,
                "i": r.i,
                "p": r.p,
                "pf": r.pf,
                "f": r.f,
                "e_wh": r.e_wh,
                "t_body": r.t_body,
                "t_amb": r.t_amb,
                "k": r.k,
                "faa": r.faa,
                "theta_h": r.theta_h,
                "valid": {"elec": r.valid_elec, "body": r.valid_body, "amb": r.valid_amb},
                "flags": json.loads(r.flags_json),
            }
            for r in reversed(rows)
        ],
    }


def _load_node_dicts(db: Session, node_id: str, limit: int = 30, source: str = "live") -> list[dict]:
    rows = db.execute(
        select(Telemetry)
        .where(Telemetry.node_id == node_id, Telemetry.source == source)
        .order_by(Telemetry.id.desc())
        .limit(limit)
    ).scalars().all()
    return [
        {
            "recv_ts": r.recv_ts,
            "k": r.k,
            "t_body": r.t_body,
            "t_amb": r.t_amb,
            "valid_elec": r.valid_elec,
            "valid_body": r.valid_body,
            "valid_amb": r.valid_amb,
        }
        for r in reversed(rows)
    ]


@router.get("/nodes/{node_id}/stress")
def get_node_stress(
    node_id: str,
    window: int = Query(default=15, ge=1, le=1440),
    source: str = Query(default="live"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    n = db.get(Node, node_id)
    if n is None:
        return api_error(404, "NODE_NOT_FOUND", f"Node {node_id} not found")

    dicts = _load_node_dicts(db, node_id, limit=window * 30, source=source)
    now_ref = parse_utc(dicts[-1]["recv_ts"]) if (source == "replay" and dicts) else None
    thresholds = StressThresholds(stale_seconds=settings.stale_seconds)
    level = classify_node_stress(dicts, now_utc=now_ref, thresholds=thresholds)
    summary = recompute_window_summary(dicts, params=ThermalParams())
    return {
        "node_id": node_id,
        "source": source,
        "level": level,
        **summary,
    }


@router.post("/ranking/import")
def import_ranking(body: RankingImportIn, db: Session = Depends(get_db)):
    rows: list[dict] = []
    if body.rows is not None:
        rows = body.rows
    elif body.file_path is not None:
        p = Path(body.file_path)
        if not p.exists():
            return api_error(422, "INVALID_RANKING_FILE", f"File not found: {body.file_path}")
        if p.suffix.lower() == ".json":
            rows = json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        else:
            return api_error(422, "INVALID_RANKING_FILE", "Unsupported file format")
    else:
        return api_error(422, "INVALID_RANKING_FILE", "Provide either rows or file_path")

    if not rows:
        return api_error(422, "EMPTY_RANKING", "Ranking input contains no rows")

    run = RankingRun(
        created_at=_utc_now(),
        model_version=body.model_version,
        horizon_months=body.horizon_months,
        data_cutoff=body.data_cutoff,
    )
    db.add(run)
    db.flush()

    for idx, r in enumerate(rows, start=1):
        try:
            dt_id = str(r["dt_id"])
            risk_score = float(r["risk_score"])
            risk_percentile = float(r["risk_percentile"])
        except (KeyError, ValueError, TypeError) as exc:
            db.rollback()
            return api_error(422, "INVALID_RANKING_ROW", f"Invalid row {idx}: {exc}")

        if db.get(DtAsset, dt_id) is None:
            db.add(DtAsset(dt_id=dt_id, display_name=str(r.get("display_name", dt_id))))
            db.flush()

        reasons = r.get("reasons", [])
        if isinstance(reasons, str):
            try:
                reasons = json.loads(reasons)
            except json.JSONDecodeError:
                reasons = [x.strip() for x in reasons.split(";") if x.strip()]

        item = RankingItem(
            run_id=run.run_id,
            dt_id=dt_id,
            rank=int(r.get("rank", idx)),
            risk_score=risk_score,
            risk_percentile=risk_percentile,
            confidence_flag=str(r.get("confidence_flag", "ok")),
            reasons_json=json.dumps(reasons),
        )
        db.add(item)

    db.commit()
    return {"run_id": run.run_id, "rows_imported": len(rows)}


@router.get("/ranking")
def get_ranking(
    limit: int = Query(default=100, ge=1, le=5000),
    tier: str | None = Query(default=None),
    min_percentile: float | None = Query(default=None, ge=0.0, le=100.0),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    latest_run = db.execute(
        select(RankingRun).order_by(RankingRun.run_id.desc()).limit(1)
    ).scalar_one_or_none()
    if latest_run is None:
        return api_error(404, "NO_RANKING_RUN", "No ranking run imported yet")

    items = db.execute(
        select(RankingItem)
        .where(RankingItem.run_id == latest_run.run_id)
        .order_by(RankingItem.rank.asc())
    ).scalars().all()

    nodes = db.execute(select(Node).where(Node.dt_id.is_not(None))).scalars().all()
    node_by_dt = {n.dt_id: n for n in nodes}
    thresholds = StressThresholds(stale_seconds=settings.stale_seconds)

    result_rows = []
    for it in items:
        if min_percentile is not None and it.risk_percentile < min_percentile:
            continue
        node = node_by_dt.get(it.dt_id)
        node_level = None
        stand_in = False
        if node is not None:
            stand_in = node.stand_in
            dicts = _load_node_dicts(db, node.node_id, limit=30)
            node_level = classify_node_stress(dicts, thresholds=thresholds)

        computed_tier, tier_note = assign_priority_tier(it.risk_percentile, node_level)
        if tier is not None and computed_tier != tier.upper():
            continue

        result_rows.append(
            {
                "dt_id": it.dt_id,
                "rank": it.rank,
                "risk_score": it.risk_score,
                "risk_percentile": it.risk_percentile,
                "tier": computed_tier,
                "tier_note": tier_note,
                "node_id": node.node_id if node else None,
                "node_level": node_level,
                "stand_in": stand_in,
                "confidence_flag": it.confidence_flag,
                "reasons": json.loads(it.reasons_json),
            }
        )
        if len(result_rows) >= limit:
            break

    return {"run_id": latest_run.run_id, "model_version": latest_run.model_version, "rows": result_rows}


@router.get("/ranking/{dt_id}")
def get_ranking_dt_detail(
    dt_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    latest_run = db.execute(
        select(RankingRun).order_by(RankingRun.run_id.desc()).limit(1)
    ).scalar_one_or_none()
    if latest_run is None:
        return api_error(404, "NO_RANKING_RUN", "No ranking run imported yet")
    item = db.execute(
        select(RankingItem).where(
            RankingItem.run_id == latest_run.run_id, RankingItem.dt_id == dt_id
        )
    ).scalar_one_or_none()
    if item is None:
        return api_error(404, "DT_NOT_FOUND", f"DT {dt_id} not in latest ranking run")

    node = db.execute(select(Node).where(Node.dt_id == dt_id)).scalar_one_or_none()
    node_level = None
    if node is not None:
        dicts = _load_node_dicts(db, node.node_id, limit=30)
        node_level = classify_node_stress(
            dicts, thresholds=StressThresholds(stale_seconds=settings.stale_seconds)
        )

    tier, tier_note = assign_priority_tier(item.risk_percentile, node_level)
    return {
        "dt_id": dt_id,
        "rank": item.rank,
        "risk_score": item.risk_score,
        "risk_percentile": item.risk_percentile,
        "tier": tier,
        "tier_note": tier_note,
        "confidence_flag": item.confidence_flag,
        "reasons": json.loads(item.reasons_json),
        "node_id": node.node_id if node else None,
        "node_level": node_level,
        "stand_in": node.stand_in if node else False,
    }


@router.get("/alerts")
def list_alerts(
    severity: str | None = Query(default=None),
    acked: bool | None = Query(default=None),
    db: Session = Depends(get_db),
):
    stmt = select(AlertEvent).order_by(AlertEvent.id.desc())
    if severity is not None:
        stmt = stmt.where(AlertEvent.severity == severity)
    if acked is not None:
        stmt = stmt.where(AlertEvent.acked == acked)
    events = db.execute(stmt).scalars().all()
    return {
        "events": [
            {
                "id": e.id,
                "node_id": e.node_id,
                "ts": e.ts,
                "type": e.type,
                "severity": e.severity,
                "details": json.loads(e.details_json),
                "acked": e.acked,
                "acked_at": e.acked_at,
            }
            for e in events
        ]
    }


@router.post("/alerts/{alert_id}/ack")
def ack_alert(alert_id: int, db: Session = Depends(get_db)):
    ev = db.get(AlertEvent, alert_id)
    if ev is None:
        return api_error(404, "ALERT_NOT_FOUND", f"Alert {alert_id} not found")
    ev.acked = True
    ev.acked_at = _utc_now()
    db.commit()
    return {"id": ev.id, "acked": ev.acked, "acked_at": ev.acked_at}


@router.get("/config/thermal/{dt_id}")
def get_thermal_config(dt_id: str, db: Session = Depends(get_db)):
    rec = db.get(ThermalParamsRecord, dt_id)
    if rec is None:
        return api_error(404, "THERMAL_CONFIG_NOT_FOUND", f"No thermal config for {dt_id}")
    return {
        "dt_id": dt_id,
        "params": json.loads(rec.params_json),
        "updated_at": rec.updated_at,
        "param_source": rec.param_source,
    }


@router.put("/config/thermal/{dt_id}")
def put_thermal_config(dt_id: str, body: ThermalParamsIn, db: Session = Depends(get_db)):
    if db.get(DtAsset, dt_id) is None:
        return api_error(404, "DT_NOT_FOUND", f"DT {dt_id} not found")
    now_str = _utc_now()
    params_dict = body.model_dump(exclude={"param_source"})
    rec = db.get(ThermalParamsRecord, dt_id)
    if rec is None:
        rec = ThermalParamsRecord(
            dt_id=dt_id,
            params_json=json.dumps(params_dict),
            updated_at=now_str,
            param_source=body.param_source,
        )
        db.add(rec)
    else:
        rec.params_json = json.dumps(params_dict)
        rec.updated_at = now_str
        rec.param_source = body.param_source
    db.commit()
    return {"dt_id": dt_id, "params": params_dict, "updated_at": now_str, "param_source": body.param_source}


@router.get("/evaluation")
def get_evaluation(settings: Settings = Depends(get_app_settings)):
    metrics_path = Path(settings.ranking_dir) / "metrics.json"
    if not metrics_path.exists():
        return api_error(404, "METRICS_NOT_FOUND", "No evaluation metrics file found")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@router.post("/replay/start")
def start_replay(
    session_id: str = Query(...),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    sess = db.get(ReplaySession, session_id)
    if sess is None:
        return api_error(404, "REPLAY_SESSION_NOT_FOUND", f"Replay session {session_id} not found")
    now = datetime.now(UTC)
    active_nodes = db.execute(select(Node)).scalars().all()
    for n in active_nodes:
        try:
            seen = datetime.fromisoformat(n.last_seen)
            if (now - seen).total_seconds() <= settings.stale_seconds:
                return api_error(409, "LIVE_NODE_ACTIVE", f"Live node {n.node_id} is currently active")
        except ValueError:
            continue
    return {"status": "started", "session_id": session_id, "source": "replay"}


@router.post("/replay/stop")
def stop_replay():
    return {"status": "stopped"}


@router.get("/business-case")
def get_business_case_defaults():
    path = Path(__file__).resolve().parents[3] / "finance" / "assumptions.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {"assumptions": data["defaults"]}


@router.post("/business-case")
def post_business_case(body: BusinessCaseIn, db: Session = Depends(get_db)):
    inp = BusinessCaseInputs(**body.model_dump())
    results = run_business_case(inp)
    rec = BusinessCaseRun(
        ts=_utc_now(),
        assumptions_json=json.dumps(body.model_dump()),
        results_json=json.dumps(results),
    )
    db.add(rec)
    db.commit()
    return {"assumptions": body.model_dump(), "results": results}


def _compute_maintenance_plan(
    assumptions: CrewPlanAssumptions,
    db: Session,
    settings: Settings,
) -> tuple[dict | None, JSONResponse | None]:
    latest_run = db.execute(select(RankingRun).order_by(RankingRun.run_id.desc()).limit(1)).scalar_one_or_none()
    if latest_run is None:
        return None, api_error(404, "NO_RANKING_RUN", "No ranking run imported yet")

    items = db.execute(
        select(RankingItem).where(RankingItem.run_id == latest_run.run_id).order_by(RankingItem.rank.asc())
    ).scalars().all()
    if not items:
        return None, api_error(404, "EMPTY_RANKING", "Latest ranking run has no items")

    mode_by_dt: dict[str, str] = {}
    csv_path = Path(settings.ranking_dir) / "p4_candidate_ranking.csv"
    if csv_path.exists():
        try:
            cdf = pd.read_csv(csv_path, usecols=lambda c: c in ("dt_id", "failure_mode"))
            if "dt_id" in cdf.columns and "failure_mode" in cdf.columns:
                mode_by_dt = {str(r["dt_id"]): str(r["failure_mode"]) for _, r in cdf.iterrows()}
        except (OSError, ValueError):
            mode_by_dt = {}

    nodes = db.execute(select(Node).where(Node.dt_id.is_not(None))).scalars().all()
    node_by_dt = {n.dt_id: n for n in nodes}
    thresholds = StressThresholds(stale_seconds=settings.stale_seconds)

    rows = []
    for it in items:
        node = node_by_dt.get(it.dt_id)
        node_level = None
        if node is not None:
            node_level = classify_node_stress(_load_node_dicts(db, node.node_id, limit=30), thresholds=thresholds)
        tier, _ = assign_priority_tier(it.risk_percentile, node_level)
        rows.append(
            {
                "dt_id": it.dt_id,
                "rank": it.rank,
                "risk_score": it.risk_score,
                "risk_percentile": it.risk_percentile,
                "tier": tier,
                "reasons": it.reasons_json,
                "failure_mode": mode_by_dt.get(it.dt_id, "other"),
            }
        )

    plan = build_crew_day_plan(pd.DataFrame(rows), assumptions)
    plan["run_id"] = latest_run.run_id
    plan["model_version"] = latest_run.model_version
    return plan, None


@router.get("/maintenance-plan")
def get_maintenance_plan(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    plan, err = _compute_maintenance_plan(CrewPlanAssumptions(), db, settings)
    if err is not None:
        return err
    return plan


@router.post("/maintenance-plan")
def post_maintenance_plan(
    body: MaintenancePlanIn,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    assumptions = CrewPlanAssumptions(**body.model_dump())
    plan, err = _compute_maintenance_plan(assumptions, db, settings)
    if err is not None:
        return err
    return plan


@router.get("/fleet-loading")
def get_fleet_loading(settings: Settings = Depends(get_app_settings)):
    rank_dir = Path(settings.ranking_dir)
    summary_path = rank_dir / "fleet_loading_summary.json"
    if not summary_path.exists():
        return api_error(404, "FLEET_LOADING_NOT_FOUND", "Fleet loading summary not generated yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hotspots_path = rank_dir / "feeder_hotspots.csv"
    hotspots = []
    if hotspots_path.exists():
        hotspots = pd.read_csv(hotspots_path).head(30).to_dict(orient="records")
    return {"summary": summary, "feeder_hotspots": hotspots}


@router.get("/simulator/scenarios")
def list_simulator_scenarios():
    return {"scenarios": {k: v["label"] for k, v in SCENARIO_PROFILES.items()}}


@router.post("/simulator/run")
def run_simulator(
    body: SimulatorRunIn,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    try:
        sim_out = run_virtual_node_scenario(
            db,
            settings,
            dt_id=body.dt_id,
            scenario=body.scenario,
            node_id=body.node_id,
            n_steps=body.n_steps,
            step_seconds=body.step_seconds,
            source="live",
        )
    except LookupError as exc:
        return api_error(404, "DT_NOT_FOUND", str(exc))
    except ValueError as exc:
        return api_error(422, "INVALID_SCENARIO", str(exc))

    latest_run = db.execute(select(RankingRun).order_by(RankingRun.run_id.desc()).limit(1)).scalar_one_or_none()
    if latest_run is not None:
        item = db.execute(
            select(RankingItem).where(RankingItem.run_id == latest_run.run_id, RankingItem.dt_id == body.dt_id)
        ).scalar_one_or_none()
        if item is not None:
            tier, note = assign_priority_tier(item.risk_percentile, sim_out["node_level"])
            sim_out["effective_tier"] = tier
            sim_out["tier_note"] = note
    return sim_out


@router.post("/simulator/reset")
def reset_simulator(db: Session = Depends(get_db)):
    return reset_virtual_nodes(db)


@router.post("/replay/seed")
def seed_replay(
    session_id: str = Query(default="demo-overload-01"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    sess = ensure_default_replay_session(db, settings, session_id=session_id)
    return {"session_id": sess.session_id, "recorded_at": sess.recorded_at, "description": sess.description}
