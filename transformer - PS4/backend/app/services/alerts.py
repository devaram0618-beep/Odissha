"""Alert manager: one event per stress/fault transition (Section 11.5)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from app.models.db import AlertEvent
from sqlalchemy import select
from sqlalchemy.orm import Session


def maybe_create_transition_alert(
    db: Session,
    node_id: str,
    new_level: str,
    over_safe_limit: bool = False,
    ts_utc: str | None = None,
) -> AlertEvent | None:
    """Create an alert event only on transition into ELEVATED, HIGH, INVALID, or OVER_SAFE_LIMIT."""
    now_str = ts_utc or datetime.now(UTC).isoformat()

    if over_safe_limit:
        last_safe = db.execute(
            select(AlertEvent)
            .where(AlertEvent.node_id == node_id, AlertEvent.type == "OVER_SAFE_LIMIT")
            .order_by(AlertEvent.id.desc())
            .limit(1)
        ).scalar_one_or_none()
        if last_safe is None or last_safe.acked:
            ev = AlertEvent(
                node_id=node_id,
                ts=now_str,
                type="OVER_SAFE_LIMIT",
                severity="critical",
                details_json=json.dumps({"message": "Body temperature exceeded safe limit"}),
            )
            db.add(ev)
            return ev

    if new_level not in ("ELEVATED", "HIGH", "INVALID"):
        return None

    last_level_ev = db.execute(
        select(AlertEvent)
        .where(AlertEvent.node_id == node_id, AlertEvent.type.in_(["STRESS_ELEVATED", "STRESS_HIGH", "NODE_INVALID"]))
        .order_by(AlertEvent.id.desc())
        .limit(1)
    ).scalar_one_or_none()

    event_type = f"STRESS_{new_level}" if new_level in ("ELEVATED", "HIGH") else "NODE_INVALID"
    if last_level_ev is not None and last_level_ev.type == event_type and not last_level_ev.acked:
        return None

    severity_map = {"HIGH": "critical", "ELEVATED": "warning", "INVALID": "info"}
    ev = AlertEvent(
        node_id=node_id,
        ts=now_str,
        type=event_type,
        severity=severity_map[new_level],
        details_json=json.dumps({"level": new_level}),
    )
    db.add(ev)
    return ev
