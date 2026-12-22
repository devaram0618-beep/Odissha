"""SQLAlchemy 2.x models and SQLite session factory (Section 12.1)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """Declarative base for all TriageGrid tables."""


class DtAsset(Base):
    __tablename__ = "dt_asset"

    dt_id: Mapped[str] = mapped_column(String, primary_key=True)
    display_name: Mapped[str] = mapped_column(String, nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False, default="masked_dataset")
    capacity_kva: Mapped[float | None] = mapped_column(Float, nullable=True)
    rated_current_a: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class RankingRun(Base):
    __tablename__ = "ranking_run"

    run_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    horizon_months: Mapped[int] = mapped_column(Integer, nullable=False)
    data_cutoff: Mapped[str] = mapped_column(String, nullable=False)
    metrics_ref: Mapped[str | None] = mapped_column(String, nullable=True)


class RankingItem(Base):
    __tablename__ = "ranking_item"
    __table_args__ = (Index("ix_ranking_item_run_rank", "run_id", "rank"),)

    run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ranking_run.run_id"), primary_key=True
    )
    dt_id: Mapped[str] = mapped_column(
        String, ForeignKey("dt_asset.dt_id"), primary_key=True
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_percentile: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_flag: Mapped[str] = mapped_column(String, nullable=False, default="ok")
    reasons_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")


class Node(Base):
    __tablename__ = "node"

    node_id: Mapped[str] = mapped_column(String, primary_key=True)
    dt_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("dt_asset.dt_id"), nullable=True
    )
    stand_in: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fw_version: Mapped[str] = mapped_column(String, nullable=False, default="0.1.0")
    last_seen: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, default="ONLINE")


class Telemetry(Base):
    __tablename__ = "telemetry"
    __table_args__ = (
        UniqueConstraint("node_id", "boot_id", "seq", name="uq_telemetry_dedupe"),
        Index("ix_telemetry_node_ts", "node_id", "ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_id: Mapped[str] = mapped_column(
        String, ForeignKey("node.node_id"), nullable=False
    )
    boot_id: Mapped[str] = mapped_column(String, nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    ts: Mapped[str] = mapped_column(String, nullable=False)
    ts_src: Mapped[str] = mapped_column(String, nullable=False)
    recv_ts: Mapped[str] = mapped_column(String, nullable=False)
    v: Mapped[float | None] = mapped_column(Float, nullable=True)
    i: Mapped[float | None] = mapped_column(Float, nullable=True)
    p: Mapped[float | None] = mapped_column(Float, nullable=True)
    pf: Mapped[float | None] = mapped_column(Float, nullable=True)
    f: Mapped[float | None] = mapped_column(Float, nullable=True)
    e_wh: Mapped[float | None] = mapped_column(Float, nullable=True)
    t_body: Mapped[float | None] = mapped_column(Float, nullable=True)
    t_amb: Mapped[float | None] = mapped_column(Float, nullable=True)
    k: Mapped[float | None] = mapped_column(Float, nullable=True)
    faa: Mapped[float | None] = mapped_column(Float, nullable=True)
    theta_h: Mapped[float | None] = mapped_column(Float, nullable=True)
    valid_elec: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    valid_body: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    valid_amb: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    flags_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    source: Mapped[str] = mapped_column(String, nullable=False, default="live")


class StressSummary(Base):
    __tablename__ = "stress_summary"
    __table_args__ = (Index("ix_stress_node_end", "node_id", "window_end"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_id: Mapped[str] = mapped_column(
        String, ForeignKey("node.node_id"), nullable=False
    )
    window_start: Mapped[str] = mapped_column(String, nullable=False)
    window_end: Mapped[str] = mapped_column(String, nullable=False)
    k_peak: Mapped[float | None] = mapped_column(Float, nullable=True)
    t_body_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    faa_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    f_eqa: Mapped[float | None] = mapped_column(Float, nullable=True)
    lol_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
    level: Mapped[str] = mapped_column(String, nullable=False)


class AlertEvent(Base):
    __tablename__ = "alert_event"
    __table_args__ = (Index("ix_alert_acked_ts", "acked", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_id: Mapped[str] = mapped_column(
        String, ForeignKey("node.node_id"), nullable=False
    )
    ts: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str] = mapped_column(String, nullable=False)
    severity: Mapped[str] = mapped_column(String, nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    acked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    acked_at: Mapped[str | None] = mapped_column(String, nullable=True)


class ThermalParamsRecord(Base):
    __tablename__ = "thermal_params"

    dt_id: Mapped[str] = mapped_column(
        String, ForeignKey("dt_asset.dt_id"), primary_key=True
    )
    params_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)
    param_source: Mapped[str] = mapped_column(String, nullable=False)


class CalibrationRun(Base):
    __tablename__ = "calibration_run"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_id: Mapped[str] = mapped_column(
        String, ForeignKey("node.node_id"), nullable=False
    )
    ts: Mapped[str] = mapped_column(String, nullable=False)
    quantity: Mapped[str] = mapped_column(String, nullable=False)
    reference_value: Mapped[float] = mapped_column(Float, nullable=False)
    measured_value: Mapped[float] = mapped_column(Float, nullable=False)
    offset: Mapped[float] = mapped_column(Float, nullable=False)
    gain: Mapped[float] = mapped_column(Float, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class ReplaySession(Base):
    __tablename__ = "replay_session"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    recorded_at: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    file_ref: Mapped[str] = mapped_column(String, nullable=False)


class BusinessCaseRun(Base):
    __tablename__ = "business_case_run"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[str] = mapped_column(String, nullable=False)
    assumptions_json: Mapped[str] = mapped_column(Text, nullable=False)
    results_json: Mapped[str] = mapped_column(Text, nullable=False)


def create_db_engine(db_path: str):
    """Create SQLite engine with WAL mode and foreign keys enabled."""
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{db_path}"
    else:
        url = "sqlite:///:memory:"

    engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, _connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        if db_path != ":memory:":
            cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.close()

    return engine


def init_db(engine) -> sessionmaker[Session]:
    """Create all tables and return a sessionmaker."""
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)
