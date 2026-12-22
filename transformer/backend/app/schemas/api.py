"""Pydantic v2 request and response schemas (Section 11.2 & 11.3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ValidityFlags(BaseModel):
    elec: bool = True
    body: bool = True
    amb: bool = True


class TelemetrySampleIn(BaseModel):
    seq: int = Field(ge=0)
    ts: str
    ts_src: Literal["ntp", "uptime"] = "ntp"
    uptime_ms: int = Field(ge=0)
    v: float | None = None
    i: float | None = None
    p: float | None = None
    pf: float | None = None
    f: float | None = None
    e_wh: float | None = None
    t_body: float | None = None
    t_amb: float | None = None
    k: float | None = None
    faa: float | None = None
    theta_h: float | None = None
    valid: ValidityFlags = Field(default_factory=ValidityFlags)
    flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ranges_when_valid(self) -> TelemetrySampleIn:
        if self.valid.elec:
            if self.v is not None and not (0.0 <= self.v <= 300.0):
                raise ValueError("v out of range [0, 300]")
            if self.i is not None and not (0.0 <= self.i <= 120.0):
                raise ValueError("i out of range [0, 120]")
        if self.valid.body and self.t_body is not None and not (-55.0 <= self.t_body <= 125.0):
            raise ValueError("t_body out of range [-55, 125]")
        if self.valid.amb and self.t_amb is not None and not (-55.0 <= self.t_amb <= 125.0):
            raise ValueError("t_amb out of range [-55, 125]")
        return self


class TelemetryBatchIn(BaseModel):
    schema_name: Literal["tg.telemetry.v1"] = Field(alias="schema")
    node_id: str = Field(min_length=1, max_length=64)
    fw_version: str = Field(min_length=1, max_length=32)
    boot_id: str = Field(min_length=1, max_length=64)
    rssi: int | None = None
    samples: list[TelemetrySampleIn] = Field(min_length=1, max_length=10)

    model_config = {"populate_by_name": True}


class TelemetryAckOut(BaseModel):
    accepted: int
    duplicates: int
    acked_upto_seq: int


class NodeBindIn(BaseModel):
    dt_id: str = Field(min_length=1)
    stand_in: bool = True


class ThermalParamsIn(BaseModel):
    d_to_r: float = Field(gt=0.0)
    d_h_r: float = Field(gt=0.0)
    r_loss: float = Field(gt=0.0)
    n_exp: float = Field(gt=0.0)
    m_exp: float = Field(gt=0.0)
    tau_to_s: float = Field(gt=0.0)
    i_rated_a: float = Field(gt=0.0, default=1.0)
    param_source: str = "manual"


class RankingImportIn(BaseModel):
    file_path: str | None = None
    model_version: str = "v1"
    horizon_months: int = Field(ge=1, default=3)
    data_cutoff: str = "2026-12-01"
    rows: list[dict] | None = None


class BusinessCaseIn(BaseModel):
    n_dts: int = Field(gt=0)
    annual_failure_rate: float = Field(ge=0.0, le=1.0)
    capture_k: float = Field(ge=0.0, le=1.0)
    k_fraction: float = Field(gt=0.0, le=1.0, default=0.10)
    preventable_share_s: float = Field(ge=0.0, le=1.0)
    avoidable_cost_cf: float = Field(ge=0.0)
    inspection_cost_ci: float = Field(ge=0.0)
    budgeted_inspection_bi: float = Field(ge=0.0, default=0.0)
    n_nodes: int = Field(ge=0)
    installed_cost_per_node_cn: float = Field(ge=0.0)
    node_life_years: float = Field(gt=0.0, default=5.0)
    dev_cost_cdev: float = Field(ge=0.0, default=0.0)
    annual_om_com: float = Field(ge=0.0, default=0.0)
    horizon_years: int = Field(ge=1, le=20, default=5)
    discount_rate: float = Field(ge=0.0, le=1.0, default=0.10)


class SimulatorRunIn(BaseModel):
    dt_id: str = Field(min_length=1)
    node_id: str = Field(min_length=1, max_length=64, default="TG-SIM-01")
    scenario: Literal["normal", "sustained_overload", "thermal_runaway", "probe_fault_e02"] = (
        "sustained_overload"
    )
    n_steps: int = Field(ge=1, le=200, default=20)
    step_seconds: float = Field(gt=0.1, le=60.0, default=2.0)


class MaintenancePlanIn(BaseModel):
    budget_inr: float = Field(gt=0.0, default=50000.0)
    cost_per_crew_day_inr: float = Field(gt=0.0, default=5000.0)
    inspections_per_crew_day: int = Field(ge=1, le=50, default=4)
    planned_maint_cost_inr: float = Field(ge=0.0, default=6000.0)
    emergency_breakdown_cost_inr: float = Field(ge=0.0, default=150000.0)
    preventable_share_s: float = Field(ge=0.0, le=1.0, default=0.30)
    planned_outage_hours: float = Field(ge=0.0, default=4.0)
    emergency_outage_hours: float = Field(ge=0.0, default=48.0)
