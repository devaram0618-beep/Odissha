"""Crew-day maintenance planner under a budget (planned vs emergency cost)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ML_SRC = str(_REPO_ROOT / "ml" / "src")
if _ML_SRC not in sys.path:
    sys.path.insert(0, _ML_SRC)

from triagegrid_ml.features.p4_features import recommend_spares


@dataclass(frozen=True)
class CrewPlanAssumptions:
    budget_inr: float = 50000.0
    cost_per_crew_day_inr: float = 5000.0
    inspections_per_crew_day: int = 4
    planned_maint_cost_inr: float = 6000.0
    emergency_breakdown_cost_inr: float = 150000.0
    preventable_share_s: float = 0.30
    planned_outage_hours: float = 4.0
    emergency_outage_hours: float = 48.0


def _parse_reasons(raw: object) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
        return [x.strip() for x in raw.split(";") if x.strip()]
    return []


def _infer_tier(row: pd.Series) -> str:
    if "tier" in row and pd.notna(row["tier"]):
        return str(row["tier"])
    pct = float(row.get("risk_percentile", 0.0) or 0.0)
    if pct >= 95.0:
        return "P1"
    if pct >= 80.0:
        return "P2"
    return "P3"


def build_crew_day_plan(
    ranked_df: pd.DataFrame,
    assumptions: CrewPlanAssumptions = CrewPlanAssumptions(),
) -> dict:
    """Turn a ranked DT list into a budgeted crew-day schedule with cost and downtime avoided."""
    assump_dict = {
        "budget_inr": assumptions.budget_inr,
        "cost_per_crew_day_inr": assumptions.cost_per_crew_day_inr,
        "inspections_per_crew_day": assumptions.inspections_per_crew_day,
        "planned_maint_cost_inr": assumptions.planned_maint_cost_inr,
        "emergency_breakdown_cost_inr": assumptions.emergency_breakdown_cost_inr,
        "preventable_share_s": assumptions.preventable_share_s,
        "planned_outage_hours": assumptions.planned_outage_hours,
        "emergency_outage_hours": assumptions.emergency_outage_hours,
    }
    if (
        ranked_df.empty
        or assumptions.budget_inr <= 0
        or assumptions.cost_per_crew_day_inr <= 0
        or assumptions.inspections_per_crew_day <= 0
    ):
        return {
            "crew_days_allocated": 0,
            "dt_count_scheduled": 0,
            "total_inspection_cost_inr": 0.0,
            "total_planned_maint_cost_inr": 0.0,
            "expected_avoided_breakdowns": 0.0,
            "expected_downtime_avoided_hours": 0.0,
            "expected_gross_savings_inr": 0.0,
            "net_expected_benefit_inr": 0.0,
            "assumptions": assump_dict,
            "schedule": [],
        }

    max_crew_days = int(assumptions.budget_inr // assumptions.cost_per_crew_day_inr)
    max_dts = max_crew_days * assumptions.inspections_per_crew_day
    selected = ranked_df.sort_values("rank").head(max_dts).copy().reset_index(drop=True)

    schedule = []
    for idx, row in selected.iterrows():
        day_num = (idx // assumptions.inspections_per_crew_day) + 1
        reasons = _parse_reasons(row.get("reasons", []))
        failure_mode = str(row.get("failure_mode", "other") or "other")
        schedule.append(
            {
                "crew_day": int(day_num),
                "rank": int(row["rank"]),
                "dt_id": str(row["dt_id"]),
                "tier": _infer_tier(row),
                "risk_score": float(row["risk_score"]),
                "failure_mode": failure_mode,
                "reasons": "; ".join(reasons) if reasons else "fleet risk",
                "spares_recommended": recommend_spares(failure_mode, reasons),
            }
        )

    crew_days_used = (len(selected) + assumptions.inspections_per_crew_day - 1) // assumptions.inspections_per_crew_day
    total_inspection_cost = crew_days_used * assumptions.cost_per_crew_day_inr
    total_planned_maint_cost = len(selected) * assumptions.planned_maint_cost_inr
    expected_breakdowns_in_set = float(selected["risk_score"].sum())
    expected_avoided_breakdowns = expected_breakdowns_in_set * assumptions.preventable_share_s
    net_outage_saved_per_event = max(0.0, assumptions.emergency_outage_hours - assumptions.planned_outage_hours)
    expected_downtime_avoided_hours = expected_avoided_breakdowns * net_outage_saved_per_event
    expected_gross_savings_inr = expected_avoided_breakdowns * assumptions.emergency_breakdown_cost_inr
    net_expected_benefit_inr = expected_gross_savings_inr - total_inspection_cost - total_planned_maint_cost

    # Break-even score above which inspecting + planned maintenance yields positive net marginal value
    per_dt_inspection_cost = assumptions.cost_per_crew_day_inr / assumptions.inspections_per_crew_day
    unit_action_cost = per_dt_inspection_cost + assumptions.planned_maint_cost_inr
    value_per_risk = assumptions.preventable_share_s * assumptions.emergency_breakdown_cost_inr
    breakeven_score = (unit_action_cost / value_per_risk) if value_per_risk > 0 else 1.0
    marginal_positive_count = int((ranked_df["risk_score"] >= breakeven_score).sum())

    return {
        "crew_days_allocated": int(crew_days_used),
        "dt_count_scheduled": len(selected),
        "total_inspection_cost_inr": float(total_inspection_cost),
        "total_planned_maint_cost_inr": float(total_planned_maint_cost),
        "expected_avoided_breakdowns": float(expected_avoided_breakdowns),
        "expected_downtime_avoided_hours": float(expected_downtime_avoided_hours),
        "expected_gross_savings_inr": float(expected_gross_savings_inr),
        "net_expected_benefit_inr": float(net_expected_benefit_inr),
        "marginal_breakeven_score": float(breakeven_score),
        "marginal_positive_dt_count": marginal_positive_count,
        "assumptions": assump_dict,
        "schedule": schedule,
    }
