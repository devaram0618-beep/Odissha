"""Business-case financial model (Blueprint Section 23.3 / FIN-T01)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BusinessCaseInputs:
    n_dts: int
    annual_failure_rate: float
    capture_k: float
    k_fraction: float
    preventable_share_s: float
    avoidable_cost_cf: float
    inspection_cost_ci: float
    budgeted_inspection_bi: float
    n_nodes: int
    installed_cost_per_node_cn: float
    node_life_years: float
    dev_cost_cdev: float
    annual_om_com: float
    horizon_years: int
    discount_rate: float


def compute_irr(cash_flows: list[float], tol: float = 1e-6, max_iter: int = 200) -> float | None:
    """Compute IRR as rate r where NPV(r) = 0; return None if no unique sign-change root."""
    if not cash_flows or all(cf >= 0 for cf in cash_flows) or all(cf <= 0 for cf in cash_flows):
        return None

    def npv_at(r: float) -> float:
        return sum(cf / ((1.0 + r) ** t) for t, cf in enumerate(cash_flows))

    low, high = -0.95, 10.0
    f_low, f_high = npv_at(low), npv_at(high)
    if f_low * f_high > 0:
        return None

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        f_mid = npv_at(mid)
        if abs(f_mid) < tol:
            return mid
        if f_low * f_mid <= 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid
    return 0.5 * (low + high)


def run_business_case(inp: BusinessCaseInputs) -> dict:
    """Compute annual benefit, cash flows, NPV, ROI, payback, and IRR per Section 23.3."""
    expected_breakdowns = inp.n_dts * inp.annual_failure_rate
    captured_breakdowns = expected_breakdowns * inp.capture_k
    avoided_breakdowns = captured_breakdowns * inp.preventable_share_s
    annual_benefit = avoided_breakdowns * inp.avoidable_cost_cf

    incremental_inspection = max(
        0.0, inp.k_fraction * inp.n_dts * inp.inspection_cost_ci - inp.budgeted_inspection_bi
    )
    annual_cost_amortized = (
        incremental_inspection
        + (inp.n_nodes * inp.installed_cost_per_node_cn) / inp.node_life_years
        + inp.annual_om_com
    )

    cf_0 = -(inp.dev_cost_cdev + inp.n_nodes * inp.installed_cost_per_node_cn)
    cf_annual = annual_benefit - incremental_inspection - inp.annual_om_com
    cash_flows = [cf_0] + [cf_annual for _ in range(inp.horizon_years)]

    npv = sum(cf / ((1.0 + inp.discount_rate) ** t) for t, cf in enumerate(cash_flows))
    total_benefits = annual_benefit * inp.horizon_years
    total_costs = (
        inp.dev_cost_cdev
        + inp.n_nodes * inp.installed_cost_per_node_cn
        + (incremental_inspection + inp.annual_om_com) * inp.horizon_years
    )
    roi = ((total_benefits - total_costs) / total_costs) if total_costs > 0 else None

    # Interpolated payback period (years)
    payback_years: float | None = None
    cum = cf_0
    if cum >= 0:
        payback_years = 0.0
    else:
        for t in range(1, inp.horizon_years + 1):
            prev_cum = cum
            cum += cf_annual
            if cum >= 0 and cf_annual > 0:
                payback_years = (t - 1) + (-prev_cum / cf_annual)
                break

    irr = compute_irr(cash_flows)

    return {
        "expected_breakdowns_per_year": expected_breakdowns,
        "captured_breakdowns_per_year": captured_breakdowns,
        "avoided_breakdowns_per_year": avoided_breakdowns,
        "annual_benefit": annual_benefit,
        "incremental_inspection_cost": incremental_inspection,
        "annual_cost_amortized": annual_cost_amortized,
        "cash_flows": [
            {"year": t, "cash_flow": cf} for t, cf in enumerate(cash_flows)
        ],
        "npv": npv,
        "roi": roi,
        "payback_years": payback_years,
        "irr": irr,
    }
