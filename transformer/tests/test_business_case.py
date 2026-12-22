"""Tests for business-case financial model (FIN-T01, Section 23.3)."""

from __future__ import annotations

import pytest

from finance.business_case import BusinessCaseInputs, run_business_case


def test_fin_t01_matches_hand_calculation():
    inp = BusinessCaseInputs(
        n_dts=1000,
        annual_failure_rate=0.05,
        capture_k=0.40,
        k_fraction=0.10,
        preventable_share_s=0.50,
        avoidable_cost_cf=100000.0,
        inspection_cost_ci=1000.0,
        budgeted_inspection_bi=100000.0,  # redirect mode -> incremental C_i = 0
        n_nodes=10,
        installed_cost_per_node_cn=2000.0,
        node_life_years=5.0,
        dev_cost_cdev=100000.0,
        annual_om_com=10000.0,
        horizon_years=3,
        discount_rate=0.10,
    )
    res = run_business_case(inp)

    # Hand calc: F = 50, F_cap = 20, A = 10, B = 1,000,000
    assert res["expected_breakdowns_per_year"] == pytest.approx(50.0)
    assert res["captured_breakdowns_per_year"] == pytest.approx(20.0)
    assert res["avoided_breakdowns_per_year"] == pytest.approx(10.0)
    assert res["annual_benefit"] == pytest.approx(1_000_000.0)
    assert res["incremental_inspection_cost"] == pytest.approx(0.0)
    # CF_0 = -(100,000 + 20,000) = -120,000; CF_t = 1,000,000 - 10,000 = 990,000
    assert res["cash_flows"][0]["cash_flow"] == pytest.approx(-120_000.0)
    assert res["cash_flows"][1]["cash_flow"] == pytest.approx(990_000.0)
    expected_npv = -120000.0 + 990000.0 / 1.1 + 990000.0 / (1.1**2) + 990000.0 / (1.1**3)
    assert res["npv"] == pytest.approx(expected_npv, rel=1e-6)
    assert res["payback_years"] == pytest.approx(120000.0 / 990000.0, rel=1e-6)
    assert res["irr"] is not None and res["irr"] > 1.0
