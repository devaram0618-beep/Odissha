"""Tests for shared thermal-ageing module (TH-T01)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from triagegrid_ml.thermal import (
    ThermalParams,
    compute_k,
    equivalent_ageing_factor,
    thermal_step,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "k,theta_a,d_to_prev,dt_s",
    [
        (0.5, 25.0, 0.0, 60.0),
        (1.0, 30.0, 45.0, 1800.0),
        (1.2, 35.0, 20.0, 120.0),
        (0.2, 10.0, 10.0, 2.0),
        (1.5, 45.0, 50.0, 300.0),
    ],
)
def test_python_thermal_matches_independent_hand_calc_th_t01(
    k: float, theta_a: float, d_to_prev: float, dt_s: float
) -> None:
    """TH-T01: Relative error under 1e-6 vs independent formula evaluation."""
    p = ThermalParams()
    res = thermal_step(k=k, theta_a_c=theta_a, d_to_prev=d_to_prev, dt_s=dt_s, params=p)

    # Independent calculation directly from Section 8.8 equations
    expected_d_to_ss = p.d_to_r * (((1.0 + p.r_loss * (k**2)) / (1.0 + p.r_loss)) ** p.n_exp)
    expected_d_to = d_to_prev + (dt_s / p.tau_to_s) * (expected_d_to_ss - d_to_prev)
    expected_d_h = p.d_h_r * (k ** (2.0 * p.m_exp))
    expected_theta_h = theta_a + expected_d_to + expected_d_h
    expected_faa = math.exp(15000.0 / 383.0 - 15000.0 / (expected_theta_h + 273.0))
    expected_v_iec = 2.0 ** ((expected_theta_h - 98.0) / 6.0)

    assert res.d_to_ss == pytest.approx(expected_d_to_ss, rel=1e-6)
    assert res.d_to == pytest.approx(expected_d_to, rel=1e-6)
    assert res.d_h == pytest.approx(expected_d_h, rel=1e-6)
    assert res.theta_h == pytest.approx(expected_theta_h, rel=1e-6)
    assert res.faa == pytest.approx(expected_faa, rel=1e-6)
    assert res.v_iec == pytest.approx(expected_v_iec, rel=1e-6)


def test_golden_vectors_present_and_consistent() -> None:
    golden_path = ROOT / "shared" / "golden_thermal.json"
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    assert len(data["cases"]) == 20
    params = ThermalParams(**data["params"])

    for case in data["cases"]:
        if case["kind"] == "step":
            res = thermal_step(
                k=case["k"],
                theta_a_c=case["theta_a_c"],
                d_to_prev=case["d_to_prev"],
                dt_s=case["dt_s"],
                params=params,
            )
            assert res.theta_h == pytest.approx(case["expected"]["theta_h"], rel=1e-9)
            assert res.faa == pytest.approx(case["expected"]["faa"], rel=1e-9)
        else:
            d_to = case["d_to_init"]
            faas, dts = [], []
            for st in case["steps"]:
                res = thermal_step(st["k"], st["theta_a_c"], d_to, st["dt_s"], params)
                d_to = res.d_to
                faas.append(res.faa)
                dts.append(st["dt_s"])
            f_eqa, lol = equivalent_ageing_factor(faas, dts)
            assert f_eqa == pytest.approx(case["expected"]["f_eqa"], rel=1e-9)
            assert lol == pytest.approx(case["expected"]["lol_hours"], rel=1e-9)


def test_compute_k_and_validation() -> None:
    assert compute_k(1.5, 1.0) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        compute_k(1.0, 0.0)
    with pytest.raises(ValueError):
        compute_k(-0.1, 1.0)
