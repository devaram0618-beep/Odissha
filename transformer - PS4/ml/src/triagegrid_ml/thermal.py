"""Shared IEC 60076-7 / IEEE C57.91 thermal-ageing model (Blueprint Section 8.8).

All time constants (tau_to_s) and time steps (dt_s) are in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ThermalParams:
    """Thermal model parameters for a transformer or bench proxy."""

    d_to_r: float = 45.0
    d_h_r: float = 25.0
    r_loss: float = 5.0
    n_exp: float = 0.8
    m_exp: float = 0.8
    tau_to_s: float = 1800.0


@dataclass(frozen=True)
class ThermalStepResult:
    """Output of a single thermal integration step."""

    k: float
    d_to_ss: float
    d_to: float
    d_h: float
    theta_h: float
    faa: float
    v_iec: float


def compute_k(i_a: float, i_rated_a: float) -> float:
    """Compute per-unit loading K = I / I_rated."""
    if i_rated_a <= 0.0:
        raise ValueError("i_rated_a must be positive")
    if i_a < 0.0:
        raise ValueError("i_a cannot be negative")
    return i_a / i_rated_a


def steady_top_oil_rise(k: float, params: ThermalParams) -> float:
    """Steady-state top-oil temperature rise over ambient (C)."""
    ratio = (1.0 + params.r_loss * (k * k)) / (1.0 + params.r_loss)
    return params.d_to_r * (ratio ** params.n_exp)


def hot_spot_rise(k: float, params: ThermalParams) -> float:
    """Hot-spot rise over top-oil temperature (C)."""
    if k == 0.0:
        return 0.0
    return params.d_h_r * (k ** (2.0 * params.m_exp))


def ieee_faa(theta_h_c: float) -> float:
    """IEEE C57.91 ageing acceleration factor (110 C reference)."""
    return math.exp(15000.0 / 383.0 - 15000.0 / (theta_h_c + 273.0))


def iec_v(theta_h_c: float) -> float:
    """IEC 60076-7 relative ageing rate (normal thermally-upgraded/kraft paper, 98 C ref)."""
    return 2.0 ** ((theta_h_c - 98.0) / 6.0)


def thermal_step(
    k: float,
    theta_a_c: float,
    d_to_prev: float,
    dt_s: float,
    params: ThermalParams = ThermalParams(),
) -> ThermalStepResult:
    """Advance the first-order top-oil thermal model by dt_s seconds."""
    if params.tau_to_s <= 0.0:
        raise ValueError("tau_to_s must be positive")
    if dt_s < 0.0:
        raise ValueError("dt_s cannot be negative")

    d_to_ss = steady_top_oil_rise(k, params)
    alpha = min(1.0, dt_s / params.tau_to_s)
    d_to = d_to_prev + alpha * (d_to_ss - d_to_prev)
    d_h = hot_spot_rise(k, params)
    theta_h = theta_a_c + d_to + d_h
    return ThermalStepResult(
        k=k,
        d_to_ss=d_to_ss,
        d_to=d_to,
        d_h=d_h,
        theta_h=theta_h,
        faa=ieee_faa(theta_h),
        v_iec=iec_v(theta_h),
    )


def equivalent_ageing_factor(faa_values: list[float], dt_values_s: list[float]) -> tuple[float, float]:
    """Return (F_EQA, loss_of_life_hours) over a sequence of intervals."""
    if len(faa_values) != len(dt_values_s):
        raise ValueError("faa_values and dt_values_s must have the same length")
    total_dt = sum(dt_values_s)
    if total_dt <= 0.0:
        return 0.0, 0.0
    f_eqa = sum(f * dt for f, dt in zip(faa_values, dt_values_s)) / total_dt
    lol_hours = f_eqa * (total_dt / 3600.0)
    return f_eqa, lol_hours
