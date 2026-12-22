"""Asymmetric deviation cost, newsvendor planning quantile, and rupee savings."""

from __future__ import annotations

import numpy as np


def newsvendor_tau(cu: float, co: float) -> float:
    """Optimal planning quantile tau = Cu / (Cu + Co)."""
    denom = float(cu) + float(co)
    if denom <= 0:
        return 0.50
    return float(np.clip(cu / denom, 0.01, 0.99))


def interpolate_quantile(q_preds: dict[float, np.ndarray], tau: float) -> np.ndarray:
    """Piecewise-linear interpolation across pre-trained quantile predictions."""
    qs = sorted(q_preds.keys())
    if tau <= qs[0]:
        return q_preds[qs[0]]
    if tau >= qs[-1]:
        return q_preds[qs[-1]]
    for i in range(len(qs) - 1):
        q_lo, q_hi = qs[i], qs[i + 1]
        if q_lo <= tau <= q_hi:
            w = (tau - q_lo) / (q_hi - q_lo)
            return ((1.0 - w) * q_preds[q_lo] + w * q_preds[q_hi]).astype(np.float32)
    return q_preds[0.50]


def compute_annual_savings(
    abs_dev_baseline_raw_kwh: float,
    abs_dev_model_raw_kwh: float,
    avg_multiplying_factor: float,
    days_evaluated: int,
    cost_per_kwh_inr: float,
) -> float:
    """Scale raw meter deviation reduction by MF and annualize to INR/year."""
    if days_evaluated <= 0:
        return 0.0
    raw_saved = max(0.0, abs_dev_baseline_raw_kwh - abs_dev_model_raw_kwh)
    physical_kwh_saved_annual = raw_saved * avg_multiplying_factor * (365.0 / days_evaluated)
    return float(physical_kwh_saved_annual * cost_per_kwh_inr)
