"""Rolling-window backtest with bootstrap confidence intervals (Sec 9.8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from triagegrid_ml.eval.metrics import precision_recall_at_k


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_frac: float,
    metric_key: str = "capture",
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point estimate and 95% bootstrap CI over DTs for top-k capture or precision."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    point = precision_recall_at_k(y_true, y_score, k_frac)[metric_key]
    if n < 2:
        return {"mean": point, "ci_low": point, "ci_high": point}

    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = precision_recall_at_k(y_true[idx], y_score[idx], k_frac)[metric_key]

    return {
        "mean": float(point),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
    }


def rolling_window_backtest(
    snapshots_scored: pd.DataFrame,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Evaluate rolling cutoff windows (e.g., 1 Jan -> Feb-May, 1 Feb -> Mar-Jun).

    snapshots_scored must contain columns: ['cutoff', 'y', 'y_score'].
    """
    if snapshots_scored.empty:
        return {"windows": [], "aggregate": {}}

    windows = []
    for cutoff, grp in snapshots_scored.groupby("cutoff", sort=True):
        y_t = grp["y"].to_numpy(dtype=int)
        y_s = grp["y_score"].to_numpy(dtype=float)
        windows.append(
            {
                "cutoff": str(cutoff),
                "n_dts": len(grp),
                "n_positives": int(np.sum(y_t)),
                "top_10_capture": bootstrap_metric_ci(y_t, y_s, 0.10, "capture", n_boot, seed),
                "top_20_capture": bootstrap_metric_ci(y_t, y_s, 0.20, "capture", n_boot, seed),
            }
        )

    y_all = snapshots_scored["y"].to_numpy(dtype=int)
    s_all = snapshots_scored["y_score"].to_numpy(dtype=float)
    aggregate = {
        "n_windows": len(windows),
        "total_snapshots": len(snapshots_scored),
        "total_positives": int(np.sum(y_all)),
        "top_10_capture": bootstrap_metric_ci(y_all, s_all, 0.10, "capture", n_boot, seed),
        "top_20_capture": bootstrap_metric_ci(y_all, s_all, 0.20, "capture", n_boot, seed),
    }
    return {"windows": windows, "aggregate": aggregate}
