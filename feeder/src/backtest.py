"""Rolling-origin backtesting, baseline comparison, ensemble weighting, and conformal calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import OCT_2025_FESTIVAL_DATES, build_calendar_df
from .clean import cluster_feeders
from .features import _date_slice, build_horizon_frame, build_training_dataset, compute_anchor_feeder_state
from .train import predict_kwh, predict_residual_kwh, train_lgbm_model, train_residual_l1_model


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute WAPE, MAE, and RMSE on valid arrays."""
    abs_err = np.abs(y_true - y_pred)
    denom = float(np.abs(y_true).sum())
    wape = float(abs_err.sum() / denom) if denom > 0 else np.nan
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"wape": wape, "mae": mae, "rmse": rmse, "n": int(len(y_true))}


def build_oct25_prior(df: pd.DataFrame) -> pd.DataFrame:
    """Compute festival-masked October 2025 weekday-slot shape normalized by Oct-25 feeder mean."""
    oct25 = df[(df["date"] >= pd.Timestamp("2025-10-01")) & (df["date"] <= pd.Timestamp("2025-10-31"))].copy()
    oct25 = oct25[~oct25["date"].dt.date.isin(OCT_2025_FESTIVAL_DATES)]
    oct25 = oct25[oct25["kwh_clean"].notna()]
    feeder_oct_mean = oct25.groupby("meter_idx")["kwh_clean"].mean().rename("oct25_mean").clip(lower=0.05)
    ws = oct25.groupby(["meter_idx", "weekday", "slot"], as_index=False)["kwh_clean"].median()
    ws = ws.merge(feeder_oct_mean, on="meter_idx", how="left")
    ws["oct25_scaled"] = (ws["kwh_clean"] / ws["oct25_mean"]).clip(0.0, 10.0).astype(np.float32)
    return ws[["meter_idx", "weekday", "slot", "oct25_scaled"]]


def compute_conformal_offsets(
    oof_df: pd.DataFrame,
    target_coverage: float = 0.80,
) -> pd.DataFrame:
    """Compute CQR symmetric conformal offsets per horizon bucket and feeder cluster."""
    df = oof_df.copy()
    df["h_bucket"] = pd.cut(df["horizon_days"], bins=[0, 7, 15, 31], labels=["1-7", "8-15", "16-31"]).astype(str)
    alpha = 1.0 - target_coverage
    rows = []
    for (hb, cl), grp in df.groupby(["h_bucket", "feeder_cluster"]):
        scores = np.maximum(grp["q10"] - grp["kwh"], grp["kwh"] - grp["q90"])
        n = len(scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / max(n, 1))
        offset = float(np.quantile(scores, q_level)) if n > 0 else 0.0
        rows.append({"h_bucket": hb, "feeder_cluster": int(cl), "cqr_offset": offset, "n": n})
    return pd.DataFrame(rows)


def run_rolling_backtest(
    df: pd.DataFrame,
    daily: pd.DataFrame,
    master: pd.DataFrame,
    lgbm_params: dict,
    full_train_df: pd.DataFrame,
    clusters: pd.DataFrame,
    val_months: list[str] | None = None,
    seed: int = 42,
    dates_sorted: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run leak-free rolling monthly backtests and return fold summary + OOF predictions."""
    if val_months is None:
        val_months = ["2026-06", "2026-07", "2026-08", "2026-09"]

    cal = build_calendar_df()
    fold_rows = []
    oof_parts = []

    for ym in val_months:
        fold_start = pd.Timestamp(f"{ym}-01")
        fold_end = fold_start + pd.offsets.MonthEnd(0)
        anchor_date = fold_start - pd.Timedelta(days=1)

        train_df = full_train_df[full_train_df["date"] < fold_start]

        m_q50 = train_residual_l1_model(train_df, lgbm_params)
        need_cqr = ym in ("2026-08", "2026-09")
        m_q10 = train_lgbm_model(train_df, lgbm_params, quantile=0.10) if need_cqr else None
        m_q90 = train_lgbm_model(train_df, lgbm_params, quantile=0.90) if need_cqr else None

        val_slice = df[(df["date"] >= fold_start) & (df["date"] <= fold_end) & df["kwh"].notna()][
            ["meter_idx", "INTERVAL_END_TIME", "date", "slot", "kwh", "is_outage"]
        ].copy()

        state, ws = compute_anchor_feeder_state(df, daily, master, clusters, anchor_date, dates_sorted=dates_sorted)
        val_feat = build_horizon_frame(val_slice, state, ws, cal, anchor_date)
        print(f"  Fold {ym} trained ({len(train_df)} rows) -> scored {len(val_slice)} rows", flush=True)

        pred_lgbm = predict_residual_kwh(m_q50, val_feat)
        pred_q10 = predict_kwh(m_q10, val_feat) if m_q10 is not None else (0.7 * pred_lgbm)
        pred_q90 = predict_kwh(m_q90, val_feat) if m_q90 is not None else (1.3 * pred_lgbm)
        pred_seasonal = (val_feat["ws_med_scaled"].values * val_feat["feeder_level"].values).astype(np.float32)
        pred_blend = 0.50 * pred_lgbm + 0.50 * pred_seasonal

        # 28-day and 7-day lag baselines on a narrow date slice (avoids 41M-row hash table)
        if dates_sorted is not None:
            lag_win = _date_slice(df, dates_sorted, fold_start - pd.Timedelta(days=30), fold_end)[
                ["meter_idx", "INTERVAL_END_TIME", "kwh"]
            ]
        else:
            lag_win = df[(df["date"] >= (fold_start - pd.Timedelta(days=30))) & (df["date"] <= fold_end)][
                ["meter_idx", "INTERVAL_END_TIME", "kwh"]
            ]

        b28_key = val_slice[["meter_idx", "INTERVAL_END_TIME"]].copy()
        b28_key["lag_ts"] = b28_key["INTERVAL_END_TIME"] - pd.Timedelta(days=28)
        b28 = b28_key.merge(
            lag_win.rename(columns={"INTERVAL_END_TIME": "lag_ts", "kwh": "b28"}),
            on=["meter_idx", "lag_ts"],
            how="left",
        )
        b7_key = val_slice[["meter_idx", "INTERVAL_END_TIME"]].copy()
        b7_key["lag_ts"] = b7_key["INTERVAL_END_TIME"] - pd.Timedelta(days=7)
        b7 = b7_key.merge(
            lag_win.rename(columns={"INTERVAL_END_TIME": "lag_ts", "kwh": "b7"}),
            on=["meter_idx", "lag_ts"],
            how="left",
        )

        y_true = val_slice["kwh"].values
        m_lgbm = compute_metrics(y_true, pred_lgbm)
        m_seas = compute_metrics(y_true, pred_seasonal)
        m_blend = compute_metrics(y_true, pred_blend)

        valid_28 = b28["b28"].notna().values
        m_b28 = compute_metrics(y_true[valid_28], b28["b28"].values[valid_28]) if valid_28.any() else {"wape": np.nan, "mae": np.nan}
        valid_7 = b7["b7"].notna().values
        m_b7 = compute_metrics(y_true[valid_7], b7["b7"].values[valid_7]) if valid_7.any() else {"wape": np.nan, "mae": np.nan}

        abs_dev_b28 = float(np.abs(y_true[valid_28] - b28["b28"].values[valid_28]).sum()) if valid_28.any() else 0.0
        abs_dev_blend_matched = float(np.abs(y_true[valid_28] - pred_blend[valid_28]).sum()) if valid_28.any() else 0.0

        fold_rows.append(
            {
                "month": ym,
                "n_rows": len(val_slice),
                "baseline_28d_wape": round(m_b28["wape"] * 100, 2),
                "baseline_7d_wape": round(m_b7["wape"] * 100, 2),
                "lgbm_wape": round(m_lgbm["wape"] * 100, 2),
                "seasonal_wape": round(m_seas["wape"] * 100, 2),
                "blend_wape": round(m_blend["wape"] * 100, 2),
                "blend_mae": round(m_blend["mae"], 4),
                "blend_rmse": round(m_blend["rmse"], 4),
                "abs_dev_b28_kwh": round(abs_dev_b28, 2),
                "abs_dev_blend_kwh": round(abs_dev_blend_matched, 2),
            }
        )

        oof_part = val_feat[["meter_idx", "date", "slot", "horizon_days", "feeder_cluster", "is_any_festival"]].copy()
        oof_part["kwh"] = y_true
        oof_part["is_outage"] = val_slice["is_outage"].values
        oof_part["pred_lgbm"] = pred_lgbm
        oof_part["pred_seasonal"] = pred_seasonal
        oof_part["pred_blend"] = pred_blend
        oof_part["q10"] = pred_q10
        oof_part["q90"] = pred_q90
        oof_parts.append(oof_part)

    return pd.DataFrame(fold_rows), pd.concat(oof_parts, ignore_index=True)
