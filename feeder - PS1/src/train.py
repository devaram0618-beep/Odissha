"""Global LightGBM L1 and quantile-grid training utilities."""

from __future__ import annotations

import os
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CAT_COLS, FEATURE_COLS


def train_lgbm_model(
    train_df: pd.DataFrame,
    params: dict,
    quantile: float | None = None,
) -> lgb.LGBMRegressor:
    """Train a LightGBM regressor on y_scaled with sample_weight=feeder_level."""
    cfg = dict(params)
    if quantile is None or abs(quantile - 0.50) < 1e-6:
        cfg["objective"] = "l1"
    else:
        cfg["objective"] = "quantile"
        cfg["alpha"] = float(quantile)

    X = train_df[FEATURE_COLS]
    y = train_df["y_scaled"].values
    w = train_df["sample_weight"].values

    model = lgb.LGBMRegressor(**cfg)
    model.fit(X, y, sample_weight=w, categorical_feature=CAT_COLS)
    return model


def train_residual_l1_model(
    train_df: pd.DataFrame,
    params: dict,
) -> lgb.LGBMRegressor:
    """Train a regularized L1 LightGBM regressor on residual (y_scaled - ws_med_scaled)."""
    cfg = dict(params)
    cfg["objective"] = "l1"
    cfg.setdefault("reg_lambda", 5.0)
    cfg.setdefault("min_child_samples", 200)
    cfg["num_leaves"] = min(int(cfg.get("num_leaves", 31)), 31)

    X = train_df[FEATURE_COLS]
    y_resid = (train_df["y_scaled"].values - train_df["ws_med_scaled"].values).clip(-5.0, 5.0)
    w = train_df["sample_weight"].values

    model = lgb.LGBMRegressor(**cfg)
    model.fit(X, y_resid, sample_weight=w, categorical_feature=CAT_COLS)
    return model


def predict_residual_kwh(model: lgb.LGBMRegressor, feat_df: pd.DataFrame) -> np.ndarray:
    """Predict raw kWh by adding predicted residual back to ws_med_scaled and scaling."""
    pred_resid = model.predict(feat_df[FEATURE_COLS])
    pred_scaled = np.clip(feat_df["ws_med_scaled"].values + pred_resid, 0.0, None)
    return (pred_scaled * feat_df["feeder_level"].values).astype(np.float32)


def train_quantile_grid(
    train_df: pd.DataFrame,
    params: dict,
    quantiles: list[float],
) -> dict[float, lgb.LGBMRegressor]:
    """Train a dictionary of quantile models keyed by quantile level."""
    models = {}
    for q in quantiles:
        models[float(q)] = train_lgbm_model(train_df, params, quantile=float(q))
    return models


def predict_kwh(model: lgb.LGBMRegressor, feat_df: pd.DataFrame) -> np.ndarray:
    """Predict raw kWh by multiplying y_scaled prediction back by feeder_level."""
    pred_scaled = np.clip(model.predict(feat_df[FEATURE_COLS]), 0.0, None)
    return (pred_scaled * feat_df["feeder_level"].values).astype(np.float32)


def save_models(models: dict[float, lgb.LGBMRegressor], out_dir: str, prefix: str = "lgbm") -> None:
    os.makedirs(out_dir, exist_ok=True)
    for q, m in models.items():
        tag = f"q{int(round(q * 100)):02d}"
        joblib.dump(m, os.path.join(out_dir, f"{prefix}_{tag}.joblib"))


def load_models(models_dir: str, quantiles: list[float], prefix: str = "lgbm") -> dict[float, lgb.LGBMRegressor]:
    models = {}
    for q in quantiles:
        tag = f"q{int(round(q * 100)):02d}"
        models[float(q)] = joblib.load(os.path.join(models_dir, f"{prefix}_{tag}.joblib"))
    return models
