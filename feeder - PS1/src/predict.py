"""Final fit inference for October 2026 and strict submission verification."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

from .backtest import build_oct25_prior
from .calendar import build_calendar_df
from .clean import cluster_feeders
from .explain import explain_sample_rows
from .features import build_horizon_frame, compute_anchor_feeder_state
from .train import predict_kwh, predict_residual_kwh


def generate_october_submission(
    df: pd.DataFrame,
    daily: pd.DataFrame,
    master: pd.DataFrame,
    models: dict[float, object],
    cqr_offsets: pd.DataFrame,
    raw_dir: str,
    outputs_dir: str,
    team_id: str = "TESTBENCHERS",
    w_lgbm: float = 0.25,
    w_seasonal: float = 0.65,
    w_oct_prior: float = 0.10,
    resid_model: object | None = None,
) -> tuple[str, dict]:
    """Predict all 3,771,493 October 2026 slots from anchor 2026-09-30 and validate."""
    os.makedirs(outputs_dir, exist_ok=True)
    test_path = os.path.join(raw_dir, "test", "feeder_load_survey", "2026-10.parquet")
    test_keys = pd.read_parquet(test_path)

    anchor_date = pd.Timestamp("2026-09-30")
    clusters = cluster_feeders(df, cutoff_date="2026-05-31", n_clusters=4, random_state=42)
    state, ws = compute_anchor_feeder_state(df, daily, master, clusters, anchor_date)
    oct25_prior = build_oct25_prior(df)
    cal = build_calendar_df()

    # Map METER_CODE -> meter_idx and INTERVAL_END_TIME -> interval start date and slot (0..95)
    test_with_idx = test_keys.merge(master[["METER_CODE", "meter_idx"]], on="METER_CODE", how="left")
    start_ts = test_with_idx["INTERVAL_END_TIME"] - pd.Timedelta(minutes=15)
    work = pd.DataFrame(
        {
            "METER_CODE": test_with_idx["METER_CODE"],
            "meter_idx": test_with_idx["meter_idx"].astype(np.int16),
            "INTERVAL_END_TIME": test_with_idx["INTERVAL_END_TIME"],
            "date": start_ts.dt.normalize(),
            "slot": (start_ts.dt.hour * 4 + start_ts.dt.minute // 15).astype(np.int16),
        }
    )

    feat = build_horizon_frame(work, state, ws, cal, anchor_date)

    # Ensemble members
    q_preds = {q: predict_kwh(m, feat) for q, m in models.items()}
    pred_lgbm = predict_residual_kwh(resid_model, feat) if resid_model is not None else q_preds[0.50]
    pred_seasonal = (feat["ws_med_scaled"].values * feat["feeder_level"].values).astype(np.float32)

    prior_join = feat[["meter_idx", "weekday", "slot", "feeder_level"]].merge(
        oct25_prior, on=["meter_idx", "weekday", "slot"], how="left"
    )
    prior_scaled = prior_join["oct25_scaled"].fillna(feat["ws_med_scaled"]).values
    pred_oct_prior = (prior_scaled * feat["feeder_level"].values).astype(np.float32)

    pred_final = np.clip(
        w_lgbm * pred_lgbm + w_seasonal * pred_seasonal + w_oct_prior * pred_oct_prior,
        0.0,
        None,
    ).astype(np.float32)

    # Member C sensitivity check (how October total & mean shift when w_oct_prior is 0 or doubled)
    base_ab = (w_lgbm / max(1.0 - w_oct_prior, 1e-6)) * pred_lgbm + (w_seasonal / max(1.0 - w_oct_prior, 1e-6)) * pred_seasonal
    p_w0 = np.clip(base_ab, 0.0, None)
    p_w2 = np.clip((1.0 - 2 * w_oct_prior) * base_ab + (2 * w_oct_prior) * pred_oct_prior, 0.0, None)
    oct_sensitivity = {
        "w_oct_0_total_kwh": round(float(p_w0.sum()), 2),
        "w_oct_01_total_kwh": round(float(pred_final.sum()), 2),
        "w_oct_02_total_kwh": round(float(p_w2.sum()), 2),
        "mad_vs_w0_pct": round(float(np.abs(pred_final - p_w0).sum() / p_w0.sum() * 100), 2),
        "mad_w02_vs_w0_pct": round(float(np.abs(p_w2 - p_w0).sum() / p_w0.sum() * 100), 2),
    }

    # Strict submission validation
    sub = pd.DataFrame(
        {
            "METER_CODE": test_keys["METER_CODE"],
            "INTERVAL_END_TIME": test_keys["INTERVAL_END_TIME"],
            "pred_kwh_import": pred_final,
        }
    )
    assert len(sub) == len(test_keys), f"Row mismatch: {len(sub)} != {len(test_keys)}"
    assert not sub["pred_kwh_import"].isna().any(), "NaN found in predictions"
    assert np.isfinite(sub["pred_kwh_import"].values).all(), "Non-finite value in predictions"

    sub_path = os.path.join(outputs_dir, f"{team_id}_S1_predictions.parquet")
    sub.to_parquet(sub_path, index=False)

    # Save CQR-calibrated dashboard slice (first 50 feeders for snappy Streamlit/FastAPI demo)
    demo_feeders = sorted(test_keys["METER_CODE"].unique())[:50]
    mask_demo = feat["METER_CODE"].isin(demo_feeders).values
    demo_feat = feat.loc[mask_demo].copy()
    demo_df = pd.DataFrame(
        {
            "METER_CODE": demo_feat["METER_CODE"].values,
            "INTERVAL_END_TIME": work.loc[mask_demo, "INTERVAL_END_TIME"].values,
            "date": demo_feat["date"].values,
            "slot": demo_feat["slot"].values,
            "feeder_cluster": demo_feat["feeder_cluster"].values,
            "horizon_days": demo_feat["horizon_days"].values,
            "pred_kwh_import": pred_final[mask_demo],
            "q10": q_preds[0.10][mask_demo],
            "q25": q_preds[0.25][mask_demo],
            "q50": q_preds[0.50][mask_demo],
            "q75": q_preds[0.75][mask_demo],
            "q90": q_preds[0.90][mask_demo],
        }
    )
    demo_df["h_bucket"] = pd.cut(demo_df["horizon_days"], bins=[0, 7, 15, 31], labels=["1-7", "8-15", "16-31"]).astype(str)
    demo_df = demo_df.merge(cqr_offsets[["h_bucket", "feeder_cluster", "cqr_offset"]], on=["h_bucket", "feeder_cluster"], how="left")
    demo_df["cqr_offset"] = demo_df["cqr_offset"].fillna(0.0).astype(np.float32)
    demo_df["cqr_lo"] = np.clip(demo_df["q10"] - demo_df["cqr_offset"], 0.0, None)
    demo_df["cqr_hi"] = np.clip(demo_df["q90"] + demo_df["cqr_offset"], 0.0, None)

    # Add SHAP explanations for the daily peak slot of EVERY demo feeder-day
    demo_df["why"] = ""
    peak_idx = demo_df.groupby(["METER_CODE", "date"])["pred_kwh_import"].idxmax().values
    peak_feat = demo_feat.iloc[peak_idx]
    peak_reasons = explain_sample_rows(
        resid_model if resid_model is not None else models[0.50],
        peak_feat,
        max_rows=len(peak_feat),
    )
    peak_map = pd.DataFrame(
        {
            "METER_CODE": demo_df.loc[peak_idx, "METER_CODE"].values,
            "date": demo_df.loc[peak_idx, "date"].values,
            "why_day": peak_reasons,
        }
    )
    demo_df = demo_df.merge(peak_map, on=["METER_CODE", "date"], how="left")
    demo_df["why"] = demo_df["why_day"].fillna("")
    demo_df.drop(columns=["why_day"], inplace=True)
    demo_df.to_parquet(os.path.join(outputs_dir, "dashboard_oct_sample.parquet"), index=False)

    # Also build Sep 2026 validation overlay (actuals vs forecast + CQR band) for the 50 demo feeders
    demo_idxs = set(master.loc[master["METER_CODE"].isin(demo_feeders), "meter_idx"].values)
    sep_anchor = pd.Timestamp("2026-08-31")
    sep_actual = df[
        (df["date"] >= pd.Timestamp("2026-09-01"))
        & (df["date"] <= pd.Timestamp("2026-09-30"))
        & df["meter_idx"].isin(demo_idxs)
    ][["meter_idx", "INTERVAL_END_TIME", "date", "slot", "kwh", "is_outage"]].copy()
    if not sep_actual.empty:
        s_state, s_ws = compute_anchor_feeder_state(df, daily, master, clusters, sep_anchor)
        sep_feat = build_horizon_frame(sep_actual, s_state, s_ws, cal, sep_anchor)
        sep_q = {q: predict_kwh(m, sep_feat) for q, m in models.items()}
        sep_lgbm = predict_residual_kwh(resid_model, sep_feat) if resid_model is not None else sep_q[0.50]
        sep_seas = (sep_feat["ws_med_scaled"].values * sep_feat["feeder_level"].values).astype(np.float32)
        w_sum = max(w_lgbm + w_seasonal, 1e-6)
        sep_pred = np.clip((w_lgbm / w_sum) * sep_lgbm + (w_seasonal / w_sum) * sep_seas, 0.0, None).astype(np.float32)
        sep_out = pd.DataFrame(
            {
                "meter_idx": sep_feat["meter_idx"].values,
                "INTERVAL_END_TIME": sep_actual["INTERVAL_END_TIME"].values,
                "date": sep_feat["date"].values,
                "slot": sep_feat["slot"].values,
                "feeder_cluster": sep_feat["feeder_cluster"].values,
                "horizon_days": sep_feat["horizon_days"].values,
                "actual_kwh": sep_actual["kwh"].values,
                "is_outage": sep_actual["is_outage"].values,
                "pred_kwh_import": sep_pred,
                "q10": sep_q[0.10],
                "q25": sep_q[0.25],
                "q50": sep_q[0.50],
                "q75": sep_q[0.75],
                "q90": sep_q[0.90],
            }
        ).merge(master[["meter_idx", "METER_CODE"]], on="meter_idx", how="left")
        sep_out["h_bucket"] = pd.cut(sep_out["horizon_days"], bins=[0, 7, 15, 31], labels=["1-7", "8-15", "16-31"]).astype(str)
        sep_out = sep_out.merge(cqr_offsets[["h_bucket", "feeder_cluster", "cqr_offset"]], on=["h_bucket", "feeder_cluster"], how="left")
        sep_out["cqr_offset"] = sep_out["cqr_offset"].fillna(0.0).astype(np.float32)
        sep_out["cqr_lo"] = np.clip(sep_out["q10"] - sep_out["cqr_offset"], 0.0, None)
        sep_out["cqr_hi"] = np.clip(sep_out["q90"] + sep_out["cqr_offset"], 0.0, None)
        sep_out.to_parquet(os.path.join(outputs_dir, "dashboard_sep_val_sample.parquet"), index=False)

    return sub_path, oct_sensitivity


def main() -> None:
    """CLI entrypoint for scheduled forecast refresh (supports --daily-csv)."""
    import argparse
    import datetime as dt
    import joblib
    import yaml
    from .train import load_models

    parser = argparse.ArgumentParser(description="FeederCast scheduled forecast job")
    parser.add_argument("--daily-csv", action="store_true", help="Write a dated CSV snapshot for control room refresh")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base_dir, "configs", "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["raw_dir"]))
    interim_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["interim_dir"]))
    models_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["models_dir"]))
    outputs_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["outputs_dir"]))

    df = pd.read_parquet(os.path.join(interim_dir, "survey_flagged"))
    df["date"] = pd.to_datetime(df["date"])
    daily = pd.read_parquet(os.path.join(interim_dir, "daily_stats.parquet"))
    daily["date"] = pd.to_datetime(daily["date"])
    master = pd.read_parquet(os.path.join(interim_dir, "feeder_master.parquet"))
    cqr = pd.read_csv(os.path.join(outputs_dir, "cqr_offsets.csv"))
    models = load_models(models_dir, cfg["training"]["quantiles"])
    resid_path = os.path.join(models_dir, "lgbm_resid_q50.joblib")
    resid_model = joblib.load(resid_path) if os.path.exists(resid_path) else None

    sub_path, sens = generate_october_submission(
        df=df,
        daily=daily,
        master=master,
        models=models,
        cqr_offsets=cqr,
        raw_dir=raw_dir,
        outputs_dir=outputs_dir,
        team_id=cfg["team_id"],
        w_lgbm=0.225,
        w_seasonal=0.675,
        w_oct_prior=0.10,
        resid_model=resid_model,
    )
    print(f"Generated {sub_path} | sensitivity={sens}")

    if args.daily_csv:
        today_tag = dt.date.today().isoformat()
        csv_path = os.path.join(outputs_dir, f"{cfg['team_id']}_forecast_{today_tag}.csv")
        pd.read_parquet(sub_path).to_csv(csv_path, index=False)
        print(f"Wrote scheduled daily CSV: {csv_path}")


if __name__ == "__main__":
    main()
