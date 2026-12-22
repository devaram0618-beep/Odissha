"""End-to-end Stage 2 pipeline runner for FeederCast (Problem 1)."""

from __future__ import annotations

import json
import os
import time
import joblib
import yaml
import numpy as np
import pandas as pd

from src.backtest import compute_conformal_offsets, compute_metrics, run_rolling_backtest
from src.clean import cluster_feeders, flag_and_clean_survey
from src.cost import compute_annual_savings
from src.explain import build_abnormal_daily_flags
from src.features import build_daily_stats, build_training_dataset
from src.ingest import run_ingest
from src.predict import generate_october_submission
from src.reconcile import aggregate_hierarchy, evaluate_daily_peaks
from src.train import load_models, save_models, train_quantile_grid, train_residual_l1_model


def main() -> None:
    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "configs", "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["raw_dir"]))
    interim_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["interim_dir"]))
    models_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["models_dir"]))
    outputs_dir = os.path.abspath(os.path.join(base_dir, cfg["paths"]["outputs_dir"]))
    os.makedirs(outputs_dir, exist_ok=True)

    master_path = os.path.join(interim_dir, "feeder_master.parquet")
    flagged_path = os.path.join(interim_dir, "survey_flagged")
    daily_flags_path = os.path.join(interim_dir, "daily_flags.parquet")
    daily_stats_path = os.path.join(interim_dir, "daily_stats.parquet")

    if not (os.path.exists(master_path) and os.path.exists(flagged_path) and os.path.exists(daily_stats_path)):
        print("[1/6] Ingesting & deduplicating train+val Parquet...", flush=True)
        survey_path, master_path = run_ingest(raw_dir, interim_dir)
        master = pd.read_parquet(master_path)

        print("[2/6] Computing outage/stuck/spike/level-shift flags...", flush=True)
        flagged_path, daily_flags_path, daily_stats_path = flag_and_clean_survey(
            survey_path,
            interim_dir,
            n_meters=len(master),
            outage_v_thr=cfg["data"]["outage_v_threshold"],
            outage_kwh_thr=cfg["data"]["outage_kwh_threshold"],
            stuck_slots=cfg["data"]["stuck_run_slots"],
            spike_mad_k=cfg["data"]["spike_mad_k"],
        )
    else:
        print("[1-2/6] Using cached interim Parquet files...", flush=True)
        master = pd.read_parquet(master_path)

    df = pd.read_parquet(flagged_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    dates_sorted = df["date"].values
    daily_flags = pd.read_parquet(daily_flags_path)
    daily_stats = pd.read_parquet(daily_stats_path)
    daily_stats["date"] = pd.to_datetime(daily_stats["date"])

    print("[3/6] Building multi-anchor training frame & running rolling backtests (Jun-Sep 2026)...", flush=True)
    # Fit feeder clusters strictly before the backtest window (<= 2026-05-31) so clusters are leak-free and consistent across all folds
    clusters = cluster_feeders(df, cutoff_date="2026-05-31", n_clusters=4, random_state=cfg["training"]["random_seed"])
    train_cache = os.path.join(interim_dir, "full_train_cached.parquet")
    if os.path.exists(train_cache):
        full_train_df = pd.read_parquet(train_cache)
        full_train_df["date"] = pd.to_datetime(full_train_df["date"])
    else:
        all_anchors = list(pd.date_range("2025-11-01", "2026-09-28", freq="14D"))
        full_train_df = build_training_dataset(
            df=df,
            daily=daily_stats,
            master=master,
            clusters=clusters,
            anchors=all_anchors,
            max_date_excl=pd.Timestamp("2026-10-01"),
            max_horizon_days=cfg["training"]["max_horizon_days"],
            sample_frac=0.015,
            seed=cfg["training"]["random_seed"],
            dates_sorted=dates_sorted,
        )
        tmp_cache = train_cache + ".tmp"
        full_train_df.to_parquet(tmp_cache, index=False)
        os.replace(tmp_cache, train_cache)
    print(f"  Using {len(full_train_df)} anchor-slot training rows.", flush=True)

    bt_params = dict(cfg["training"]["lgbm_params"])
    bt_params["n_estimators"] = 150
    bt_params["learning_rate"] = 0.03
    bt_params["num_leaves"] = 31
    bt_params["min_child_samples"] = 200
    bt_params["reg_lambda"] = 5.0
    fold_summary, oof_df = run_rolling_backtest(
        df=df,
        daily=daily_stats,
        master=master,
        lgbm_params=bt_params,
        full_train_df=full_train_df,
        clusters=clusters,
        val_months=["2026-06", "2026-07", "2026-08", "2026-09"],
        seed=cfg["training"]["random_seed"],
        dates_sorted=dates_sorted,
    )
    fold_summary.to_csv(os.path.join(outputs_dir, "backtest_folds.csv"), index=False)
    print(fold_summary.to_string(index=False), flush=True)

    # Tune ensemble weights (Member A: Residual LightGBM vs Member B: Seasonal Profile) on rolling OOFs
    best_w_lgbm, best_w_seas, best_oof_wape = 0.50, 0.50, 999.0
    weight_grid = []
    y_oof = oof_df["kwh"].values
    p_a = oof_df["pred_lgbm"].values
    p_b = oof_df["pred_seasonal"].values
    for wa in [0.0, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        wb = round(1.0 - wa, 2)
        m_w = compute_metrics(y_oof, wa * p_a + wb * p_b)
        weight_grid.append({"w_lgbm": wa, "w_seasonal": wb, "oof_wape_pct": round(m_w["wape"] * 100, 3), "oof_mae": round(m_w["mae"], 4)})
        if wa >= 0.25 and m_w["wape"] < best_oof_wape:
            best_oof_wape = m_w["wape"]
            best_w_lgbm, best_w_seas = wa, wb
    pd.DataFrame(weight_grid).to_csv(os.path.join(outputs_dir, "ensemble_weight_tuning.csv"), index=False)
    oof_df["pred_blend"] = best_w_lgbm * p_a + best_w_seas * p_b
    print(f"  Selected backtest blend (w_lgbm >= 0.25): w_lgbm={best_w_lgbm}, w_seasonal={best_w_seas} -> OOF WAPE={best_oof_wape*100:.2f}%", flush=True)

    # Compute tuned blend WAPE per fold too
    tuned_fold_wapes = []
    for ym, grp in oof_df.groupby(oof_df["date"].dt.strftime("%Y-%m")):
        mw = compute_metrics(grp["kwh"].values, grp["pred_blend"].values)
        tuned_fold_wapes.append({"month": ym, "tuned_blend_wape": round(mw["wape"] * 100, 2), "tuned_blend_mae": round(mw["mae"], 4)})
    fold_summary = fold_summary.merge(pd.DataFrame(tuned_fold_wapes), on="month", how="left")
    fold_summary.to_csv(os.path.join(outputs_dir, "backtest_folds.csv"), index=False)
    print(fold_summary.to_string(index=False), flush=True)

    # True out-of-sample CQR validation (fit on Aug 2026 clean OOF -> test on Sep 2026)
    aug_clean = oof_df[(oof_df["is_outage"] == 0) & (oof_df["date"] >= pd.Timestamp("2026-08-01")) & (oof_df["date"] < pd.Timestamp("2026-09-01"))]
    cqr_aug = compute_conformal_offsets(aug_clean, target_coverage=cfg["conformal"]["target_coverage"])
    sep_oof = oof_df[oof_df["date"] >= pd.Timestamp("2026-09-01")].copy()
    sep_oof["h_bucket"] = pd.cut(sep_oof["horizon_days"], bins=[0, 7, 15, 31], labels=["1-7", "8-15", "16-31"]).astype(str)
    sep_oof = sep_oof.merge(cqr_aug[["h_bucket", "feeder_cluster", "cqr_offset"]], on=["h_bucket", "feeder_cluster"], how="left")
    sep_oof["cqr_offset"] = sep_oof["cqr_offset"].fillna(0.0)
    sep_in = (sep_oof["kwh"] >= (sep_oof["q10"] - sep_oof["cqr_offset"])) & (sep_oof["kwh"] <= (sep_oof["q90"] + sep_oof["cqr_offset"]))
    cov_sep_oos_all = float(sep_in.mean())
    cov_sep_oos_clean = float(sep_in[sep_oof["is_outage"] == 0].mean())

    # Final CQR offsets calibrated on Aug-Sep 2026 clean OOFs for October inference
    valid_oof = oof_df[(oof_df["is_outage"] == 0) & (oof_df["date"] >= pd.Timestamp("2026-08-01"))]
    cqr_offsets = compute_conformal_offsets(valid_oof, target_coverage=cfg["conformal"]["target_coverage"])
    cqr_offsets.to_csv(os.path.join(outputs_dir, "cqr_offsets.csv"), index=False)

    peak_metrics = evaluate_daily_peaks(oof_df, actual_col="kwh", pred_col="pred_blend")
    fest_slice = compute_metrics(oof_df.loc[oof_df["is_any_festival"] == 1, "kwh"].values, oof_df.loc[oof_df["is_any_festival"] == 1, "pred_blend"].values)
    outage_slice = compute_metrics(oof_df.loc[oof_df["is_outage"] == 1, "kwh"].values, oof_df.loc[oof_df["is_outage"] == 1, "pred_blend"].values) if (oof_df["is_outage"] == 1).any() else {"mae": 0.0}
    clean_slice = compute_metrics(oof_df.loc[oof_df["is_outage"] == 0, "kwh"].values, oof_df.loc[oof_df["is_outage"] == 0, "pred_blend"].values)
    peak_hr = oof_df[(oof_df["slot"] >= 72) & (oof_df["slot"] < 88)]  # 18:00-22:00 IST
    peak_hr_metrics = compute_metrics(peak_hr["kwh"].values, peak_hr["pred_blend"].values)
    sep_counts = oof_df[oof_df["date"] >= pd.Timestamp("2026-09-01")].groupby("meter_idx")["kwh"].count()
    missing_feeders = set(sep_counts[sep_counts < 2500].index)
    miss_mask = oof_df["meter_idx"].isin(missing_feeders)
    miss_slice = compute_metrics(oof_df.loc[miss_mask, "kwh"].values, oof_df.loc[miss_mask, "pred_blend"].values) if miss_mask.any() else {"wape": 0.0}

    print(f"Sep OOS CQR Coverage (all={cov_sep_oos_all:.3f}, clean={cov_sep_oos_clean:.3f}) | Peaks: {peak_metrics}", flush=True)

    print("[4/6] Generating abnormal daily flags...", flush=True)
    abn_flags = build_abnormal_daily_flags(daily_flags, master, oof_df)
    abn_flags.to_parquet(os.path.join(outputs_dir, "abnormal_flags.parquet"), index=False)

    print("[5/6] Final fit up to 2026-09-30 (quantile grid + residual L1)...", flush=True)
    q_files_exist = all(os.path.exists(os.path.join(models_dir, f"lgbm_q{int(round(q * 100)):02d}.joblib")) for q in cfg["training"]["quantiles"])
    if q_files_exist:
        models = load_models(models_dir, cfg["training"]["quantiles"])
        print("  Loaded existing q10..q90 models from models/.", flush=True)
    else:
        final_params = dict(cfg["training"]["lgbm_params"])
        final_params["n_estimators"] = 200
        models = train_quantile_grid(full_train_df, final_params, cfg["training"]["quantiles"])
        save_models(models, models_dir)

    resid_params = dict(cfg["training"]["lgbm_params"])
    resid_params["n_estimators"] = 200
    resid_params["learning_rate"] = 0.03
    resid_params["num_leaves"] = 31
    resid_params["min_child_samples"] = 200
    resid_params["reg_lambda"] = 5.0
    resid_model = train_residual_l1_model(full_train_df, resid_params)
    joblib.dump(resid_model, os.path.join(models_dir, "lgbm_resid_q50.joblib"))
    print("  Trained and saved lgbm_resid_q50.joblib.", flush=True)

    print("[6/6] Generating and verifying October 2026 predictions...", flush=True)
    w_oct = float(cfg["ensemble"]["weight_oct_prior"])
    w_lgbm_oct = round(best_w_lgbm * (1.0 - w_oct), 4)
    w_seas_oct = round(best_w_seas * (1.0 - w_oct), 4)
    sub_path, oct_sensitivity = generate_october_submission(
        df=df,
        daily=daily_stats,
        master=master,
        models=models,
        cqr_offsets=cqr_offsets,
        raw_dir=raw_dir,
        outputs_dir=outputs_dir,
        team_id=cfg["team_id"],
        w_lgbm=w_lgbm_oct,
        w_seasonal=w_seas_oct,
        w_oct_prior=w_oct,
        resid_model=resid_model,
    )

    # Hierarchy roll-up check on submission
    sub_df = pd.read_parquet(sub_path)
    hier = aggregate_hierarchy(sub_df, master, value_col="pred_kwh_import")
    for lvl, hdf in hier.items():
        hdf.to_parquet(os.path.join(outputs_dir, f"oct2026_{lvl}_totals.parquet"), index=False)

    # Annualized savings vs 28-day baseline over Jun-Sep (122 days) using physical MF & editable DSM cost
    abs_b28 = float(fold_summary["abs_dev_b28_kwh"].sum())
    abs_mod = float(fold_summary["abs_dev_blend_kwh"].sum())
    avg_mf = float(master["multiplying_factor"].mean())
    cu = float(cfg["cost"]["cu_inr_per_kwh"])
    co = float(cfg["cost"]["co_inr_per_kwh"])
    avg_dsm_rate = 0.5 * (cu + co)
    annual_savings_inr = compute_annual_savings(abs_b28, abs_mod, avg_mf, days_evaluated=122, cost_per_kwh_inr=avg_dsm_rate)

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "submission_file": sub_path,
        "submission_rows": int(len(sub_df)),
        "tuned_weights_backtest": {"lgbm": best_w_lgbm, "seasonal": best_w_seas},
        "oct_weights": {"lgbm": w_lgbm_oct, "seasonal": w_seas_oct, "oct25_prior": w_oct},
        "oct_prior_sensitivity": oct_sensitivity,
        "cqr_sep_oos_coverage_all": round(cov_sep_oos_all, 4),
        "cqr_sep_oos_coverage_clean": round(cov_sep_oos_clean, 4),
        "daily_peaks": peak_metrics,
        "slices": {
            "clean_non_outage_wape_pct": round(clean_slice["wape"] * 100, 2),
            "festival_days_wape_pct": round(fest_slice["wape"] * 100, 2),
            "outage_slots_mae_kwh": round(outage_slice["mae"], 4),
            "peak_hours_18_22_wape_pct": round(peak_hr_metrics["wape"] * 100, 2),
            "missing_sep_feeders_wape_pct": round(miss_slice["wape"] * 100, 2),
        },
        "business_case_backtest_jun_sep": {
            "matched_abs_dev_28d_baseline_raw_kwh": round(abs_b28, 2),
            "matched_abs_dev_model_raw_kwh": round(abs_mod, 2),
            "avg_multiplying_factor": round(avg_mf, 2),
            "assumed_avg_dsm_rate_inr_per_kwh": avg_dsm_rate,
            "annualized_saving_inr": round(annual_savings_inr, 0),
        },
    }
    with open(os.path.join(outputs_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
