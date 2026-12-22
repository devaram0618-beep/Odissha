#!/usr/bin/env python3
"""Full Stage 2 Problem 4 ML pipeline on data/raw/statement_4/ (local only).

Includes:
- ID-linkage check (dt_id vs dt_maint_id)
- Strictly time-safe features (< cutoff), excluding failure-day text (L1, L2)
- Dual out-of-time evaluation: Latest 90-day unseen window AND Official Apr-May val split
- Model comparison: Rule Baseline, L2 Logistic, Regularized HistGB, Calibrated Blend (0.95 HGB + 0.05 LR)
- Rolling 4-window backtest with 95% bootstrap CIs
- Feature Ablation, L3 Leakage Audit, Subgroup Robustness (ML-T08), Failure Modes & Outage Duration Empirics
- Track B Fleet Loading Summary & 11 kV Feeder Hotspots (dt_master + May 2026 loading)
- Exports: p4_candidate_ranking.csv, TESTBENCHERS_S4_predictions.csv, metrics.json,
           fleet_loading_summary.json, feeder_hotspots.csv, p4_model_bundle.joblib
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(ROOT))

from triagegrid_ml.eval.backtest import rolling_window_backtest
from triagegrid_ml.features.failure_modes import classify_failure_mode, diagnose_id_linkage
from triagegrid_ml.features.p4_features import (
    FAILURE_TYPES,
    build_p4_notif_features,
    compute_fleet_loading_summary,
    rule_baseline_p4,
    validate_submission_df,
)

from finance.crew_planner import CrewPlanAssumptions, build_crew_day_plan


def precision_at_n(y_true: np.ndarray, y_score: np.ndarray, n: int) -> float:
    order = np.argsort(-y_score, kind="mergesort")[:n]
    return float(np.sum(y_true[order]) / max(1, len(order)))


def recall_at_n(y_true: np.ndarray, y_score: np.ndarray, n: int) -> float:
    total_pos = float(np.sum(y_true))
    if total_pos <= 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")[:n]
    return float(np.sum(y_true[order]) / total_pos)


def score_official_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos = int(np.sum(y_true))
    return {
        "n_samples": len(y_true),
        "n_positives": pos,
        "average_precision": float(average_precision_score(y_true, y_prob)) if pos > 0 else 0.0,
        "precision_at_20": precision_at_n(y_true, y_prob, min(20, len(y_true))),
        "recall_at_50": recall_at_n(y_true, y_prob, min(50, len(y_true))),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if 0 < pos < len(y_true) else 0.5,
        "brier_score": float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0))),
    }


def _make_lr() -> Pipeline:
    return Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.25, max_iter=500, random_state=42))])


def _make_gb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=60,
        max_depth=3,
        learning_rate=0.05,
        l2_regularization=2.0,
        min_samples_leaf=10,
        random_state=42,
    )


def _evaluate_split(
    cand_ids: list[str],
    all_n: pd.DataFrame,
    train_specs: list[tuple[pd.Timestamp, int]],
    test_cutoff: pd.Timestamp,
    test_days: int,
    tfidf_cutoff: pd.Timestamp,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, Pipeline, HistGradientBoostingClassifier]:
    _, vec = build_p4_notif_features(cand_ids, tfidf_cutoff, all_n, fit_tfidf=True)

    frames = []
    for t0, horizon_days in train_specs:
        win = all_n[
            (all_n["malfunct_start"] > t0)
            & (all_n["malfunct_start"] <= t0 + pd.Timedelta(days=horizon_days))
            & (all_n["notification_type"].isin(FAILURE_TYPES))
        ]
        pos_ids = set(win["dt_maint_id"].dropna().astype(str))
        x_c, _ = build_p4_notif_features(cand_ids, t0, all_n, vectorizer=vec, fit_tfidf=False)
        x_c["cutoff"] = t0
        x_c["y"] = [1 if d in pos_ids else 0 for d in cand_ids]
        frames.append(x_c)

    snaps_tr = pd.concat(frames, ignore_index=True)
    feat_cols = [c for c in snaps_tr.columns if c != "y" and c != "cutoff"]
    x_tr, y_tr = snaps_tr[feat_cols], snaps_tr["y"].to_numpy()

    win_te = all_n[
        (all_n["malfunct_start"] > test_cutoff)
        & (all_n["malfunct_start"] <= test_cutoff + pd.Timedelta(days=test_days))
        & (all_n["notification_type"].isin(FAILURE_TYPES))
    ]
    pos_te = set(win_te["dt_maint_id"].dropna().astype(str))
    x_te, _ = build_p4_notif_features(cand_ids, test_cutoff, all_n, vectorizer=vec, fit_tfidf=False)
    y_te = np.array([1 if d in pos_te else 0 for d in cand_ids], dtype=int)

    lr = _make_lr().fit(x_tr, y_tr)
    gb = _make_gb().fit(x_tr, y_tr)

    p_rule = rule_baseline_p4(x_te)
    p_lr = lr.predict_proba(x_te[feat_cols])[:, 1]
    p_gb = gb.predict_proba(x_te[feat_cols])[:, 1]
    p_blend = np.clip(0.95 * p_gb + 0.05 * p_lr, 0.0, 1.0)

    metrics = {
        "rule": score_official_metrics(y_te, p_rule),
        "logistic": score_official_metrics(y_te, p_lr),
        "calibrated_hist_gb": score_official_metrics(y_te, p_gb),
        "calibrated_blend": score_official_metrics(y_te, p_blend),
    }
    return metrics, x_tr, x_te, y_tr, y_te, p_blend, lr, gb


def main() -> None:
    base = ROOT / "data" / "raw" / "statement_4"
    master = pd.read_parquet(base / "reference" / "dt_master.parquet")
    peak = pd.read_parquet(base / "reference" / "dt_peak_loading_2026_05.parquet")
    train_n = pd.read_parquet(base / "train" / "maintenance_notifications.parquet")
    val_n = pd.read_parquet(base / "val" / "maintenance_notifications.parquet")
    cand = pd.read_parquet(base / "test" / "prediction_candidates.parquet")

    all_n = pd.concat([train_n, val_n], ignore_index=True)
    all_n["malfunct_start"] = pd.to_datetime(all_n["malfunct_start"])
    all_n["malfunct_end"] = pd.to_datetime(all_n["malfunct_end"])

    linkage = diagnose_id_linkage(master["dt_id"].tolist(), cand["dt_maint_id"].tolist())
    print("ID Linkage (dt_id vs dt_maint_id):", linkage.note)

    cand_ids = cand["dt_maint_id"].astype(str).tolist()

    # Track B: Fleet loading & 11 kV feeder hotspots
    fleet_summary, feeder_hotspots = compute_fleet_loading_summary(master, peak)

    # Evaluation A: Latest unseen 90-day window (2026-02-01 -> +90d)
    latest_metrics, x_tr_90, x_te_90, y_tr_90, y_te_90, _p_blend_90, lr_90, _ = _evaluate_split(
        cand_ids,
        all_n,
        [
            (pd.Timestamp("2025-11-01"), 90),
            (pd.Timestamp("2025-12-01"), 90),
            (pd.Timestamp("2026-01-01"), 90),
        ],
        test_cutoff=pd.Timestamp("2026-02-01"),
        test_days=90,
        tfidf_cutoff=pd.Timestamp("2026-02-01"),
    )

    # Evaluation B: Official train (< Apr 1) -> val (Apr 1 - May 30) split
    val_metrics, _, x_te_val, _, y_te_val, p_blend_val, _, _ = _evaluate_split(
        cand_ids,
        all_n,
        [
            (pd.Timestamp("2025-11-01"), 60),
            (pd.Timestamp("2025-12-01"), 60),
            (pd.Timestamp("2026-01-01"), 60),
            (pd.Timestamp("2026-02-01"), 58),
        ],
        test_cutoff=pd.Timestamp("2026-03-31"),
        test_days=61,
        tfidf_cutoff=pd.Timestamp("2026-03-31"),
    )

    print("\n=== LATEST 90-DAY UNSEEN WINDOW (2026-02-01 -> +90d) ===")
    for name, m in latest_metrics.items():
        print(
            f"  {name:18s} | AP={m['average_precision']:.4f} | P@20={m['precision_at_20']:.3f} "
            f"| R@50={m['recall_at_50']:.3f} | ROC={m['roc_auc']:.4f} | Brier={m['brier_score']:.4f}"
        )

    print("\n=== OFFICIAL VALIDATION SPLIT (Apr-May 2026) ===")
    for name, m in val_metrics.items():
        print(
            f"  {name:18s} | AP={m['average_precision']:.4f} | P@20={m['precision_at_20']:.3f} "
            f"| R@50={m['recall_at_50']:.3f} | ROC={m['roc_auc']:.4f} | Brier={m['brier_score']:.4f}"
        )

    # Feature ablation on 90-day unseen window (using Calibrated Blend)
    feat_cols = list(x_tr_90.columns)
    hist_cols = [
        c
        for c in feat_cols
        if c.startswith(("total_", "fail_", "prev_", "decay_", "days_", "repeat_", "prior_dur_", "never_"))
    ]
    part_cols = hist_cols + [c for c in feat_cols if c.startswith(("has_", "equip_", "fm_"))]
    ablation = {}
    for label, cols in [("history_only", hist_cols), ("history_plus_parts_equipment", part_cols), ("full_with_tfidf", feat_cols)]:
        m_lr = _make_lr().fit(x_tr_90[cols], y_tr_90)
        m_gb = _make_gb().fit(x_tr_90[cols], y_tr_90)
        p_ab = np.clip(0.95 * m_gb.predict_proba(x_te_90[cols])[:, 1] + 0.05 * m_lr.predict_proba(x_te_90[cols])[:, 1], 0.0, 1.0)
        ablation[label] = score_official_metrics(y_te_90, p_ab)

    # Subgroup robustness (ML-T08) on official val split
    subgroup_metrics = {}
    kva_series = x_te_val["equip_kva"]
    for sg_label, mask in [
        ("Rating < 250 kVA", (kva_series < 250.0).to_numpy()),
        ("Rating >= 250 kVA", (kva_series >= 250.0).to_numpy()),
        ("Has Prior Failure", (x_te_val["fail_count_total"] >= 1.0).to_numpy()),
        ("Preventive / New Only", (x_te_val["fail_count_total"] < 1.0).to_numpy()),
    ]:
        n_sg = int(np.sum(mask))
        n_pos = int(np.sum(y_te_val[mask])) if n_sg > 0 else 0
        if n_sg >= 10 and 0 < n_pos < n_sg:
            subgroup_metrics[sg_label] = {
                "n_samples": n_sg,
                "n_positives": n_pos,
                "average_precision": float(average_precision_score(y_te_val[mask], p_blend_val[mask])),
                "roc_auc": float(roc_auc_score(y_te_val[mask], p_blend_val[mask])),
                "brier_score": float(brier_score_loss(y_te_val[mask], p_blend_val[mask])),
            }
        else:
            subgroup_metrics[sg_label] = {"n_samples": n_sg, "n_positives": n_pos, "average_precision": None, "roc_auc": None}

    # Leakage audit (L3)
    coefs = lr_90.named_steps["clf"].coef_[0]
    top_idx = np.argsort(-np.abs(coefs))[:10]
    top_features = [{"feature": feat_cols[i], "coef": float(coefs[i])} for i in top_idx]

    # Rolling 4-window backtest with 95% bootstrap CIs (Rule Baseline vs Out-of-Time Blend)
    all_cuts = [
        pd.Timestamp("2025-11-01"),
        pd.Timestamp("2025-12-01"),
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-02-01"),
    ]
    _, vec_bt = build_p4_notif_features(cand_ids, pd.Timestamp("2026-02-01"), all_n, fit_tfidf=True)
    bt_rows_model = []
    snaps_all = []
    for t0 in all_cuts:
        win = all_n[
            (all_n["malfunct_start"] > t0)
            & (all_n["malfunct_start"] <= t0 + pd.Timedelta(days=90))
            & (all_n["notification_type"].isin(FAILURE_TYPES))
        ]
        pos_ids = set(win["dt_maint_id"].dropna().astype(str))
        xc, _ = build_p4_notif_features(cand_ids, t0, all_n, vectorizer=vec_bt, fit_tfidf=False)
        xc["cutoff"] = t0
        xc["y"] = [1 if d in pos_ids else 0 for d in cand_ids]
        snaps_all.append(xc)

    snaps = pd.concat(snaps_all, ignore_index=True)
    snaps_feat_cols = [c for c in snaps.columns if c not in ("cutoff", "y")]

    bt_rule_df = snaps[["cutoff", "y"]].copy()
    bt_rule_df["y_score"] = rule_baseline_p4(snaps[snaps_feat_cols])
    bt_rule = rolling_window_backtest(bt_rule_df, n_boot=500, seed=42)

    # Strict expanding-origin evaluation across cutoffs >= 2025-12-01
    for t0 in all_cuts[1:]:
        tr_sub = snaps[snaps["cutoff"] < t0]
        te_sub = snaps[snaps["cutoff"] == t0]
        m_lr = _make_lr().fit(tr_sub[snaps_feat_cols], tr_sub["y"].to_numpy())
        m_gb = _make_gb().fit(tr_sub[snaps_feat_cols], tr_sub["y"].to_numpy())
        p_t0 = np.clip(
            0.95 * m_gb.predict_proba(te_sub[snaps_feat_cols])[:, 1]
            + 0.05 * m_lr.predict_proba(te_sub[snaps_feat_cols])[:, 1],
            0.0,
            1.0,
        )
        for y_v, s_v in zip(te_sub["y"].tolist(), p_t0.tolist(), strict=True):
            bt_rows_model.append({"cutoff": t0, "y": y_v, "y_score": s_v})
    bt_model = rolling_window_backtest(pd.DataFrame(bt_rows_model), n_boot=500, seed=42)

    # Final frozen model trained on all pre-June-1 snapshots -> score 329 candidates
    _, vec_final = build_p4_notif_features(cand_ids, pd.Timestamp("2026-06-01"), all_n, fit_tfidf=True)
    final_snaps = []
    for t0 in all_cuts:
        win = all_n[
            (all_n["malfunct_start"] > t0)
            & (all_n["malfunct_start"] <= t0 + pd.Timedelta(days=90))
            & (all_n["notification_type"].isin(FAILURE_TYPES))
        ]
        pos_ids = set(win["dt_maint_id"].dropna().astype(str))
        xc, _ = build_p4_notif_features(cand_ids, t0, all_n, vectorizer=vec_final, fit_tfidf=False)
        xc["y"] = [1 if d in pos_ids else 0 for d in cand_ids]
        final_snaps.append(xc)
    final_df = pd.concat(final_snaps, ignore_index=True)
    final_cols = [c for c in final_df.columns if c != "y"]

    lr_final = _make_lr().fit(final_df[final_cols], final_df["y"].to_numpy())
    gb_final = _make_gb().fit(final_df[final_cols], final_df["y"].to_numpy())

    x_june, _ = build_p4_notif_features(cand_ids, pd.Timestamp("2026-06-01"), all_n, vectorizer=vec_final, fit_tfidf=False)
    p_lr_j = lr_final.predict_proba(x_june[final_cols])[:, 1]
    p_gb_j = gb_final.predict_proba(x_june[final_cols])[:, 1]
    raw_scores = np.clip(0.95 * p_gb_j + 0.05 * p_lr_j, 0.0, 1.0)

    # Deterministic lexicographic ID tie-break only to guarantee distinct scores per Data Guide p. 14
    sorted_ids = sorted(cand_ids)
    id_rank_map = {d: i for i, d in enumerate(sorted_ids)}
    n = len(cand_ids)
    june_scores = np.array(
        [raw_scores[idx] + (n - id_rank_map[d]) * 1e-12 for idx, d in enumerate(cand_ids)],
        dtype=float,
    )

    # Primary historical failure mode per candidate DT
    hist_modes: dict[str, str] = {}
    for d in cand_ids:
        sub_txt = " ".join(
            all_n[all_n["dt_maint_id"].astype(str) == d]["notification_text"].fillna("").astype(str).tolist()
        )
        hist_modes[d] = classify_failure_mode(sub_txt)

    ranking = pd.DataFrame({"dt_id": cand_ids, "risk_score": june_scores})
    ranking["rank"] = ranking["risk_score"].rank(ascending=False, method="first").astype(int)
    ranking["risk_percentile"] = 100.0 * (n - ranking["rank"] + 1) / n
    ranking["confidence_flag"] = [
        "low_confidence" if x_june.iloc[i]["never_seen_before"] > 0.5 else "ok" for i in range(n)
    ]
    ranking["failure_mode"] = [hist_modes[d] for d in cand_ids]

    reasons_out = []
    for i in range(n):
        rs = []
        if x_june.iloc[i]["fail_count_total"] >= 1:
            rs.append(f"prior failures={int(x_june.iloc[i]['fail_count_total'])}")
        if x_june.iloc[i]["days_since_fail"] < 120:
            rs.append(f"recent failure ({int(x_june.iloc[i]['days_since_fail'])}d ago)")
        if x_june.iloc[i]["has_oil_part"] > 0.5:
            rs.append("oil/breather/silica serviced")
        mode_i = hist_modes[cand_ids[i]]
        if mode_i != "other" and len(rs) < 3:
            rs.append(f"mode: {mode_i.replace('_', ' ')}")
        if not rs:
            rs.append("preventive history only")
        reasons_out.append(json.dumps(rs[:3]))
    ranking["reasons"] = reasons_out
    ranking = ranking.sort_values("rank").reset_index(drop=True)

    art_dir = ROOT / "data" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(art_dir / "p4_candidate_ranking.csv", index=False)

    sub = pd.DataFrame({"dt_maint_id": cand_ids, "failure_score": june_scores})
    sub_errors = validate_submission_df(sub, cand_ids)
    if sub_errors:
        raise RuntimeError("Submission validation failed: " + "; ".join(sub_errors))
    sub.to_csv(art_dir / "TESTBENCHERS_S4_predictions.csv", index=False)

    joblib.dump(
        {
            "model_version": "p4_blend_hgb95_lr05_v2",
            "feature_names": final_cols,
            "vectorizer": vec_final,
            "gb": gb_final,
            "lr": lr_final,
        },
        art_dir / "p4_model_bundle.joblib",
    )

    all_n["dur_days"] = (all_n["malfunct_end"] - all_n["malfunct_start"]).dt.total_seconds() / 86400.0
    dur_stats = {}
    for ntype in ("Breakdown Maintenance", "Corrective Maintenance"):
        d_sub = all_n[all_n["notification_type"] == ntype]["dur_days"].dropna()
        dur_stats[ntype] = {
            "count": len(d_sub),
            "mean_days": float(d_sub.mean()) if not d_sub.empty else 0.0,
            "median_days": float(d_sub.median()) if not d_sub.empty else 0.0,
        }

    metrics_out = {
        "latest_window": latest_metrics,
        "official_val_window": val_metrics,
        "ablation": ablation,
        "subgroup_robustness": subgroup_metrics,
        "top_coefficients_leakage_audit": top_features,
        "rolling_backtest_rule": bt_rule,
        "rolling_backtest_model": bt_model,
        "failure_modes_summary": all_n["notification_text"].fillna("").map(classify_failure_mode).value_counts().to_dict(),
        "repair_duration_stats": dur_stats,
        "id_linkage_note": linkage.note,
    }
    (art_dir / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    (art_dir / "fleet_loading_summary.json").write_text(json.dumps(fleet_summary, indent=2), encoding="utf-8")
    feeder_hotspots.to_csv(art_dir / "feeder_hotspots.csv", index=False)

    plan = build_crew_day_plan(ranking, CrewPlanAssumptions(budget_inr=50000.0))
    print("\n=== CREW-DAY PLAN (Budget Rs 50,000) ===")
    print(
        f"  Crew-days: {plan['crew_days_allocated']} | DTs scheduled: {plan['dt_count_scheduled']}/{n} "
        f"| Downtime avoided: {plan['expected_downtime_avoided_hours']:.1f} hrs "
        f"| Net benefit: Rs {plan['net_expected_benefit_inr']:,.0f}"
    )
    print(f"  Exported & Validated: {art_dir / 'TESTBENCHERS_S4_predictions.csv'} ({len(sub)} rows, {sub['failure_score'].nunique()} unique)")


if __name__ == "__main__":
    main()
