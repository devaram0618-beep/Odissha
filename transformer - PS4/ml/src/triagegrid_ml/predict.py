"""Offline deterministic predict CLI (FR-009 / ML-T07) with unlinked-ID fallback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from triagegrid_ml.adapter.loader import load_canonical_dataset
from triagegrid_ml.features.failure_modes import (
    diagnose_id_linkage,
    summarize_failure_modes,
)
from triagegrid_ml.models.fallback_ranker import rank_unlinked_candidates
from triagegrid_ml.models.pipeline import (
    build_feature_table,
    generate_reason_codes,
    rule_baseline_score,
)


def run_predict(
    input_dir: Path,
    output_path: Path,
    model_path: Path | None = None,
    schema_map_path: Path = Path("ml/configs/schema_map.yaml"),
    lexicon_path: Path = Path("ml/configs/lexicon.yaml"),
    candidate_ids: list[str] | None = None,
) -> pd.DataFrame:
    dataset = load_canonical_dataset(input_dir, schema_map_path)
    lexicon = yaml.safe_load(lexicon_path.read_text(encoding="utf-8"))["keywords"]

    # Check ID linkage honestly (master vs notifications)
    notif_path = input_dir / yaml.safe_load(schema_map_path.read_text(encoding="utf-8"))["entities"]["maintenance_notifications"]["file"]
    notif_raw = pd.read_csv(notif_path)
    rec_col = yaml.safe_load(schema_map_path.read_text(encoding="utf-8"))["entities"]["maintenance_notifications"]["columns"]["record_dt_id"]
    notes_col = yaml.safe_load(schema_map_path.read_text(encoding="utf-8"))["entities"]["maintenance_notifications"]["columns"]["work_notes"]

    linkage = diagnose_id_linkage(
        dataset.dt_asset["dt_id"].astype(str).tolist(),
        notif_raw[rec_col].astype(str).tolist() if rec_col in notif_raw.columns else [],
    )
    failure_modes = summarize_failure_modes(
        notif_raw.rename(columns={notes_col: "text"}) if notes_col in notif_raw.columns else pd.DataFrame()
    )

    if not linkage.linkable:
        out = rank_unlinked_candidates(
            dataset.dt_asset,
            dataset.loading_obs,
            candidate_dt_ids=candidate_ids,
            cutoff_before="2026-06-01",
            failure_mode_stats=failure_modes,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)
        return out

    dt_ids = (
        [str(x) for x in candidate_ids]
        if candidate_ids is not None
        else dataset.dt_asset["dt_id"].astype(str).tolist()
    )
    all_dates = pd.concat(
        [
            dataset.maintenance_event["date"],
            dataset.work_note["date"],
            dataset.loading_obs["date"],
        ],
        ignore_index=True,
    ).dropna()
    cutoff = all_dates.max() + pd.Timedelta(seconds=1) if not all_dates.empty else pd.Timestamp.utcnow()
    snapshots = pd.DataFrame([{"dt_id": d, "cutoff": cutoff} for d in dt_ids])

    if model_path is not None and model_path.exists():
        bundle = joblib.load(model_path)
        X, _ = build_feature_table(
            dataset, snapshots, lexicon, vectorizer=bundle["vectorizer"], fit_tfidf=False
        )
        for col in bundle["feature_names"]:
            if col not in X.columns:
                X[col] = 0.0
        X = X[bundle["feature_names"]]
        scores = bundle["gb"].predict_proba(X)[:, 1]
        model_label = bundle.get("model_version", "gb_v1")
    else:
        X, _ = build_feature_table(dataset, snapshots, lexicon, fit_tfidf=False)
        scores = rule_baseline_score(X)
        model_label = "baseline_rule_fallback"

    out = pd.DataFrame({"dt_id": dt_ids, "risk_score": scores})
    out["rank"] = out["risk_score"].rank(ascending=False, method="first").astype(int)
    n = len(out)
    out["risk_percentile"] = 100.0 * (n - out["rank"] + 1) / n if n > 0 else 0.0
    out["confidence_flag"] = [
        "low_confidence"
        if (X.iloc[i].get("load_missing", 0.0) > 0.5 and X.iloc[i].get("maint_missing", 0.0) > 0.5)
        else "ok"
        for i in range(n)
    ]
    out["reasons"] = [json.dumps(generate_reason_codes(X.iloc[i])) for i in range(n)]
    out["model_label"] = model_label
    out = out.sort_values("rank").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="TriageGrid offline deterministic predict CLI")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()
    run_predict(args.input, args.output, model_path=args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
