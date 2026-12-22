"""Model training, calibration, reason codes, and ranking export (Sec 9.3, 9.6, 9.9)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from triagegrid_ml.adapter.loader import CanonicalDataset
from triagegrid_ml.features.builders import (
    collect_safe_notes_text,
    compute_history_features,
    compute_loading_features,
)


def rule_baseline_score(feat_df: pd.DataFrame) -> np.ndarray:
    """Transparent heuristic baseline: overload fraction + recency since maintenance."""
    overload = feat_df.get("load_overload_frac", pd.Series(0.0, index=feat_df.index)).fillna(0.0)
    days = feat_df.get("days_since_last_maint", pd.Series(0.0, index=feat_df.index)).clip(lower=0.0)
    raw = 0.7 * overload + 0.3 * np.tanh(days / 365.0)
    return np.clip(raw.to_numpy(dtype=float), 0.0, 1.0)


def build_feature_table(
    dataset: CanonicalDataset,
    snapshots: pd.DataFrame,
    keywords: list[str],
    vectorizer: TfidfVectorizer | None = None,
    fit_tfidf: bool = False,
) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Assemble numeric + TF-IDF features for all (dt_id, cutoff) rows."""
    records = []
    texts = []
    for _, row in snapshots.iterrows():
        dt_id = str(row["dt_id"])
        cutoff = row["cutoff"]
        h = compute_history_features(
            dt_id, cutoff, dataset.maintenance_event, dataset.breakdown_event
        )
        l_feat = compute_loading_features(dt_id, cutoff, dataset.loading_obs)
        txt, n_feat = collect_safe_notes_text(
            dt_id, cutoff, dataset.work_note, dataset.breakdown_event, keywords
        )
        texts.append(txt)
        records.append({**h, **l_feat, **n_feat})

    num_df = pd.DataFrame(records, index=snapshots.index)
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=50, ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b"
        )
    if fit_tfidf:
        tfidf_mat = vectorizer.fit_transform(texts) if any(texts) else np.zeros((len(texts), 0))
    else:
        tfidf_mat = (
            vectorizer.transform(texts)
            if hasattr(vectorizer, "vocabulary_") and len(vectorizer.vocabulary_) > 0
            else np.zeros((len(texts), 0))
        )

    if tfidf_mat.shape[1] > 0:
        tfidf_cols = [f"tfidf_{t}" for t in vectorizer.get_feature_names_out()]
        tfidf_df = pd.DataFrame(tfidf_mat.toarray(), columns=tfidf_cols, index=snapshots.index)
        full_df = pd.concat([num_df, tfidf_df], axis=1)
    else:
        full_df = num_df
    return full_df, vectorizer


def train_models(X_train: pd.DataFrame, y_train: np.ndarray, seed: int = 42) -> dict:
    """Train L2 logistic baseline and HistGradientBoosting primary model."""
    logistic = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
        ]
    )
    logistic.fit(X_train, y_train)

    gb = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=3,
        learning_rate=0.05,
        l2_regularization=1.0,
        min_samples_leaf=5,
        random_state=seed,
    )
    gb.fit(X_train, y_train)
    return {"logistic": logistic, "gb": gb, "feature_names": list(X_train.columns)}


def generate_reason_codes(row: pd.Series) -> list[str]:
    """Generate plain-language reason codes for a DT (Section 9.9)."""
    reasons = []
    if row.get("load_overload_frac", 0.0) > 0.1 or row.get("load_peak", 0.0) > 1.0:
        reasons.append("repeated overload periods")
    if row.get("days_since_last_maint", -1.0) > 180 or row.get("maint_missing", 0.0) > 0.5:
        reasons.append("long time since maintenance")
    if row.get("prior_breakdowns", 0.0) >= 1:
        reasons.append("prior breakdown history")
    kw_hits = [c.removeprefix("kw_") for c in row.index if c.startswith("kw_") and row[c] > 0.5]
    if kw_hits:
        reasons.append(f"notes mention {', '.join(kw_hits[:2])}")
    if not reasons:
        reasons.append("baseline fleet risk profile")
    return reasons[:3]
