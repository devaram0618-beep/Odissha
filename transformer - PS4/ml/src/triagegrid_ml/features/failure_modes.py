"""Failure-mode mining and ID-linkage diagnostics for Problem 4 (work notes & masked IDs)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

FAILURE_MODE_RULES: dict[str, tuple[str, ...]] = {
    "oil_leakage": ("oil", "leak", "seepage", "gasket", "level", "breather", "silica"),
    "bushing_terminal": ("bushing", "terminal", "stud", "lug", "jumper", "connector", "spark"),
    "overload_heating": ("overload", "overheat", "heating", "hot", "load", "temp", "thermal"),
    "fuse_protection": ("fuse", "horn gap", "hg", "do", "ab switch", "trip", "breaker"),
    "winding_core": ("winding", "coil", "burnt", "burn", "short", "earth", "megger", "ir"),
    "lightning_surge": ("lightning", "surge", "arrestor", "la", "flash"),
}


def classify_failure_mode(text: str) -> str:
    """Classify a normalized work-note string into a primary failure-mode category."""
    if not text:
        return "other"
    lowered = text.lower()
    for mode, keywords in FAILURE_MODE_RULES.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in keywords):
            return mode
    return "other"


def summarize_failure_modes(notes_df: pd.DataFrame, text_col: str = "text") -> dict[str, dict[str, float]]:
    """Return counts and shares of failure-mode categories across maintenance records."""
    if notes_df.empty or text_col not in notes_df.columns:
        return {}
    modes = notes_df[text_col].fillna("").astype(str).map(classify_failure_mode)
    counts = modes.value_counts()
    total = int(counts.sum())
    return {
        str(mode): {"count": int(cnt), "share": float(cnt / total) if total > 0 else 0.0}
        for mode, cnt in counts.items()
    }


@dataclass(frozen=True)
class IdLinkageReport:
    total_master: int
    total_notif_ids: int
    exact_matches: int
    suffix6_matches: int
    prefix6_matches: int
    alnum_matches: int
    linkable: bool
    note: str


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def diagnose_id_linkage(master_ids: list[str], notif_ids: list[str]) -> IdLinkageReport:
    """Check exact, suffix-6, prefix-6, and alphanumeric overlap between master and notification IDs."""
    m_set = {str(x).strip().lower() for x in master_ids if str(x).strip()}
    n_set = {str(x).strip().lower() for x in notif_ids if str(x).strip()}

    exact = len(m_set & n_set)
    m_suf6 = {x[-6:] for x in m_set if len(x) >= 6}
    n_suf6 = {x[-6:] for x in n_set if len(x) >= 6}
    suf6 = len(m_suf6 & n_suf6)

    m_pre6 = {x[:6] for x in m_set if len(x) >= 6}
    n_pre6 = {x[:6] for x in n_set if len(x) >= 6}
    pre6 = len(m_pre6 & n_pre6)

    m_al = {_alnum(x) for x in m_set}
    n_al = {_alnum(x) for x in n_set}
    alnum = len(m_al & n_al)

    linkable = exact > 0 or suf6 >= 5
    note = (
        f"exact={exact}, suffix6={suf6}, prefix6={pre6}, alnum={alnum}. "
        + (
            "Linkable IDs found."
            if linkable
            else "IDs cannot be reliably linked; use loading/rating/feeder fallback + failure-mode stats."
        )
    )
    return IdLinkageReport(
        total_master=len(m_set),
        total_notif_ids=len(n_set),
        exact_matches=exact,
        suffix6_matches=suf6,
        prefix6_matches=pre6,
        alnum_matches=alnum,
        linkable=linkable,
        note=note,
    )
