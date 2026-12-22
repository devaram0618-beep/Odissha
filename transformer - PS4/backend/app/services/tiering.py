"""Transparent Priority Tier Engine (Section 11.4)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TierCutoffs:
    p1_percentile: float = 95.0
    p2_percentile: float = 80.0


def assign_priority_tier(
    ml_percentile: float,
    node_level: str | None,
    cutoffs: TierCutoffs = TierCutoffs(),
) -> tuple[str, str]:
    """Combine ML percentile and node stress level into (tier, note).

    Rules (Section 11.4):
    - P1: node_level == HIGH, or ml_percentile >= 95
    - P2: node_level == ELEVATED, or ml_percentile >= 80
    - P3: all other DTs
    - Node evidence may escalate a tier, never lower it.
    - When node is INVALID or absent, tier comes from ML percentile alone.
    """
    level = (node_level or "ABSENT").upper()
    if level == "HIGH" or ml_percentile >= cutoffs.p1_percentile:
        tier = "P1"
    elif level == "ELEVATED" or ml_percentile >= cutoffs.p2_percentile:
        tier = "P2"
    else:
        tier = "P3"

    if level in ("ABSENT", "INVALID"):
        note = "records_only" if level == "ABSENT" else "node_invalid_fallback_to_ml"
    else:
        note = f"ml_plus_node_{level.lower()}"
    return tier, note
