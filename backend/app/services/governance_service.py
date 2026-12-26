"""Workspace 8 — Immutable V1.0 Validated Baseline & Live V3.0 Governance Aggregator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import (
    DEPARTMENT_PRESETS,
    EVIDENCE_BADGE_V1,
    EVIDENCE_BADGE_V3,
    V1_VALIDATED_BASELINE,
)
from app.db.database import (
    get_near_miss_summary,
    get_osce_summary,
    get_settings,
    get_telemetry_summary,
    list_near_misses,
)

# Strictly annotated V1.0 Validated Baseline visual curve series (preserving verbatim 75% peak metrics)
_V1_THRESHOLD_SWEEP = [
    {"threshold": 60, "sensitivity": 99.2, "specificity": 89.6, "accuracy": 94.4, "f1": 94.6},
    {"threshold": 65, "sensitivity": 99.2, "specificity": 92.8, "accuracy": 96.0, "f1": 96.1},
    {"threshold": 70, "sensitivity": 98.4, "specificity": 95.2, "accuracy": 96.8, "f1": 96.9},
    {"threshold": 75, "sensitivity": 98.4, "specificity": 96.8, "accuracy": 97.6, "f1": 97.62},
    {"threshold": 80, "sensitivity": 93.6, "specificity": 97.6, "accuracy": 95.6, "f1": 95.5},
    {"threshold": 85, "sensitivity": 87.2, "specificity": 98.4, "accuracy": 92.8, "f1": 92.4},
    {"threshold": 90, "sensitivity": 78.4, "specificity": 99.2, "accuracy": 88.8, "f1": 87.5},
]

_V1_ABLATION = [
    {"layer_en": "Levenshtein Only (50%)", "layer_ar": "Levenshtein فقط", "accuracy": 84.8, "sensitivity": 86.4, "f1": 85.1},
    {"layer_en": "Lev + Metaphone (85%)", "layer_ar": "Lev + Metaphone", "accuracy": 92.4, "sensitivity": 93.6, "f1": 92.6},
    {"layer_en": "Full 3-Layer V1.0 (75% thr)", "layer_ar": "النموذج الكامل V1.0 (3 طبقات)", "accuracy": 97.6, "sensitivity": 98.4, "f1": 97.62},
]


def get_v1_baseline_payload() -> dict[str, Any]:
    return {
        "evidence_badge": EVIDENCE_BADGE_V1,
        "baseline": V1_VALIDATED_BASELINE,
        "threshold_curve": _V1_THRESHOLD_SWEEP,
        "ablation_study": _V1_ABLATION,
        "v3_comparison_note": {
            "badge": EVIDENCE_BADGE_V3,
            "gap_pair": "Vincristine / Vinblastine",
            "v1_score_pct": 72.0,
            "v1_threshold_pct": 75.0,
            "v3_score_pct": 99.8,
            "v3_tier": "TIER 4 · HARD STOP",
        },
    }


def get_governance_summary(db_path: Path | None = None) -> dict[str, Any]:
    telemetry = get_telemetry_summary(db_path)
    near_miss_sum = get_near_miss_summary(db_path)
    osce_sum = get_osce_summary(db_path)
    settings = get_settings(db_path)
    return {
        "evidence_badge": EVIDENCE_BADGE_V3,
        "telemetry": telemetry,
        "near_miss_summary": near_miss_sum,
        "recent_near_misses": list_near_misses(limit=20, db_path=db_path),
        "osce_summary": osce_sum,
        "settings": settings,
        "department_presets": list(DEPARTMENT_PRESETS.values()),
    }
