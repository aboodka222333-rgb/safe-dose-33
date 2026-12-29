"""Central configuration and immutable V1.0 validated baseline constants."""
from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = APP_DIR / "data"
PROD_DB_PATH = DATA_DIR / "prod.sqlite"
DEMO_DB_PATH = DATA_DIR / "demo_seed.sqlite"
DB_PATH = PROD_DB_PATH
DEMO_FIXTURE_PATH = DATA_DIR / "demo_seed_fixture.json"
REGISTRY_PATH = DATA_DIR / "lasa_registry.json"
MASTER_LASA_15K_JSON_PATH = BACKEND_DIR / "data" / "Safe-Dose_Master_LASA_15000_Database.json"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

JWT_SECRET = os.environ.get(
    "SAFEDOSE_JWT_SECRET",
    "safedose-3-2-local-dev-secret-key-change-in-prod-9f2a4c8e",
)
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 480
DEMO_TOKEN_EXPIRE_MINUTES = 60

EXTERNAL_API_TIMEOUT_SEC = 5.0
API_CACHE_TTL_HOURS = 24

EVIDENCE_BADGE_V1 = "V1.0 Validated Baseline"
EVIDENCE_BADGE_V3 = "V3.0 Engineering Architecture"
EVIDENCE_BADGE_V32 = "V3.2 Engineering Architecture"

DEPARTMENT_PRESETS: dict[str, dict[str, float | str]] = {
    "standard": {
        "key": "standard",
        "label_en": "Standard Hospital Pharmacy",
        "label_ar": "صيدلية المستشفى القياسية",
        "tier3_threshold": 75.0,
        "tier2_threshold": 50.0,
        "tier4_high_alert_threshold": 88.0,
    },
    "icu": {
        "key": "icu",
        "label_en": "ICU / Critical Care",
        "label_ar": "العناية المركزة (ICU)",
        "tier3_threshold": 70.0,
        "tier2_threshold": 45.0,
        "tier4_high_alert_threshold": 85.0,
    },
    "outpatient": {
        "key": "outpatient",
        "label_en": "Outpatient Pharmacy",
        "label_ar": "صيدلية العيادات الخارجية",
        "tier3_threshold": 78.0,
        "tier2_threshold": 52.0,
        "tier4_high_alert_threshold": 88.0,
    },
}

# Immutable V1.0 Validated Baseline — verbatim values from AGENTS.md (NEVER alter or mix with V3.0).
V1_VALIDATED_BASELINE = {
    "badge": EVIDENCE_BADGE_V1,
    "engine": "3-layer hybrid (Levenshtein 50% + Metaphone 35% + Clinical Context 15%)",
    "optimal_threshold_pct": 75.0,
    "reference_pairs": 106,
    "train_pairs": 85,
    "test_pairs": 21,
    "simulated_cases": 36000,
    "test_scenarios_n": 250,
    "confusion_matrix": {"tp": 123, "fp": 4, "tn": 121, "fn": 2},
    "accuracy_pct": 97.6,
    "sensitivity_pct": 98.4,
    "specificity_pct": 96.8,
    "precision_pct": 96.85,
    "f1_score_pct": 97.62,
    "mcnemar_chi2": 24.32,
    "mcnemar_p": "< 0.0001",
    "error_rate_before_pct": 28.0,
    "error_rate_after_pct": 0.4,
    "verification_time_before_sec": 45.0,
    "verification_time_after_sec": 1.2,
    "documented_error_gap": {
        "pair": "Vincristine / Vinblastine",
        "v1_score_pct": 72.0,
        "threshold_pct": 75.0,
        "reason": "Double spelling error and non-standard abbreviation",
    },
    "field_survey": {
        "participants": 100,
        "region": "Al-Jouf Region, Saudi Arabia",
        "acceptance_rate_pct": 91.0,
        "hospitals": [
            {"ar": "مستشفى القريات العام", "en": "Al-Qurayyat General Hospital"},
            {"ar": "مستشفى الملك عبدالعزيز التخصصي بسكاكا", "en": "King Abdulaziz Specialist Hospital, Sakaka"},
            {"ar": "مستشفى دومة الجندل العام", "en": "Dumat Al-Jandal General Hospital"},
        ],
    },
    "standards": ["SFDA", "ISMP", "FDA", "WHO", "SPSC", "HL7 FHIR R4 / CDS Hooks"],
}
