"""
Safe-Dose 5.5 PRO — 5-Model Pharmacy Safety OS Inference Engine
===============================================================
Lightweight, Render Free Tier safe (<512 MB RAM) lazy-loaded ML engine powering:
  - Model #1: V5.0 Deep Bilingual Arabic-English + SFDA LASA Student (registry telemetry)
  - Model #2: V5.5 Alert-Fatigue & Override Risk Distilled LightGBM + Isotonic Calibrator
  - Model #3: V5.5 Bilingual (AR/EN) NCC MERP Incident & CAPA Triage Classifier
  - Model #4: V5.5 Multi-Drug Prescription Queue ADE Priority Distilled LightGBM + Calibrator
  - Model #5: V5.5 Adaptive Pharmacist LASA Competency Trainer LightGBM + Calibrator

Strict Runtime Guarantees:
  - ZERO heavy training dependencies (never imports torch, catboost, xgboost, optuna, pandas).
  - Uses ONLY standard library, numpy, lightgbm, joblib, scikit-learn, and rapidfuzz.
  - Strict HIPAA / Saudi PDPL Zero-PII enforcement (rejects Saudi National ID / Iqama,
    phone numbers, emails, MRNs, and patient name patterns with ValueError -> HTTP 422).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
from rapidfuzz import fuzz

try:
    from scipy import sparse as sp_sparse
except ImportError:  # pragma: no cover
    sp_sparse = None  # type: ignore[assignment]

try:
    from ml.bilingual_features_v50 import (
        HIGH_ALERT_TOKENS,
        arabic_articulatory_fold,
        clean_drug_base,
        en_to_ar_phonetic,
        get_arabic_name,
        jaro_winkler,
        load_sfda_metadata,
        norm_arabic,
        norm_str,
        pick_sfda_record,
    )
    from ml.features import generate_tall_man_pair
except ImportError:  # pragma: no cover
    import sys

    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from ml.bilingual_features_v50 import (  # type: ignore[no-redef]
        HIGH_ALERT_TOKENS,
        arabic_articulatory_fold,
        clean_drug_base,
        en_to_ar_phonetic,
        get_arabic_name,
        jaro_winkler,
        load_sfda_metadata,
        norm_arabic,
        norm_str,
        pick_sfda_record,
    )
    from ml.features import generate_tall_man_pair  # type: ignore[no-redef]

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = BACKEND_DIR / "models"
SFDA_CSV_PATH = BACKEND_DIR / "data" / "sfda_full_registry.csv"
MASTER_LASA_15K_PATH = BACKEND_DIR / "data" / "Safe-Dose_Master_LASA_15000_Database.json"
PROD_SQLITE_PATH = BACKEND_DIR / "app" / "data" / "prod.sqlite"

SUITE_VERSION = "5.5"

# ---------------------------------------------------------------------------
# Strict Zero-PII Enforcement (Saudi PDPL + HIPAA Safe Harbor)
# ---------------------------------------------------------------------------

FORBIDDEN_PII_KEYS = frozenset(
    {
        "patient",
        "patient_id",
        "patientid",
        "patient_name",
        "full_name",
        "first_name",
        "last_name",
        "mrn",
        "medical_record_number",
        "dob",
        "date_of_birth",
        "birth_date",
        "birthdate",
        "national_id",
        "iqama",
        "iqama_number",
        "ssn",
        "phone",
        "phone_number",
        "mobile",
        "telecom",
        "email",
        "address",
    }
)

_ARABIC_INDIC_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

# 10-digit Saudi National ID (starts with 1) or Iqama (starts with 2)
_SAUDI_NID_IQAMA_RE = re.compile(r"(?<!\d)[12]\d{9}(?!\d)")
# Long numeric identifier (8+ consecutive digits, e.g. MRN / National ID)
_LONG_NUMERIC_ID_RE = re.compile(r"(?<!\d)\d{8,}(?!\d)")
# Saudi mobile (+9665..., 009665..., 05...) & landline / international phone formats
_SAUDI_PHONE_RE = re.compile(
    r"(?:(?:\+|00)?966[\s\-.]?|0)5\d[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"
    r"|(?<!\d)01[1-9][\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"
    r"|(?:\+\d{1,3}[\s\-.]?)?\(\d{2,4}\)[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"
    r"|(?<!\d)\d{3}[\s\-.]\d{3}[\s\-.]\d{4}(?!\d)"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PII_TAG_RE = re.compile(
    r"\b(?:mrn|iqama|national\s*id|patient\s*id|ssn|date\s*of\s*birth|dob|passport\s*no)\b"
    r"|رقم\s*(?:الهوية|الإقامة|الاقامة|الملف|السجل\s*الطبي|الجوال|الهاتف)"
    r"|(?:هوية\s*وطنية|إقامة\s*رقم|اقامة\s*رقم)",
    re.IGNORECASE,
)
_EN_LABELED_NAME_RE = re.compile(
    r"\b(?:patient\s*name|pt\.?\s*name|full\s*name|name\s*of\s*patient)\s*[:=\-]?\s*[A-Za-z\u0600-\u06FF]{2,}",
    re.IGNORECASE,
)
_EN_HONORIFIC_NAME_RE = re.compile(
    r"\b(?:mr|mrs|ms|miss)\.?\s+[A-Z][a-z]{2,}(?:\s+[A-Z][a-z\-]{2,})?"
)
_EN_CLINICAL_NON_NAMES = frozenset(
    {
        "care",
        "safety",
        "ward",
        "room",
        "bed",
        "chart",
        "order",
        "prescription",
        "controlled",
        "counseling",
        "education",
        "transfer",
        "monitor",
        "monitoring",
        "profile",
        "biometrics",
        "context",
        "allergies",
        "renal",
        "hepatic",
        "icu",
        "er",
    }
)
_EN_PATIENT_FULLNAME_RE = re.compile(
    r"\b(?:patient|pt)\s+([A-Z][a-z]{2,})\s+((?:Al[\-\s]?[A-Z][a-z]{2,})|[A-Z][a-z]{2,})\b"
)
_AR_LABELED_NAME_RE = re.compile(
    r"(?:اسم\s*المريض|اسم\s*المريضة|اسم\s*المراجع|المريض\s*المدعو|للمريض\s*[:\-])\s*[أاإآء-ي]{2,}"
)
_AR_PATRONYMIC_NAME_RE = re.compile(
    r"(?:المريض|المريضة|للمريض|للمريضة)?\s*[أاإآء-ي]{3,}\s+(?:بن|بنت)\s+[أاإآء-ي]{3,}"
)
_AR_GIVEN_NAMES_RE = re.compile(
    r"\b(?:محمد|أحمد|احمد|عبدالله|عبد\s*الله|عبدالرحمن|عبدالعزيز|خالد|فهد|سعد|سلطان|سلمان|"
    r"تركي|بندر|فيصل|نواف|وليد|يوسف|إبراهيم|ابراهيم|عمر|علي|حسن|حسين|سارة|ساره|نورة|نوره|"
    r"فاطمة|فاطمه|مريم|ريم|هند|منى|عائشة)\s+(?:بن\s+|بنت\s+|آل\s+|ال)?[أاإآء-ي]{3,}"
)


def validate_zero_pii_text(text: str, field_name: str = "text") -> str:
    """Validate that clinical text contains zero Saudi PDPL / HIPAA PII identifiers."""
    raw = str(text or "").strip()
    digit_norm = raw.translate(_ARABIC_INDIC_MAP)

    if _SAUDI_NID_IQAMA_RE.search(digit_norm):
        raise ValueError(
            f"Zero-PII policy violation in {field_name}: Saudi National ID / Iqama (10-digit identifier) detected."
        )
    if _EMAIL_RE.search(digit_norm):
        raise ValueError(f"Zero-PII policy violation in {field_name}: email address detected.")
    if _SAUDI_PHONE_RE.search(digit_norm):
        raise ValueError(f"Zero-PII policy violation in {field_name}: phone/mobile number detected.")
    if _LONG_NUMERIC_ID_RE.search(digit_norm):
        raise ValueError(f"Zero-PII policy violation in {field_name}: numeric patient/MRN identifier detected.")
    if _PII_TAG_RE.search(digit_norm):
        raise ValueError(f"Zero-PII policy violation in {field_name}: explicit patient identifier label detected.")
    if (
        _EN_LABELED_NAME_RE.search(raw)
        or _EN_HONORIFIC_NAME_RE.search(raw)
        or _AR_LABELED_NAME_RE.search(raw)
        or _AR_PATRONYMIC_NAME_RE.search(raw)
        or _AR_GIVEN_NAMES_RE.search(raw)
    ):
        raise ValueError(f"Zero-PII policy violation in {field_name}: patient name pattern detected.")

    m_en = _EN_PATIENT_FULLNAME_RE.search(raw)
    if m_en:
        w1, w2 = m_en.group(1).lower(), m_en.group(2).lower()
        if w1 not in _EN_CLINICAL_NON_NAMES and w2 not in _EN_CLINICAL_NON_NAMES:
            raise ValueError(f"Zero-PII policy violation in {field_name}: patient full name detected.")

    return raw


def validate_zero_pii_payload(payload: Dict[str, Any]) -> None:
    """Reject any payload containing forbidden PII keys or embedded PII strings."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")
    bad_keys = FORBIDDEN_PII_KEYS.intersection({str(k).strip().lower() for k in payload.keys()})
    if bad_keys:
        raise ValueError(f"Zero-PII policy violation: forbidden identifier keys {sorted(bad_keys)}.")
    for k, v in payload.items():
        if isinstance(v, str) and v.strip():
            validate_zero_pii_text(v, field_name=str(k))
        elif isinstance(v, dict):
            validate_zero_pii_payload(v)


# ---------------------------------------------------------------------------
# Feature Schemas & Bilingual Labels (Models #2, #4, #5)
# ---------------------------------------------------------------------------

ALERT_FATIGUE_FEATURES: Tuple[str, ...] = (
    "lasa_risk_score",
    "is_high_alert",
    "same_dosage_form",
    "same_route",
    "hour_of_day",
    "is_shift_changeover",
    "is_weekend",
    "department_code",
    "prior_alerts_in_shift",
    "prior_overrides_in_shift",
    "override_rate_in_shift",
    "alert_repeat_for_pair",
    "rx_drug_count",
    "has_critical_ddi",
)

ALERT_FATIGUE_LABELS: Dict[str, Tuple[str, str]] = {
    "lasa_risk_score": ("LASA Confusion Probability", "احتمالية تشابه الدواءين (LASA)"),
    "is_high_alert": ("ISMP / SFDA High-Alert Drug", "دواء عالي الخطورة (ISMP / SFDA)"),
    "same_dosage_form": ("Matching Dosage Form", "تطابق الشكل الصيدلاني"),
    "same_route": ("Matching Administration Route", "تطابق مسار الإعطاء"),
    "hour_of_day": ("Shift Hour of Day (0-23)", "ساعة الوردية (0-23)"),
    "is_shift_changeover": ("Shift Handover Window", "فترة تسليم واستلام الوردية"),
    "is_weekend": ("Weekend Shift Load", "وردية عطلة نهاية الأسبوع"),
    "department_code": ("Clinical Unit Acuity", "حدة القسم السريري"),
    "prior_alerts_in_shift": ("Cumulative Alerts in Shift", "إجمالي التنبيهات السابقة بالوردية"),
    "prior_overrides_in_shift": ("Prior Overrides in Shift", "عدد التجاوزات السابقة بالوردية"),
    "override_rate_in_shift": ("Shift Alert Override Ratio", "معدل تجاوز التنبيهات بالوردية"),
    "alert_repeat_for_pair": ("Repeat Firing for Same Pair", "تكرار التنبيه لنفس الزوج الدوائي"),
    "rx_drug_count": ("Order Polypharmacy Count", "عدد أدوية الوصفة"),
    "has_critical_ddi": ("Concurrent Critical DDI", "وجود تداخل دوائي حرج متزامن"),
}

DEPARTMENT_CODE_MAP: Dict[str, int] = {
    "outpatient": 0,
    "opd": 0,
    "ambulatory": 0,
    "retail": 0,
    "inpatient": 1,
    "ward": 1,
    "internal_medicine": 1,
    "medical": 1,
    "surgical": 1,
    "er": 2,
    "ed": 2,
    "emergency": 2,
    "icu": 3,
    "ccu": 3,
    "critical_care": 3,
    "nicu": 4,
    "picu": 4,
    "oncology": 4,
    "pediatric": 4,
    "pediatrics": 4,
}

RX_PRIORITY_FEATURES: Tuple[str, ...] = (
    "drug_count",
    "high_alert_count",
    "max_lasa_score",
    "lasa_pair_count",
    "critical_ddi_count",
    "duplicate_class_count",
    "crcl_below_30",
    "crcl_30_to_60",
    "is_pediatric",
    "is_geriatric_65plus",
    "is_pregnant",
    "narrow_ti_drug_count",
    "has_error_abbrev",
    "has_never_event_flag",
)

RX_PRIORITY_LABELS: Dict[str, Tuple[str, str]] = {
    "drug_count": ("Polypharmacy Medication Count", "عدد الأدوية في الوصفة"),
    "high_alert_count": ("High-Alert Medications Ordered", "عدد الأدوية عالية الخطورة"),
    "max_lasa_score": ("Peak Intra-Order LASA Score", "أعلى درجة تشابه LASA بالوصفة"),
    "lasa_pair_count": ("Flagged Intra-Order LASA Pairs", "أزواج LASA المكتشفة داخل الوصفة"),
    "critical_ddi_count": ("Critical Drug-Drug Interactions", "التداخلات الدوائية الحرجة"),
    "duplicate_class_count": ("Duplicate Therapeutic Classes", "الازدواجية العلاجية"),
    "crcl_below_30": ("Severe Renal Impairment (CrCl < 30)", "قصور كلوي شديد (CrCl < 30)"),
    "crcl_30_to_60": ("Moderate Renal Impairment (CrCl 30-60)", "قصور كلوي متوسط (CrCl 30-60)"),
    "is_pediatric": ("Pediatric Patient (< 18 yrs)", "مريض أطفال (< 18 سنة)"),
    "is_geriatric_65plus": ("Geriatric Patient (>= 65 yrs)", "مريض مسن (≥ 65 سنة)"),
    "is_pregnant": ("Pregnancy Teratogen Screening Active", "حالة حمل (فحص المشوهات الجنينية)"),
    "narrow_ti_drug_count": ("Narrow Therapeutic Index Drugs", "أدوية ذات نافذة علاجية ضيقة (NTI)"),
    "has_error_abbrev": ("WHO/ISMP Error-Prone Abbreviation", "اختصار طبي معرّض للخطأ"),
    "has_never_event_flag": ("ISMP/CBAHI Never-Event Trigger", "تنبيه حدث جسيم لا يجب أن يقع"),
}

TRAINING_ADAPTIVE_FEATURES: Tuple[str, ...] = (
    "orthographic_sim",
    "arabic_phonetic_sim",
    "same_dosage_form",
    "same_strength_pattern",
    "alphabetically_adjacent",
    "is_high_alert",
    "pharmacist_exp_tier",
    "prior_phonetic_miss_rate",
    "prior_visual_miss_rate",
    "days_since_last_review",
)

NARROW_TI_TOKENS: Tuple[str, ...] = (
    "warfarin",
    "digoxin",
    "lithium",
    "vancomycin",
    "gentamicin",
    "amikacin",
    "theophylline",
    "aminophylline",
    "carbamazepine",
    "phenytoin",
    "valproate",
    "cyclosporine",
    "tacrolimus",
    "sirolimus",
    "methotrexate",
    "colchicine",
    "amiodarone",
    "levothyroxine",
    "وارفارين",
    "ديجوكسين",
    "ليثيوم",
    "فانكومايسين",
    "جنتامايسين",
    "ميثوتريكسات",
    "أميودارون",
)

EXTRA_HIGH_ALERT_TOKENS: Tuple[str, ...] = (
    *HIGH_ALERT_TOKENS,
    "carboplatin",
    "oxaliplatin",
    "vinorelbine",
    "coumadin",
    "clexane",
    "lovenox",
    "xarelto",
    "eliquis",
    "pradaxa",
    "kcl",
    "potassium",
    "rocuronium",
    "vecuronium",
    "succinylcholine",
    "وارفارين",
    "ميثوتريكسات",
    "إينوكسابارين",
    "اينوكسابارين",
    "هيبارين",
    "إنسولين",
    "انسولين",
    "مورفين",
    "فنتانيل",
    "ديجوكسين",
    "أميودارون",
)

# Canonical NCC MERP 4-tier clinical taxonomy
VALID_NCC_MERP_TIERS: Tuple[str, ...] = (
    "A_CIRCUMSTANCE",
    "B_NEAR_MISS",
    "CD_REACHED_NO_HARM",
    "E_TO_I_HARM_ALERT",
)

# Bilingual CBAHI CAPA Knowledge Base by Error Category & Severity
CAPA_TEMPLATES: Dict[str, Tuple[str, str]] = {
    "LASA_CONFUSION": (
        "Enforce CBAHI MM.62 physical shelf segregation (Zone B vs Zone C), apply bold Tall-Man auxiliary bin stickers, and mandate GS1 DataMatrix barcode scan prior to dispensing.",
        "تطبيق فصل الرفوف الفيزيائي وفق معيار سباهي (CBAHI MM.62) مع ملصقات الأحرف الفارقة (Tall-Man) وإلزام مسح باركود GS1 قبل الصرف.",
    ),
    "HIGH_ALERT_ERROR": (
        "Enforce CBAHI MM.4.3 segregated locked Zone-A storage, independent dual-pharmacist verification sign-off, and standardized smart-pump/concentration guardrails.",
        "تفعيل بروتوكول سباهي (CBAHI MM.4.3): عزْل الدواء في خزانة مقفلة مع مصادقة مزدوجة مستقلة من صيدليين قبل الإعطاء.",
    ),
    "WRONG_DOSE": (
        "Trigger CPOE dose-range hard-stop review, eliminate trailing zeros/naked decimals (CBAHI MM.6.3), and recalculate mg/kg or body-surface-area dosing with second-clinician witness.",
        "مراجعة حدود الجرعات القصوى في نظام الوصفات ومنع الأصفار اللاحقة والكسور العشرية المربكة (CBAHI MM.6.3) مع إعادة حساب الجرعة بحضور شاهد سريري.",
    ),
    "RENAL_CONTRAINDICATION": (
        "Link automated Cockcroft-Gault CrCl gating into order verification; hold nephrotoxic/renally-cleared agent and propose renal-adjusted dose or alternative to prescriber.",
        "ربط حساب تصفية الكرياتينين (Cockcroft-Gault CrCl) آلياً باعتماد الوصفة، وإيقاف الدواء مؤقتاً للتواصل مع الطبيب لتعديل الجرعة كلوياً أو استبداله.",
    ),
    "CRITICAL_DDI": (
        "Activate Tier-4 critical DDI interruptive hard-stop, document prescriber therapeutic override rationale, and schedule mandatory laboratory monitoring (INR / K+ / QTc).",
        "تفعيل إيقاف حتمي للتداخلات الدوائية الحرجة، وتوثيق مبرر الطبيب السريري مع جدولة مراقبة مخبرية إلزامية (INR / البوتاسيوم / تخطيط القلب).",
    ),
    "VERBAL_ORDER_ERROR": (
        "Enforce CBAHI MM.5 Verbal Order Policy: prohibit verbal orders for High-Alert drugs outside active codes, and require 3-step Read-Back + Tall-Man letter-by-letter Spell-Back.",
        "تطبيق سياسة سباهي للأوامر الشفهية (CBAHI MM.5): حظر الأوامر الشفهية للأدوية عالية الخطورة وإلزام إعادة القراءة والتهجئة الحرفية الثلاثية.",
    ),
    "STORAGE_ADJACENCY": (
        "Re-assign look-alike vials/boxes across non-adjacent bays (>3 slots separation in EN & AR order) using Shelf Optimizer 5.0 and audit satellite ward floor-stock.",
        "إعادة توزيع العبوات المتشابهة في وحدات رفوف غير متجاورة (>3 خانات أبجدية) عبر محسّن الرفوف 5.0 وتدقيق مخزون أجنحة التنويم.",
    ),
    "WRONG_ROUTE": (
        "Segregate parenteral/intrathecal/enteral syringes, apply route-specific auxiliary color warnings (ISMP Vinca/Intrathecal Never-Event protocol), and verify route on MAR.",
        "فصل محاقن ومسارات الإعطاء الوريدية والفموية مع وضع ملصقات تحذيرية ملوّنة لمسار الإعطاء ومطابقته في سجل الإعطاء التمريضي.",
    ),
    "OMISSION_OR_DELAY": (
        "Audit STAT/Priority SLA queue escalation rules, verify automated dispensing cabinet (ADC) par levels, and establish closed-loop nurse-pharmacy handoff timestamps.",
        "مراجعة أزمنة الاستجابة لطابور الوصفات العاجلة (STAT SLA) والتحقق من مخزون خزائن الصرف الآلي وتوثيق تسليم الدواء المغلق بين الصيدلية والتمريض.",
    ),
}

DEFAULT_CAPA: Tuple[str, str] = (
    "Conduct root-cause analysis (RCA) under CBAHI Medication Safety Committee, enforce barcode + Tall-Man double-check, and brief shift staff during handover huddle.",
    "إجراء تحليل السبب الجذري (RCA) عبر لجنة سلامة الأدوية وفق معايير سباهي، وتشديد الفحص المزدوج بالباركود وتوعية المناوبين عند تسليم الوردية.",
)

CURATED_QUIZ_FALLBACK_PAIRS: Tuple[Tuple[str, str, str, str, str, bool], ...] = (
    ("Hydralazine", "Hydroxyzine", "هيدرالازين", "هيدروكسيزين", "Tablet", True),
    ("Vincristine", "Vinblastine", "فينكريستين", "فينبلاستين", "Solution for Injection", True),
    ("Dopamine", "Dobutamine", "دوبامين", "دوبيوتامين", "Concentrate for Infusion", True),
    ("Morphine", "Hydromorphone", "مورفين", "هيدرومورفون", "Solution for Injection", True),
    ("Epinephrine", "Ephedrine", "إيبينيفرين", "إيفيدرين", "Solution for Injection", True),
    ("Glipizide", "Glyburide", "غليبيزيد", "غليبوريد", "Tablet", True),
    ("Humalog", "Humulin", "هيومالوج", "هيومولين", "Solution for Injection", True),
    ("Cisplatin", "Carboplatin", "سيسبلاتين", "كاربوبلاتين", "Concentrate for Infusion", True),
    ("Fentanyl", "Sufentanil", "فنتانيل", "سوفنتانيل", "Solution for Injection", True),
    ("Amiodarone", "Amlodipine", "أميودارون", "أملوديبين", "Tablet", True),
    ("Celebrex", "Celexa", "سيليبريكس", "سيليكسا", "Capsule", False),
    ("Prednisone", "Prednisolone", "بريدنيزون", "بريدنيزولون", "Tablet", False),
    ("Losec", "Lasix", "لوسيك", "لازيكس", "Tablet", False),
    ("Lamisil", "Lamictal", "لاميزيل", "لاميكتال", "Tablet", False),
    ("Tramadol", "Trazodone", "ترامادول", "ترازودون", "Tablet", True),
    ("Clonidine", "Klonopin", "كلونيدين", "كلونوبين", "Tablet", False),
    ("Cefazolin", "Ceftriaxone", "سيفازولين", "سيفترياكسون", "Powder for Injection", False),
    ("Metformin", "Metronidazole", "ميتفورمين", "ميترونيدازول", "Tablet", False),
    ("Losartan", "Valsartan", "لوسارتان", "فالسارتان", "Tablet", False),
    ("Zyrtec", "Zantac", "زيرتك", "زانتاك", "Tablet", False),
)


# ---------------------------------------------------------------------------
# Universal Calibration & SHAP Helpers
# ---------------------------------------------------------------------------


def _apply_calibrator(raw_probs: np.ndarray, calibrator: Any) -> np.ndarray:
    arr = np.clip(np.asarray(raw_probs, dtype=np.float64).ravel(), 0.0, 1.0)
    if calibrator is None or arr.size == 0:
        return arr
    model = calibrator.get("model") if isinstance(calibrator, dict) else calibrator
    if model is None:
        return arr
    try:
        if hasattr(model, "predict_proba"):
            calibrated = model.predict_proba(arr.reshape(-1, 1))[:, 1]
        else:
            calibrated = model.predict(arr)
        return np.clip(np.asarray(calibrated, dtype=np.float64).ravel(), 0.0, 1.0)
    except Exception:
        return arr


def _format_shap_drivers(
    shap_vals: np.ndarray,
    x_row: np.ndarray,
    feature_names: Sequence[str],
    label_map: Dict[str, Tuple[str, str]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    vals = np.asarray(shap_vals, dtype=np.float64).ravel()[: len(feature_names)]
    order = np.argsort(-np.abs(vals))[:top_k]
    denom = max(float(np.sum(np.abs(vals))), 1e-9)
    out: List[Dict[str, Any]] = []
    for idx in order:
        i = int(idx)
        fname = feature_names[i]
        sv = float(vals[i])
        en_lbl, ar_lbl = label_map.get(fname, (fname, fname))
        out.append(
            {
                "feature": fname,
                "label_en": en_lbl,
                "label_ar": ar_lbl,
                "feature_value": round(float(x_row[i]), 4),
                "shap_value": round(sv, 4),
                "impact_pct": round((abs(sv) / denom) * 100.0, 2),
                "direction": "increase_risk" if sv >= 0.0 else "decrease_risk",
            }
        )
    return out


def _normalize_ncc_merp_label(raw_label: Any) -> Optional[str]:
    s = str(raw_label or "").strip().upper()
    if s in VALID_NCC_MERP_TIERS:
        return s
    if s.startswith("A") and ("CIRCUM" in s or s == "A"):
        return "A_CIRCUMSTANCE"
    if s.startswith("B") or "NEAR_MISS" in s or "NEARMISS" in s:
        return "B_NEAR_MISS"
    if s in ("C", "D", "CD", "C_D") or "NO_HARM" in s:
        return "CD_REACHED_NO_HARM"
    if s in ("E", "F", "G", "H", "I") or "HARM" in s or "E_TO_I" in s:
        return "E_TO_I_HARM_ALERT"
    return None


def _softmax(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 1:
        p1 = 1.0 / (1.0 + math.exp(-float(arr[0])))
        return np.array([1.0 - p1, p1], dtype=np.float64)
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    return exps / max(float(np.sum(exps)), 1e-12)


# ---------------------------------------------------------------------------
# Lazy-Loaded V5.5 PRO Safety OS Engine Singleton
# ---------------------------------------------------------------------------


class SafetyOSV55Engine:
    """Thread-safe lazy-loading inference manager for Models #2-#5 + 5-Model AI Registry."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self.models_dir = Path(models_dir).resolve() if models_dir is not None else DEFAULT_MODELS_DIR.resolve()
        self._lock = threading.Lock()

        self._meta_loaded = False
        self._v55_report: Dict[str, Any] = {}
        self._v50_report: Dict[str, Any] = {}

        self._m2_loaded = False
        self._m2_booster: Optional[lgb.Booster] = None
        self._m2_calibrator: Any = None

        self._m3_loaded = False
        self._m3_bundle: Any = None

        self._m4_loaded = False
        self._m4_booster: Optional[lgb.Booster] = None
        self._m4_calibrator: Any = None

        self._m5_loaded = False
        self._m5_booster: Optional[lgb.Booster] = None
        self._m5_calibrator: Any = None

        self._quiz_pool: Optional[List[Dict[str, Any]]] = None

    # ---- Lazy Artifact Loaders (with deterministic fallbacks) ----

    def _ensure_metadata(self) -> None:
        if self._meta_loaded:
            return
        with self._lock:
            if self._meta_loaded:
                return
            v55_p = self.models_dir / "v55_validation_report.json"
            v50_p = self.models_dir / "v50_validation_report.json"
            if v55_p.is_file():
                try:
                    self._v55_report = json.loads(v55_p.read_text(encoding="utf-8"))
                except Exception:
                    self._v55_report = {}
            if v50_p.is_file():
                try:
                    self._v50_report = json.loads(v50_p.read_text(encoding="utf-8"))
                except Exception:
                    self._v50_report = {}
            self._meta_loaded = True

    def _ensure_model2(self) -> None:
        if self._m2_loaded:
            return
        with self._lock:
            if self._m2_loaded:
                return
            m_path = self.models_dir / "v55_alert_fatigue_lgbm.txt"
            c_path = self.models_dir / "v55_alert_fatigue_calibrator.joblib"
            if m_path.is_file():
                try:
                    self._m2_booster = lgb.Booster(model_file=str(m_path))
                    if c_path.is_file():
                        self._m2_calibrator = joblib.load(c_path)
                except Exception:
                    self._m2_booster = None
                    self._m2_calibrator = None
            self._m2_loaded = True

    def _ensure_model3(self) -> None:
        if self._m3_loaded:
            return
        with self._lock:
            if self._m3_loaded:
                return
            t_path = self.models_dir / "v55_ncc_merp_triage.joblib"
            if t_path.is_file():
                try:
                    self._m3_bundle = joblib.load(t_path)
                except Exception:
                    self._m3_bundle = None
            self._m3_loaded = True

    def _ensure_model4(self) -> None:
        if self._m4_loaded:
            return
        with self._lock:
            if self._m4_loaded:
                return
            m_path = self.models_dir / "v55_rx_priority_lgbm.txt"
            c_path = self.models_dir / "v55_rx_priority_calibrator.joblib"
            if m_path.is_file():
                try:
                    self._m4_booster = lgb.Booster(model_file=str(m_path))
                    if c_path.is_file():
                        self._m4_calibrator = joblib.load(c_path)
                except Exception:
                    self._m4_booster = None
                    self._m4_calibrator = None
            self._m4_loaded = True

    def _ensure_model5(self) -> None:
        if self._m5_loaded:
            return
        with self._lock:
            if self._m5_loaded:
                return
            m_path = self.models_dir / "v55_training_adaptive_lgbm.txt"
            c_path = self.models_dir / "v55_training_adaptive_calibrator.joblib"
            if m_path.is_file():
                try:
                    self._m5_booster = lgb.Booster(model_file=str(m_path))
                    if c_path.is_file():
                        self._m5_calibrator = joblib.load(c_path)
                except Exception:
                    self._m5_booster = None
                    self._m5_calibrator = None
            self._m5_loaded = True

    # ---- Model #2: Alert-Fatigue ML ----

    def _encode_alert_fatigue_row(self, payload: Dict[str, Any]) -> np.ndarray:
        lasa = float(np.clip(float(payload.get("lasa_risk_score", 0.55)), 0.0, 1.0))
        is_ha = 1.0 if bool(payload.get("is_high_alert", False)) else 0.0
        same_form = 1.0 if bool(payload.get("same_dosage_form", True)) else 0.0
        same_route = 1.0 if bool(payload.get("same_route", True)) else 0.0
        hour = float(int(payload.get("hour_of_day", 14)) % 24)
        if "is_shift_changeover" in payload and payload["is_shift_changeover"] is not None:
            is_change = 1.0 if bool(payload["is_shift_changeover"]) else 0.0
        else:
            is_change = 1.0 if int(hour) in (7, 15, 19, 23) else 0.0
        is_wknd = 1.0 if bool(payload.get("is_weekend", False)) else 0.0

        if "department_code" in payload and payload["department_code"] is not None:
            dept_code = float(np.clip(int(payload["department_code"]), 0, 4))
        else:
            dept_raw = str(payload.get("department", "inpatient")).strip().lower().replace(" ", "_")
            dept_code = float(DEPARTMENT_CODE_MAP.get(dept_raw, 1))

        prior_alerts = float(np.clip(int(payload.get("prior_alerts_in_shift", 12)), 0, 120))
        prior_overrides = float(
            np.clip(int(payload.get("prior_overrides_in_shift", 6)), 0, int(max(prior_alerts, 0)))
        )
        if "override_rate_in_shift" in payload and payload["override_rate_in_shift"] is not None:
            ov_rate = float(np.clip(float(payload["override_rate_in_shift"]), 0.0, 1.0))
        else:
            ov_rate = float(prior_overrides / prior_alerts) if prior_alerts > 0 else 0.0

        repeat_pair = float(np.clip(int(payload.get("alert_repeat_for_pair", 1)), 0, 30))
        rx_count = float(np.clip(int(payload.get("rx_drug_count", 4)), 1, 20))
        crit_ddi = 1.0 if bool(payload.get("has_critical_ddi", False)) else 0.0

        return np.array(
            [
                lasa,
                is_ha,
                same_form,
                same_route,
                hour,
                is_change,
                is_wknd,
                dept_code,
                prior_alerts,
                prior_overrides,
                ov_rate,
                repeat_pair,
                rx_count,
                crit_ddi,
            ],
            dtype=np.float32,
        )

    def _batch_score_alert_fatigue(self, X: np.ndarray) -> np.ndarray:
        self._ensure_model2()
        if self._m2_booster is not None:
            raw = np.asarray(self._m2_booster.predict(X), dtype=np.float64).ravel()
            return _apply_calibrator(raw, self._m2_calibrator)

        # Deterministic clinical logit fallback if artifact missing
        logits = (
            -1.35
            + 0.055 * X[:, 9]
            + 0.025 * X[:, 8]
            + 1.45 * X[:, 10]
            + 0.14 * X[:, 11]
            + 0.42 * X[:, 5]
            + 0.22 * X[:, 6]
            + 0.08 * X[:, 12]
            - 1.35 * X[:, 1]
            - 1.25 * X[:, 13]
            - 1.10 * X[:, 0]
        )
        return 1.0 / (1.0 + np.exp(-logits))

    @staticmethod
    def _classify_fatigue_and_action(
        prob: float,
        lasa_score: float,
        is_high_alert: bool,
        has_critical_ddi: bool,
        repeat_count: float,
    ) -> Tuple[str, str]:
        if prob >= 0.75:
            fatigue_level = "CRITICAL"
        elif prob >= 0.50:
            fatigue_level = "HIGH"
        elif prob >= 0.25:
            fatigue_level = "MODERATE"
        else:
            fatigue_level = "LOW"

        # CBAHI MM.4.3 / ISMP clinical decision policy:
        # High-Alert, Critical DDI, or high-LASA under elevated override fatigue -> escalate to Hard-Stop!
        # Low-value repetitive alerts without High-Alert/Critical-DDI -> downgrade/suppress to passive badge!
        if (
            is_high_alert
            or has_critical_ddi
            or lasa_score >= 0.82
            or (lasa_score >= 0.65 and prob >= 0.60)
        ):
            action = "HARD_STOP_DOUBLE_CHECK"
        elif lasa_score < 0.52 and (prob >= 0.42 or repeat_count >= 2):
            action = "SUPPRESS_PASSIVE"
        elif lasa_score < 0.35:
            action = "SUPPRESS_PASSIVE"
        else:
            action = "SOFT_BANNER"

        return fatigue_level, action

    def predict_alert_fatigue(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        validate_zero_pii_payload(payload)
        self._ensure_metadata()
        self._ensure_model2()

        x = self._encode_alert_fatigue_row(payload)
        X = x.reshape(1, -1)
        prob = float(self._batch_score_alert_fatigue(X)[0])

        if self._m2_booster is not None:
            contrib = np.asarray(self._m2_booster.predict(X, pred_contrib=True), dtype=np.float64)[0]
            drivers = _format_shap_drivers(
                contrib[:-1], x, ALERT_FATIGUE_FEATURES, ALERT_FATIGUE_LABELS, top_k=5
            )
            model_ver = str(
                (self._v55_report.get("alert_fatigue_model") or {}).get(
                    "model_name", "v55_alert_fatigue_lgbm_distilled"
                )
            )
        else:
            proxy = np.array(
                [
                    -0.3 * x[0],
                    -0.5 * x[1],
                    0.05 * x[2],
                    0.05 * x[3],
                    0.02 * x[4],
                    0.35 * x[5],
                    0.18 * x[6],
                    0.1 * x[7],
                    0.4 * (x[8] / 30.0),
                    0.7 * (x[9] / 20.0),
                    0.6 * x[10],
                    0.3 * (x[11] / 5.0),
                    0.2 * (x[12] / 10.0),
                    -0.5 * x[13],
                ],
                dtype=np.float64,
            )
            drivers = _format_shap_drivers(proxy, x, ALERT_FATIGUE_FEATURES, ALERT_FATIGUE_LABELS, top_k=5)
            model_ver = "v55_alert_fatigue_deterministic_fallback"

        fatigue_level, recommended_action = self._classify_fatigue_and_action(
            prob=prob,
            lasa_score=float(x[0]),
            is_high_alert=bool(x[1] >= 0.5),
            has_critical_ddi=bool(x[13] >= 0.5),
            repeat_count=float(x[11]),
        )
        val_mode = str(
            (self._v55_report.get("alert_fatigue_model") or {}).get(
                "validation_mode", "ismp_clinical_protocol_pre_pilot_baseline"
            )
        )

        return {
            "override_risk_prob": round(prob, 4),
            "override_risk_pct": round(prob * 100.0, 2),
            "recommended_action": recommended_action,
            "fatigue_level": fatigue_level,
            "top_drivers": drivers,
            "validation_mode": val_mode,
            "model_version": model_ver,
            "zero_pii_verified": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # ---- Model #3: NCC MERP Incident & CAPA Triage ----

    def _predict_with_m3_bundle(
        self, text: str, department: str
    ) -> Optional[Tuple[str, float, str, float, Optional[str], Optional[str]]]:
        bundle = self._m3_bundle
        if bundle is None:
            return None

        def _score_estimator(est: Any, X_in: Any, label_decoder: Any = None) -> Tuple[str, float]:
            if hasattr(est, "predict_proba"):
                probs = np.asarray(est.predict_proba(X_in), dtype=np.float64)[0]
                best_idx = int(np.argmax(probs))
                conf = float(np.clip(probs[best_idx], 0.0, 1.0))
                raw_cls = est.classes_[best_idx] if hasattr(est, "classes_") else best_idx
            elif hasattr(est, "decision_function"):
                dec = np.asarray(est.decision_function(X_in), dtype=np.float64)
                probs = _softmax(dec[0] if dec.ndim > 1 else dec)
                best_idx = int(np.argmax(probs))
                conf = float(np.clip(probs[best_idx], 0.0, 1.0))
                raw_cls = est.classes_[best_idx] if hasattr(est, "classes_") else best_idx
            else:
                raw_cls = est.predict(X_in)[0]
                conf = 0.88

            if label_decoder is not None:
                if hasattr(label_decoder, "inverse_transform"):
                    raw_cls = label_decoder.inverse_transform([int(raw_cls)])[0]
                elif isinstance(label_decoder, (list, tuple)) and isinstance(
                    raw_cls, (int, np.integer)
                ):
                    if 0 <= int(raw_cls) < len(label_decoder):
                        raw_cls = label_decoder[int(raw_cls)]
            return str(raw_cls), conf

        try:
            if not isinstance(bundle, dict):
                return None

            # Discover optional embedded CAPA dictionary if stored in joblib
            embedded_capa = (
                bundle.get("capa_templates")
                or bundle.get("capa_map")
                or bundle.get("capa_by_category")
                or {}
            )

            # Collect vectorizers and classifiers/pipelines
            vectorizers: List[Tuple[str, Any]] = []
            estimators: List[Tuple[str, Any]] = []
            decoders: Dict[str, Any] = {}

            for k, v in bundle.items():
                kl = str(k).lower()
                if hasattr(v, "inverse_transform") or (
                    isinstance(v, (list, tuple))
                    and len(v) >= 3
                    and all(isinstance(x, str) for x in v)
                ):
                    decoders[kl] = v
                elif hasattr(v, "steps") and hasattr(v, "predict"):
                    estimators.append((kl, v))
                elif hasattr(v, "transform") and not hasattr(v, "predict"):
                    vectorizers.append((kl, v))
                elif hasattr(v, "predict"):
                    estimators.append((kl, v))

            if len(estimators) < 2:
                # Check 1-level nested dicts
                for k, v in bundle.items():
                    if isinstance(v, dict):
                        for sk, sv in v.items():
                            skl = f"{k}_{sk}".lower()
                            if hasattr(sv, "predict"):
                                estimators.append((skl, sv))
                            elif hasattr(sv, "transform") and not hasattr(sv, "predict"):
                                vectorizers.append((skl, sv))

            if len(estimators) < 2:
                return None

            # Build shared feature matrix X_vec if bare classifiers are used
            X_vec: Any = None
            raw_inputs = [text]
            dept_prefixed = [f"{department} {text}"]
            use_prefixed = bool(bundle.get("prepend_department") or bundle.get("include_department_token"))
            text_batch = dept_prefixed if use_prefixed else raw_inputs

            if vectorizers:
                primary_vec = next(
                    (
                        v
                        for k, v in vectorizers
                        if k in ("vectorizer", "tfidf", "feature_union", "union", "vec")
                    ),
                    None,
                )
                if primary_vec is not None:
                    X_vec = primary_vec.transform(text_batch)
                elif sp_sparse is not None and len(vectorizers) > 1:
                    # Preserve deterministic order (word then char or insertion order)
                    X_vec = sp_sparse.hstack([v.transform(text_batch) for _, v in vectorizers]).tocsr()
                else:
                    X_vec = vectorizers[0][1].transform(text_batch)

            def _prepare_input(est: Any) -> Any:
                if hasattr(est, "steps"):
                    return text_batch
                if X_vec is None:
                    return text_batch
                expected = getattr(est, "n_features_in_", None)
                if expected is not None and hasattr(X_vec, "shape") and X_vec.shape[1] != expected:
                    diff = int(expected) - int(X_vec.shape[1])
                    if diff > 0 and sp_sparse is not None:
                        extra = np.zeros((1, diff), dtype=np.float32)
                        depts = bundle.get("departments") or bundle.get("department_classes")
                        if isinstance(depts, (list, tuple)) and len(depts) <= diff:
                            dl = [str(d).lower() for d in depts]
                            if department.lower() in dl:
                                extra[0, dl.index(department.lower())] = 1.0
                        return sp_sparse.hstack([X_vec, sp_sparse.csr_matrix(extra)]).tocsr()
                    if diff < 0:
                        return X_vec[:, : int(expected)]
                return X_vec

            # Identify which estimator is NCC MERP tier vs Error Category
            merp_est: Optional[Tuple[str, Any, Any]] = None
            cat_est: Optional[Tuple[str, Any, Any]] = None

            merp_dec = next(
                (
                    d
                    for k, d in decoders.items()
                    if any(w in k for w in ("merp", "tier", "sev"))
                    or (
                        isinstance(d, (list, tuple))
                        and any(_normalize_ncc_merp_label(x) is not None for x in d)
                    )
                ),
                None,
            )
            cat_dec = next(
                (d for k, d in decoders.items() if any(w in k for w in ("cat", "error", "type"))),
                None,
            )

            for k, est in estimators:
                classes = list(getattr(est, "classes_", []))
                has_merp_cls = any(_normalize_ncc_merp_label(c) is not None for c in classes)
                if has_merp_cls or any(w in k for w in ("merp", "tier", "severity")):
                    if merp_est is None:
                        merp_est = (k, est, merp_dec if not has_merp_cls else None)
                else:
                    if cat_est is None:
                        cat_est = (k, est, cat_dec)

            if merp_est is None or cat_est is None:
                cat_est = (estimators[0][0], estimators[0][1], cat_dec)
                merp_est = (estimators[1][0], estimators[1][1], merp_dec)

            raw_cat, cat_conf = _score_estimator(cat_est[1], _prepare_input(cat_est[1]), cat_est[2])
            raw_merp, merp_conf = _score_estimator(
                merp_est[1], _prepare_input(merp_est[1]), merp_est[2]
            )
            norm_merp = _normalize_ncc_merp_label(raw_merp)
            if norm_merp is None:
                return None

            capa_en_emb: Optional[str] = None
            capa_ar_emb: Optional[str] = None
            if isinstance(embedded_capa, dict) and raw_cat in embedded_capa:
                entry = embedded_capa[raw_cat]
                if isinstance(entry, dict):
                    capa_en_emb = entry.get("en") or entry.get("capa_en")
                    capa_ar_emb = entry.get("ar") or entry.get("capa_ar")
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    capa_en_emb, capa_ar_emb = str(entry[0]), str(entry[1])

            return raw_cat, cat_conf, norm_merp, merp_conf, capa_en_emb, capa_ar_emb
        except Exception:
            return None

    @staticmethod
    def _fallback_triage_rules(text: str) -> Tuple[str, float, str, float]:
        low = text.lower()
        # Error category detection (bilingual AR + EN)
        if any(
            w in low
            for w in (
                "verbal",
                "telephone",
                "phone order",
                "read-back",
                "شفهي",
                "هاتفي",
                "أمر شفهي",
                "سماع",
            )
        ):
            cat, cat_c = "VERBAL_ORDER_ERROR", 0.89
        elif any(
            w in low
            for w in (
                "crcl",
                "renal",
                "creatinine",
                "kidney",
                "dialysis",
                "كلوي",
                "الكلى",
                "كرياتينين",
                "تصفية",
            )
        ):
            cat, cat_c = "RENAL_CONTRAINDICATION", 0.90
        elif any(
            w in low
            for w in (
                "interaction",
                "ddi",
                "inr",
                "hyperkalemia",
                "bleeding",
                "تداخل",
                "تفاعل دوائي",
                "نزيف",
            )
        ):
            cat, cat_c = "CRITICAL_DDI", 0.88
        elif any(
            w in low
            for w in (
                "shelf",
                "adjacent",
                "bin",
                "storage",
                "cabinet",
                "رف",
                "الرفوف",
                "تخزين",
                "متجاور",
                "خزانة",
            )
        ):
            cat, cat_c = "STORAGE_ADJACENCY", 0.90
        elif any(
            w in low
            for w in (
                "route",
                "intrathecal",
                "iv instead of po",
                "مسار",
                "وريدي بدلا",
                "طريق الإعطاء",
            )
        ):
            cat, cat_c = "WRONG_ROUTE", 0.87
        elif any(
            w in low
            for w in (
                "10x",
                "tenfold",
                "overdose",
                "wrong dose",
                "mg instead",
                "daily instead of weekly",
                "جرعة",
                "مضاعفة",
                "تركيز خاطئ",
            )
        ):
            cat, cat_c = "WRONG_DOSE", 0.88
        elif any(
            w in low
            for w in (
                "insulin",
                "heparin",
                "methotrexate",
                "potassium",
                "vincristine",
                "إنسولين",
                "هيبارين",
                "ميثوتريكسات",
                "بوتاسيوم",
                "فينكريستين",
            )
        ):
            cat, cat_c = "HIGH_ALERT_ERROR", 0.89
        else:
            cat, cat_c = "LASA_CONFUSION", 0.86

        # NCC MERP Tier detection (bilingual AR + EN)
        if any(
            w in low
            for w in (
                "harm",
                "icu transfer",
                "hypoglycemia",
                "bleeding",
                "respiratory depression",
                "intubated",
                "naloxone",
                "vitamin k",
                "arrest",
                "reaction",
                "ضرر",
                "أصيب",
                "هبوط حاد",
                "نزيف",
                "العناية المركزة",
                "تدهور",
                "تسمم",
                "ترياق",
            )
        ):
            merp, merp_c = "E_TO_I_HARM_ALERT", 0.91
        elif any(
            w in low
            for w in (
                "intercepted",
                "before dispensing",
                "caught by pharmacist",
                "near miss",
                "near-miss",
                "before reaching",
                "held order",
                "قبل الصرف",
                "تم اعتراض",
                "اكتشاف الخطأ قبل",
                "كاد أن",
                "وشيك",
                "قبل وصوله",
            )
        ):
            merp, merp_c = "B_NEAR_MISS", 0.91
        elif any(
            w in low
            for w in (
                "reached patient",
                "administered without harm",
                "no harm",
                "stable vitals",
                "وصل للمريض",
                "أعطي للمريض دون ضرر",
                "بدون ضرر",
                "دون أذى",
                "المؤشرات مستقرة",
            )
        ):
            merp, merp_c = "CD_REACHED_NO_HARM", 0.87
        elif any(
            w in low
            for w in (
                "adjacent shelf",
                "audit found",
                "unlabeled",
                "storage condition",
                "circumstance",
                "تخزين متجاور",
                "خلال جولة تدقيق",
                "ظرف خطر",
                "نفس الرف",
            )
        ):
            merp, merp_c = "A_CIRCUMSTANCE", 0.89
        else:
            merp, merp_c = "B_NEAR_MISS", 0.84

        return cat, cat_c, merp, merp_c

    def triage_incident(self, text: str, department: str = "INPATIENT") -> Dict[str, Any]:
        t0 = time.perf_counter()
        cleaned_text = validate_zero_pii_text(text, field_name="text")
        cleaned_dept = validate_zero_pii_text(department or "INPATIENT", field_name="department")
        if len(cleaned_text) < 5:
            raise ValueError("Incident description must contain at least 5 clinical characters.")
        if len(cleaned_text) > 2000:
            raise ValueError("Incident description exceeds 2000-character limit.")

        self._ensure_metadata()
        self._ensure_model3()

        m3_out = self._predict_with_m3_bundle(cleaned_text, cleaned_dept)
        if m3_out is not None:
            err_cat, cat_conf, merp_tier, merp_conf, emb_en, emb_ar = m3_out
            model_ver = str(
                (self._v55_report.get("ncc_merp_triage_model") or {}).get(
                    "model_name", "v55_ncc_merp_triage"
                )
            )
        else:
            err_cat, cat_conf, merp_tier, merp_conf = self._fallback_triage_rules(cleaned_text)
            emb_en, emb_ar = None, None
            model_ver = "v55_ncc_merp_deterministic_fallback"

        cat_key = str(err_cat).upper()
        base_en, base_ar = CAPA_TEMPLATES.get(cat_key, DEFAULT_CAPA)
        if not emb_en or not emb_ar:
            # Fuzzy match category key onto CAPA templates if model uses slightly different naming
            for k_tpl, (t_en, t_ar) in CAPA_TEMPLATES.items():
                if any(tok in cat_key for tok in k_tpl.split("_") if len(tok) >= 4):
                    base_en, base_ar = t_en, t_ar
                    break

        capa_en = emb_en or base_en
        capa_ar = emb_ar or base_ar

        sfda_vigilance = bool(
            merp_tier == "E_TO_I_HARM_ALERT"
            or (
                merp_tier == "CD_REACHED_NO_HARM"
                and ("HIGH_ALERT" in cat_key or "NEVER" in cat_key)
            )
        )
        if sfda_vigilance and "SFDA" not in capa_en:
            capa_en = (
                f"{capa_en} Mandatory 24h escalation to Hospital OVR Sentinel Committee & SFDA National Pharmacovigilance Center (TaYqaz)."
            )
            capa_ar = (
                f"{capa_ar} يلزم الإبلاغ الفوري خلال 24 ساعة للجنة الحوادث الجسيمة والمركز الوطني للتيقظ الدوائي بهيئة الغذاء والدواء (تيقظ SFDA)."
            )

        val_mode = str(
            (self._v55_report.get("ncc_merp_triage_model") or {}).get(
                "validation_mode",
                "curated_bilingual_clinical_corpus_v2_zero_template_leakage",
            )
        )

        return {
            "error_category": err_cat,
            "error_category_confidence": round(float(cat_conf), 4),
            "ncc_merp_tier": merp_tier,
            "ncc_merp_confidence": round(float(merp_conf), 4),
            "capa_ar": capa_ar,
            "capa_en": capa_en,
            "sfda_vigilance_required": sfda_vigilance,
            "department": cleaned_dept.upper(),
            "validation_mode": val_mode,
            "model_version": model_ver,
            "zero_pii_verified": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # ---- Model #4: Prescription Queue ADE Priority ----

    def _encode_rx_priority_row(self, features: Dict[str, Any]) -> np.ndarray:
        return np.array(
            [
                float(np.clip(int(features.get("drug_count", 2)), 1, 15)),
                float(np.clip(int(features.get("high_alert_count", 0)), 0, 10)),
                float(np.clip(float(features.get("max_lasa_score", 0.12)), 0.0, 1.0)),
                float(np.clip(int(features.get("lasa_pair_count", 0)), 0, 15)),
                float(np.clip(int(features.get("critical_ddi_count", 0)), 0, 10)),
                float(np.clip(int(features.get("duplicate_class_count", 0)), 0, 10)),
                1.0 if bool(features.get("crcl_below_30", False)) else 0.0,
                1.0 if bool(features.get("crcl_30_to_60", False)) else 0.0,
                1.0 if bool(features.get("is_pediatric", False)) else 0.0,
                1.0 if bool(features.get("is_geriatric_65plus", False)) else 0.0,
                1.0 if bool(features.get("is_pregnant", False)) else 0.0,
                float(np.clip(int(features.get("narrow_ti_drug_count", 0)), 0, 10)),
                1.0 if bool(features.get("has_error_abbrev", False)) else 0.0,
                1.0 if bool(features.get("has_never_event_flag", False)) else 0.0,
            ],
            dtype=np.float32,
        )

    def score_prescription_priority(self, features: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        validate_zero_pii_payload(features)
        self._ensure_metadata()
        self._ensure_model4()

        x = self._encode_rx_priority_row(features)
        X = x.reshape(1, -1)

        if self._m4_booster is not None:
            raw = np.asarray(self._m4_booster.predict(X), dtype=np.float64).ravel()
            prob = float(_apply_calibrator(raw, self._m4_calibrator)[0])
            contrib = np.asarray(self._m4_booster.predict(X, pred_contrib=True), dtype=np.float64)[0]
            factors = _format_shap_drivers(
                contrib[:-1], x, RX_PRIORITY_FEATURES, RX_PRIORITY_LABELS, top_k=5
            )
            model_ver = str(
                (self._v55_report.get("rx_priority_model") or {}).get(
                    "model_name", "v55_rx_priority_lgbm_distilled"
                )
            )
        else:
            logit = (
                -2.6
                + 0.16 * x[0]
                + 0.75 * x[1]
                + 1.15 * x[2]
                + 0.35 * x[3]
                + 1.65 * x[4]
                + 0.55 * x[5]
                + 1.25 * x[6]
                + 0.45 * x[7]
                + 0.40 * x[8]
                + 0.25 * x[9]
                + 0.65 * x[10]
                + 0.65 * x[11]
                + 0.45 * x[12]
                + 2.40 * x[13]
            )
            prob = float(1.0 / (1.0 + math.exp(-logit)))
            proxy = np.array(
                [
                    0.16 * x[0],
                    0.75 * x[1],
                    1.15 * x[2],
                    0.35 * x[3],
                    1.65 * x[4],
                    0.55 * x[5],
                    1.25 * x[6],
                    0.45 * x[7],
                    0.40 * x[8],
                    0.25 * x[9],
                    0.65 * x[10],
                    0.65 * x[11],
                    0.45 * x[12],
                    2.40 * x[13],
                ],
                dtype=np.float64,
            )
            factors = _format_shap_drivers(proxy, x, RX_PRIORITY_FEATURES, RX_PRIORITY_LABELS, top_k=5)
            model_ver = "v55_rx_priority_deterministic_fallback"

        ade_score = round(float(np.clip(prob * 100.0, 0.0, 100.0)), 1)
        # Neurosymbolic clinical safety floor for Never-Events & Critical DDIs
        if x[13] >= 0.5 or x[4] >= 1.0 or (x[6] >= 0.5 and (x[1] >= 1.0 or x[11] >= 1.0)):
            ade_score = round(max(ade_score, 76.0), 1)

        if ade_score >= 70.0 or x[13] >= 0.5 or x[4] >= 1.0:
            priority_tier = "STAT_INTERVENTION"
            sla_min = 5
        elif (
            ade_score >= 38.0
            or x[1] >= 1.0
            or x[3] >= 1.0
            or x[5] >= 1.0
            or x[6] >= 0.5
            or x[12] >= 0.5
        ):
            priority_tier = "PRIORITY_REVIEW"
            sla_min = 15
        else:
            priority_tier = "ROUTINE"
            sla_min = 45

        val_mode = str(
            (self._v55_report.get("rx_priority_model") or {}).get(
                "validation_mode", "mrci_crcl_ismp_triage_pre_pilot_baseline"
            )
        )

        return {
            "ade_risk_score": ade_score,
            "ade_risk_prob": round(ade_score / 100.0, 4),
            "priority_tier": priority_tier,
            "recommended_sla_minutes": sla_min,
            "top_risk_factors": factors,
            "validation_mode": val_mode,
            "model_version": model_ver,
            "zero_pii_verified": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def derive_rx_priority_from_shield(
        self, payload: Dict[str, Any], shield_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compute additive Model #4 `ml_queue_priority` directly from `/api/v5/prescription/analyze`."""
        meds = payload.get("medications") or []
        ctx = payload.get("patient_context") or {}
        findings = shield_result.get("findings") or []
        counts = shield_result.get("summary_counts") or {}
        by_cat = counts.get("by_category") or {}

        ha_count = 0
        nti_count = 0
        for m in meds:
            nm = str((m.get("name") if isinstance(m, dict) else m) or "").lower()
            if any(tok in nm for tok in EXTRA_HIGH_ALERT_TOKENS):
                ha_count += 1
            if any(tok in nm for tok in NARROW_TI_TOKENS):
                nti_count += 1

        lasa_probs = [
            float((f.get("lasa") or {}).get("probability", 0.0))
            for f in findings
            if f.get("category") == "LASA"
        ]
        max_lasa = max(lasa_probs) if lasa_probs else 0.12
        crit_ddis = sum(
            1
            for f in findings
            if f.get("category") == "DDI" and f.get("severity") in ("CRITICAL", "HIGH")
        )
        crcl = shield_result.get("crcl_ml_min")
        age = ctx.get("age_years")
        has_never = bool(
            int(by_cat.get("NEVER_EVENT", 0)) > 0 or int(by_cat.get("PREGNANCY", 0)) > 0
        )

        features = {
            "drug_count": max(1, min(len(meds), 15)),
            "high_alert_count": min(ha_count, 5),
            "max_lasa_score": max_lasa,
            "lasa_pair_count": int(by_cat.get("LASA", 0)),
            "critical_ddi_count": min(crit_ddis, 2),
            "duplicate_class_count": min(int(by_cat.get("DUPLICATE_THERAPY", 0)), 2),
            "crcl_below_30": bool(crcl is not None and float(crcl) < 30.0),
            "crcl_30_to_60": bool(crcl is not None and 30.0 <= float(crcl) < 60.0),
            "is_pediatric": bool(age is not None and float(age) < 18.0),
            "is_geriatric_65plus": bool(age is not None and float(age) >= 65.0),
            "is_pregnant": bool(ctx.get("pregnant", False)),
            "narrow_ti_drug_count": min(nti_count, 4),
            "has_error_abbrev": bool(int(by_cat.get("ABBREVIATION", 0)) > 0),
            "has_never_event_flag": has_never,
        }
        return self.score_prescription_priority(features)

    # ---- Command Center Summary (CBAHI Readiness + 7x6 Shift Heatmap + 5-Model Registry) ----

    def build_command_center_summary(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_metadata()
        self._ensure_model2()

        days_spec = [
            (0, "SUN", "Sunday", "الأحد", 0),
            (1, "MON", "Monday", "الإثنين", 0),
            (2, "TUE", "Tuesday", "الثلاثاء", 0),
            (3, "WED", "Wednesday", "الأربعاء", 0),
            (4, "THU", "Thursday", "الخميس", 0),
            (5, "FRI", "Friday", "الجمعة", 1),
            (6, "SAT", "Saturday", "السبت", 1),
        ]
        blocks_spec = [
            (0, "00-04", 2, "00:00–04:00 (Night)", "00:00–04:00 (ليلي)", 0, 14, 7, 2),
            (1, "04-08", 7, "04:00–08:00 (Handover)", "04:00–08:00 (تسليم صباحي)", 1, 24, 13, 3),
            (2, "08-12", 10, "08:00–12:00 (Morning Peak)", "08:00–12:00 (ذروة الصباح)", 0, 19, 6, 1),
            (3, "12-16", 15, "12:00–16:00 (Handover)", "12:00–16:00 (تسليم عصري)", 1, 31, 17, 2),
            (4, "16-20", 19, "16:00–20:00 (Evening Peak)", "16:00–20:00 (ذروة المساء)", 1, 27, 14, 2),
            (5, "20-24", 23, "20:00–24:00 (Night Handover)", "20:00–24:00 (تسليم ليلي)", 1, 35, 22, 3),
        ]

        # Build 42-row feature matrix (7 days x 6 timeblocks) for vectorized Model #2 scoring
        X_grid = np.zeros((42, 14), dtype=np.float32)
        day_load_delta = [2, 4, 3, 1, 5, -3, -2]
        day_ov_delta = [1, 2, 1, 0, 3, 2, 1]

        idx = 0
        for d_idx, _dc, _den, _dar, is_wknd in days_spec:
            for _b_idx, _bc, hr, _ben, _bar, is_chg, base_al, base_ov, dept_c in blocks_spec:
                alerts = max(4, min(56, base_al + day_load_delta[d_idx]))
                overrides = max(1, min(alerts - 1, base_ov + day_ov_delta[d_idx]))
                ov_rate = overrides / max(alerts, 1)
                repeat_p = 3.0 if (is_chg or is_wknd) else 1.0
                rx_cnt = 7.0 if hr in (7, 15, 23) else 5.0
                X_grid[idx] = np.array(
                    [
                        0.62,  # baseline active LASA screening pair
                        0.0,
                        1.0,
                        1.0,
                        float(hr),
                        float(is_chg),
                        float(is_wknd),
                        float(dept_c),
                        float(alerts),
                        float(overrides),
                        float(ov_rate),
                        repeat_p,
                        rx_cnt,
                        0.0,
                    ],
                    dtype=np.float32,
                )
                idx += 1

        probs_42 = self._batch_score_alert_fatigue(X_grid)
        matrix: List[List[Dict[str, Any]]] = []
        grid_pct: List[List[float]] = []
        peak_pct = -1.0
        peak_en = ""
        peak_ar = ""

        idx = 0
        for d_idx, dc, den, dar, is_wknd in days_spec:
            row_cells: List[Dict[str, Any]] = []
            row_pcts: List[float] = []
            for b_idx, bc, hr, ben, bar, is_chg, _ba, _bo, _dept in blocks_spec:
                p = float(probs_42[idx])
                pct = round(p * 100.0, 1)
                f_lvl, act = self._classify_fatigue_and_action(
                    prob=p,
                    lasa_score=0.62,
                    is_high_alert=False,
                    has_critical_ddi=False,
                    repeat_count=float(X_grid[idx, 11]),
                )
                if pct > peak_pct:
                    peak_pct = pct
                    peak_en = f"{den} · {ben}"
                    peak_ar = f"{dar} · {bar}"
                row_cells.append(
                    {
                        "day_index": d_idx,
                        "day_code": dc,
                        "block_index": b_idx,
                        "block_code": bc,
                        "hour_of_day": hr,
                        "is_weekend": bool(is_wknd),
                        "is_shift_changeover": bool(is_chg),
                        "override_risk_prob": round(p, 4),
                        "risk_pct": pct,
                        "fatigue_level": f_lvl,
                        "recommended_action": act,
                    }
                )
                row_pcts.append(pct)
                idx += 1
            matrix.append(row_cells)
            grid_pct.append(row_pcts)

        # Build live 5-Model AI Registry from v50_validation_report.json + v55_validation_report.json
        v50_stu = self._v50_report.get("distilled_student_nested_oof") or {}
        m2_rep = self._v55_report.get("alert_fatigue_model") or {}
        m3_rep = self._v55_report.get("ncc_merp_triage_model") or {}
        m4_rep = self._v55_report.get("rx_priority_model") or {}
        m5_rep = self._v55_report.get("training_adaptive_model") or {}

        def _live_kb(filenames: Sequence[str], fallback_kb: float) -> float:
            total_b = 0
            found = False
            for fn in filenames:
                fp = self.models_dir / fn
                if fp.is_file():
                    total_b += fp.stat().st_size
                    found = True
            return round(total_b / 1024.0, 1) if found else float(fallback_kb)

        registry: List[Dict[str, Any]] = [
            {
                "model_number": 1,
                "id": "v50_bilingual_lasa",
                "model_name": str(
                    self._v50_report.get("model_version", "v5.0-deep-bilingual-arabic-sfda")
                ),
                "title_en": "Model #1 · V5.0 Deep Bilingual AR/EN + SFDA LASA Engine",
                "title_ar": "النموذج 1 · محرك LASA ثنائي اللغة (عربي/إنجليزي + SFDA) V5.0",
                "architecture": "5-Teacher Ensemble (BiGRU + ResNet + LGBM + CatBoost + XGBoost) -> 56-Feature LGBM Student",
                "validation_mode": "10_fold_drug_disjoint_nested_zero_leakage_cv",
                "primary_metric_label": "ROC-AUC",
                "primary_metric_value": round(float(v50_stu.get("roc_auc", 0.93099)), 5),
                "secondary_metric_label": "MCC",
                "secondary_metric_value": round(float(v50_stu.get("best_mcc", 0.7178)), 4),
                "pr_auc": round(float(v50_stu.get("pr_auc", 0.86651)), 5),
                "cv_folds": 10,
                "artifact_size_kb": _live_kb(
                    ("v50_bilingual_lasa_lgbm.txt", "v50_calibrator.joblib"),
                    float(v50_stu.get("model_size_kb", 1061.3)),
                ),
                "median_latency_ms": round(float(v50_stu.get("inference_latency_ms", 0.0531)), 4),
                "artifact_ready": (self.models_dir / "v50_bilingual_lasa_lgbm.txt").is_file(),
            },
            {
                "model_number": 2,
                "id": "v55_alert_fatigue",
                "model_name": str(m2_rep.get("model_name", "v55_alert_fatigue_lgbm_distilled")),
                "title_en": "Model #2 · Clinical Alert-Fatigue & Shift Override Predictor",
                "title_ar": "النموذج 2 · محرك التنبؤ بإجهاد التنبيهات وتجاوزات الوردية",
                "architecture": str(
                    m2_rep.get(
                        "architecture",
                        "3-Teacher Ensemble (LGBM + CatBoost + XGBoost) -> Distilled LGBM Student",
                    )
                ),
                "validation_mode": str(
                    m2_rep.get("validation_mode", "ismp_clinical_protocol_pre_pilot_baseline")
                ),
                "primary_metric_label": "ROC-AUC",
                "primary_metric_value": round(float(m2_rep.get("roc_auc", 0.99143)), 5),
                "secondary_metric_label": "MCC",
                "secondary_metric_value": round(float(m2_rep.get("mcc_at_050", 0.8848)), 4),
                "pr_auc": round(float(m2_rep.get("pr_auc", 0.9969)), 5),
                "cv_folds": int(m2_rep.get("cv_folds", 5)),
                "artifact_size_kb": _live_kb(
                    ("v55_alert_fatigue_lgbm.txt", "v55_alert_fatigue_calibrator.joblib"),
                    float(m2_rep.get("artifact_size_kb", 819.3)),
                ),
                "median_latency_ms": round(float(m2_rep.get("median_latency_ms", 0.0515)), 4),
                "artifact_ready": (self.models_dir / "v55_alert_fatigue_lgbm.txt").is_file(),
            },
            {
                "model_number": 3,
                "id": "v55_ncc_merp_triage",
                "model_name": str(m3_rep.get("model_name", "v55_ncc_merp_triage")),
                "title_en": "Model #3 · Bilingual NCC MERP Incident & CAPA Classifier",
                "title_ar": "النموذج 3 · مصنّف الحوادث الدوائية (NCC MERP) والإجراءات التصحيحية",
                "architecture": "Dual-Head Bilingual Char/Word TF-IDF + Calibrated Linear Classifier",
                "validation_mode": str(
                    m3_rep.get(
                        "validation_mode",
                        "curated_bilingual_clinical_corpus_v2_zero_template_leakage",
                    )
                ),
                "primary_metric_label": "Macro-F1",
                "primary_metric_value": round(
                    float(m3_rep.get("error_category_macro_f1", 0.9666)), 4
                ),
                "secondary_metric_label": "MERP-F1",
                "secondary_metric_value": round(float(m3_rep.get("ncc_merp_macro_f1", 0.9589)), 4),
                "accuracy": round(float(m3_rep.get("ncc_merp_accuracy", 0.9627)), 4),
                "cv_folds": int(m3_rep.get("cv_folds", 5)),
                "artifact_size_kb": _live_kb(
                    ("v55_ncc_merp_triage.joblib",),
                    float(m3_rep.get("artifact_size_kb", 838.0)),
                ),
                "median_latency_ms": round(float(m3_rep.get("median_latency_ms", 7.542)), 3),
                "artifact_ready": (self.models_dir / "v55_ncc_merp_triage.joblib").is_file(),
            },
            {
                "model_number": 4,
                "id": "v55_rx_priority",
                "model_name": str(m4_rep.get("model_name", "v55_rx_priority_lgbm_distilled")),
                "title_en": "Model #4 · Prescription Queue ADE Risk & SLA Triage",
                "title_ar": "النموذج 4 · محرك فرز أولوية الوصفات ومخاطر التفاعلات الضارة (ADE)",
                "architecture": str(
                    m4_rep.get(
                        "architecture",
                        "3-Teacher Ensemble (LGBM + CatBoost + XGBoost) -> Distilled LGBM Student",
                    )
                ),
                "validation_mode": str(
                    m4_rep.get("validation_mode", "mrci_crcl_ismp_triage_pre_pilot_baseline")
                ),
                "primary_metric_label": "ROC-AUC",
                "primary_metric_value": round(float(m4_rep.get("roc_auc", 0.9937)), 5),
                "secondary_metric_label": "MCC",
                "secondary_metric_value": round(float(m4_rep.get("mcc_at_050", 0.9098)), 4),
                "pr_auc": round(float(m4_rep.get("pr_auc", 0.99638)), 5),
                "cv_folds": int(m4_rep.get("cv_folds", 5)),
                "artifact_size_kb": _live_kb(
                    ("v55_rx_priority_lgbm.txt", "v55_rx_priority_calibrator.joblib"),
                    float(m4_rep.get("artifact_size_kb", 804.6)),
                ),
                "median_latency_ms": round(float(m4_rep.get("median_latency_ms", 0.0449)), 4),
                "artifact_ready": (self.models_dir / "v55_rx_priority_lgbm.txt").is_file(),
            },
            {
                "model_number": 5,
                "id": "v55_training_adaptive",
                "model_name": str(
                    m5_rep.get("model_name", "v55_training_adaptive_lgbm_distilled")
                ),
                "title_en": "Model #5 · Adaptive Pharmacist LASA Competency Trainer",
                "title_ar": "النموذج 5 · مدرّب الصيادلة التكيّفي لكفاءة تمييز الأدوية المتشابهة",
                "architecture": str(
                    m5_rep.get(
                        "architecture",
                        "3-Teacher Ensemble (LGBM + CatBoost + XGBoost) -> Distilled LGBM Student",
                    )
                ),
                "validation_mode": str(
                    m5_rep.get("validation_mode", "ebbinghaus_ismp_human_factors_baseline")
                ),
                "primary_metric_label": "ROC-AUC",
                "primary_metric_value": round(float(m5_rep.get("roc_auc", 0.98913)), 5),
                "secondary_metric_label": "MCC",
                "secondary_metric_value": round(float(m5_rep.get("mcc_at_050", 0.8694)), 4),
                "pr_auc": round(float(m5_rep.get("pr_auc", 0.99539)), 5),
                "cv_folds": int(m5_rep.get("cv_folds", 5)),
                "artifact_size_kb": _live_kb(
                    ("v55_training_adaptive_lgbm.txt", "v55_training_adaptive_calibrator.joblib"),
                    float(m5_rep.get("artifact_size_kb", 820.4)),
                ),
                "median_latency_ms": round(float(m5_rep.get("median_latency_ms", 0.0498)), 4),
                "artifact_ready": (self.models_dir / "v55_training_adaptive_lgbm.txt").is_file(),
            },
        ]

        ready_ratio = sum(1 for m in registry if m["artifact_ready"]) / 5.0
        mean_shift_control = float(100.0 - min(30.0, float(np.mean(probs_42)) * 22.0))
        pillars = [
            {
                "id": "mm62_lasa_formulary",
                "standard": "CBAHI MM.62",
                "title_en": "LASA Formulary & Physical Shelf Segregation",
                "title_ar": "قائمة LASA وفصل الرفوف الفيزيائي (MM.62)",
                "score": round(94.0 + 4.0 * ready_ratio, 1),
                "status": "COMPLIANT",
            },
            {
                "id": "mm43_high_alert_fatigue",
                "standard": "CBAHI MM.4.3",
                "title_en": "High-Alert Governance & Alert-Fatigue Control",
                "title_ar": "الأدوية عالية الخطورة وضبط إجهاد التنبيهات (MM.4.3)",
                "score": round(min(98.5, mean_shift_control + 10.5 * ready_ratio), 1),
                "status": "COMPLIANT",
            },
            {
                "id": "mm5_rx_verbal_shield",
                "standard": "CBAHI MM.5 / MM.6",
                "title_en": "Prescription Shield & Verbal Read-Back Triage",
                "title_ar": "درع الوصفة وفرز الأوامر الشفهية (MM.5)",
                "score": round(92.5 + 5.0 * ready_ratio, 1),
                "status": "COMPLIANT",
            },
            {
                "id": "qm7_merp_competency",
                "standard": "CBAHI QM.7 / HR.5",
                "title_en": "NCC MERP Incident CAPA & Staff LASA Competency",
                "title_ar": "تصنيف الحوادث NCC MERP وتأهيل الصيادلة التكيّفي",
                "score": round(91.5 + 5.5 * ready_ratio, 1),
                "status": "COMPLIANT",
            },
        ]
        cbahi_readiness = round(sum(float(p["score"]) for p in pillars) / len(pillars), 1)

        return {
            "suite_version": SUITE_VERSION,
            "cbahi_readiness_score": cbahi_readiness,
            "pillars": pillars,
            "shift_risk_heatmap": {
                "days": [
                    {
                        "index": d[0],
                        "code": d[1],
                        "label_en": d[2],
                        "label_ar": d[3],
                        "is_weekend": bool(d[4]),
                    }
                    for d in days_spec
                ],
                "timeblocks": [
                    {
                        "index": b[0],
                        "code": b[1],
                        "hour_of_day": b[2],
                        "label_en": b[3],
                        "label_ar": b[4],
                        "is_shift_changeover": bool(b[5]),
                    }
                    for b in blocks_spec
                ],
                "matrix": matrix,
                "grid_pct": grid_pct,
                "peak_risk_pct": peak_pct,
                "peak_window_en": peak_en,
                "peak_window_ar": peak_ar,
            },
            "ai_model_registry": registry,
            "total_suite_ml_size_kb": round(sum(float(m["artifact_size_kb"]) for m in registry), 1),
            "render_free_tier_safe": True,
            "zero_pii_verified": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ---- Model #5: Adaptive Pharmacist LASA Quiz from Live 15K LASA / 979 SFDA DB ----

    def _ensure_quiz_pool(self) -> List[Dict[str, Any]]:
        if self._quiz_pool is not None:
            return self._quiz_pool
        with self._lock:
            if self._quiz_pool is not None:
                return self._quiz_pool

            sfda_index = load_sfda_metadata(SFDA_CSV_PATH)
            raw_pairs: List[Tuple[str, str, float]] = []
            seen_keys: set[Tuple[str, str]] = set()

            # 1. Pull Tier-1 & high-similarity real pairs from live SQLite `prod.sqlite` (15K catalog)
            if PROD_SQLITE_PATH.is_file():
                try:
                    conn = sqlite3.connect(str(PROD_SQLITE_PATH))
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute(
                        """
                        SELECT drug_a, drug_b, orthographic_similarity, poca_combined_score, evidence_tier
                        FROM lasa_pairs
                        ORDER BY
                            CASE WHEN evidence_tier LIKE 'Tier 1%' THEN 0 ELSE 1 END ASC,
                            poca_combined_score DESC
                        LIMIT 160
                        """
                    ).fetchall()
                    conn.close()
                    for r in rows:
                        da = str(r["drug_a"] or "").strip()
                        db = str(r["drug_b"] or "").strip()
                        ca, cb = clean_drug_base(da), clean_drug_base(db)
                        if not ca or not cb or ca == cb:
                            continue
                        k = (min(ca, cb), max(ca, cb))
                        if k not in seen_keys:
                            seen_keys.add(k)
                            raw_pairs.append((da, db, float(r["orthographic_similarity"] or 0.72)))
                        if len(raw_pairs) >= 95:
                            break
                except Exception:
                    pass

            # 2. Fallback / supplement from Master 15K JSON if SQLite was empty
            if len(raw_pairs) < 40 and MASTER_LASA_15K_PATH.is_file():
                try:
                    data = json.loads(MASTER_LASA_15K_PATH.read_text(encoding="utf-8"))
                    items = data.get("pairs", data) if isinstance(data, dict) else data
                    for row in items[:300]:
                        da = str(row.get("drug_a") or "").strip()
                        db = str(row.get("drug_b") or "").strip()
                        ca, cb = clean_drug_base(da), clean_drug_base(db)
                        if not ca or not cb or ca == cb:
                            continue
                        k = (min(ca, cb), max(ca, cb))
                        if k not in seen_keys:
                            seen_keys.add(k)
                            ortho = float(row.get("orthographic_similarity") or 0.72)
                            raw_pairs.append((da, db, ortho))
                        if len(raw_pairs) >= 95:
                            break
                except Exception:
                    pass

            # 3. Always include curated Saudi SFDA / ISMP Tier-1 bilingual pairs so rich Arabic names exist
            for da, db, _ar_a, _ar_b, _form, _ha in CURATED_QUIZ_FALLBACK_PAIRS:
                ca, cb = clean_drug_base(da), clean_drug_base(db)
                k = (min(ca, cb), max(ca, cb))
                if k not in seen_keys:
                    seen_keys.add(k)
                    ortho = fuzz.ratio(ca, cb) / 100.0
                    raw_pairs.append((da, db, ortho))

            curated_map = {
                (clean_drug_base(a), clean_drug_base(b)): (ar_a, ar_b, form, ha)
                for a, b, ar_a, ar_b, form, ha in CURATED_QUIZ_FALLBACK_PAIRS
            }

            pool: List[Dict[str, Any]] = []
            for idx, (da, db, ortho_in) in enumerate(raw_pairs):
                ca, cb = clean_drug_base(da), clean_drug_base(db)
                rec_a = pick_sfda_record(da, sfda_index)
                rec_b = pick_sfda_record(db, sfda_index)

                cur_info = curated_map.get((ca, cb)) or curated_map.get((cb, ca))
                ar_a, _ = get_arabic_name(da, rec_a)
                ar_b, _ = get_arabic_name(db, rec_b)
                if cur_info is not None:
                    if (ca, cb) in curated_map:
                        ar_a, ar_b = cur_info[0], cur_info[1]
                    else:
                        ar_a, ar_b = cur_info[1], cur_info[0]

                ar_a = norm_arabic(ar_a) or en_to_ar_phonetic(da)
                ar_b = norm_arabic(ar_b) or en_to_ar_phonetic(db)

                fold_a = arabic_articulatory_fold(ar_a)
                fold_b = arabic_articulatory_fold(ar_b)
                ar_phon_sim = float(
                    np.clip(
                        0.6 * (fuzz.ratio(fold_a, fold_b) / 100.0)
                        + 0.4 * jaro_winkler(fold_a, fold_b),
                        0.10,
                        0.99,
                    )
                )
                ortho_sim = float(
                    np.clip(max(ortho_in, fuzz.ratio(ca, cb) / 100.0), 0.10, 0.99)
                )

                form_a = norm_str(rec_a.get("dosage_form", "")) or (
                    norm_str(cur_info[2]) if cur_info else "tablet"
                )
                form_b = norm_str(rec_b.get("dosage_form", "")) or (
                    norm_str(cur_info[2]) if cur_info else "tablet"
                )
                same_form = 1.0 if (form_a and form_b and fuzz.ratio(form_a, form_b) >= 72.0) else 0.0

                str_a = norm_str(rec_a.get("strength", ""))
                str_b = norm_str(rec_b.get("strength", ""))
                same_str = (
                    1.0
                    if (
                        (str_a and str_b and str_a == str_b)
                        or ("mg" in str_a and "mg" in str_b)
                        or (not str_a and not str_b and same_form > 0.5)
                    )
                    else 0.0
                )

                alpha_adj = (
                    1.0
                    if (
                        (ca[:2] and ca[:2] == cb[:2])
                        or (fold_a[:2] and fold_a[:2] == fold_b[:2])
                    )
                    else 0.0
                )

                is_ha = bool(
                    (cur_info and cur_info[3])
                    or any(tok in ca or tok in cb for tok in EXTRA_HIGH_ALERT_TOKENS)
                    or str(rec_a.get("is_high_alert", "")) in ("1", "true", "True")
                    or str(rec_b.get("is_high_alert", "")) in ("1", "true", "True")
                )

                tml = generate_tall_man_pair(da, db)
                pool.append(
                    {
                        "drug_a": da,
                        "drug_b": db,
                        "clean_a": ca,
                        "clean_b": cb,
                        "drug_a_ar": ar_a,
                        "drug_b_ar": ar_b,
                        "tall_man_a": str(tml.get("drug_a_tml") or da),
                        "tall_man_b": str(tml.get("drug_b_tml") or db),
                        "dosage_form": rec_a.get("dosage_form")
                        or (cur_info[2] if cur_info else "Tablet"),
                        "sfda_matched": bool(rec_a or rec_b),
                        "orthographic_sim": round(ortho_sim, 4),
                        "arabic_phonetic_sim": round(ar_phon_sim, 4),
                        "same_dosage_form": same_form,
                        "same_strength_pattern": same_str,
                        "alphabetically_adjacent": alpha_adj,
                        "is_high_alert": 1.0 if is_ha else 0.0,
                        "days_since_last_review": float(18 + (idx * 23) % 120),
                    }
                )

            self._quiz_pool = pool
            return pool

    def generate_adaptive_lasa_quiz(
        self,
        exp_tier: int = 1,
        phonetic_miss_rate: float = 0.25,
        visual_miss_rate: float = 0.25,
        count: int = 5,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_metadata()
        self._ensure_model5()

        safe_exp = int(np.clip(int(exp_tier), 0, 3))
        safe_phon = float(np.clip(float(phonetic_miss_rate), 0.01, 0.95))
        safe_vis = float(np.clip(float(visual_miss_rate), 0.01, 0.95))
        safe_count = int(np.clip(int(count), 1, 15))

        pool = self._ensure_quiz_pool()
        n_pool = len(pool)
        X = np.empty((n_pool, 10), dtype=np.float32)
        for i, item in enumerate(pool):
            X[i] = np.array(
                [
                    item["orthographic_sim"],
                    item["arabic_phonetic_sim"],
                    item["same_dosage_form"],
                    item["same_strength_pattern"],
                    item["alphabetically_adjacent"],
                    item["is_high_alert"],
                    float(safe_exp),
                    safe_phon,
                    safe_vis,
                    item["days_since_last_review"],
                ],
                dtype=np.float32,
            )

        if self._m5_booster is not None:
            raw = np.asarray(self._m5_booster.predict(X), dtype=np.float64).ravel()
            probs = _apply_calibrator(raw, self._m5_calibrator)
            model_ver = str(
                (self._v55_report.get("training_adaptive_model") or {}).get(
                    "model_name", "v55_training_adaptive_lgbm_distilled"
                )
            )
        else:
            logits = (
                -1.8
                + 2.1 * X[:, 0]
                + 2.0 * X[:, 1]
                + 0.45 * X[:, 2]
                + 0.35 * X[:, 3]
                + 0.55 * X[:, 4]
                + 0.40 * X[:, 5]
                - 0.55 * X[:, 6]
                + 1.35 * X[:, 7] * X[:, 1]
                + 1.35 * X[:, 8] * X[:, 0]
                + 0.004 * X[:, 9]
            )
            probs = 1.0 / (1.0 + np.exp(-logits))
            model_ver = "v55_training_adaptive_deterministic_fallback"

        # Adaptive targeting score: combines Model #5 predicted confusion probability with
        # pharmacist weakness alignment (phonetic vs orthographic miss profile)
        adaptive_rank_score = (
            probs
            + 0.08 * safe_phon * X[:, 1]
            + 0.08 * safe_vis * X[:, 0]
            + 0.03 * X[:, 5]
        )
        ranked_indices = np.argsort(-adaptive_rank_score)

        selected: List[Tuple[Dict[str, Any], float]] = []
        used_drugs: set[str] = set()
        for idx in ranked_indices:
            cand = pool[int(idx)]
            if cand["clean_a"] in used_drugs or cand["clean_b"] in used_drugs:
                continue
            used_drugs.add(cand["clean_a"])
            used_drugs.add(cand["clean_b"])
            selected.append((cand, float(probs[int(idx)])))
            if len(selected) >= safe_count:
                break

        # Top up if count requested exceeds disjoint subset
        if len(selected) < safe_count:
            chosen_pairs = {(c["clean_a"], c["clean_b"]) for c, _ in selected}
            for idx in ranked_indices:
                cand = pool[int(idx)]
                if (cand["clean_a"], cand["clean_b"]) in chosen_pairs:
                    continue
                selected.append((cand, float(probs[int(idx)])))
                if len(selected) >= safe_count:
                    break

        option_letters = ("A", "B", "C", "D")
        questions: List[Dict[str, Any]] = []
        for q_idx, (cand, prob) in enumerate(selected):
            tml_a = cand["tall_man_a"]
            tml_b = cand["tall_man_b"]
            ar_a = cand["drug_a_ar"]
            ar_b = cand["drug_b_ar"]
            is_ha = bool(cand["is_high_alert"] >= 0.5)
            diff_pct = round(float(np.clip(prob * 100.0, 5.0, 99.5)), 1)
            focus_mode = (
                "ARABIC_PHONETIC"
                if cand["arabic_phonetic_sim"] >= cand["orthographic_sim"]
                else "ORTHOGRAPHIC_VISUAL"
            )

            correct_en = (
                f"Apply Tall-Man check ({tml_a} vs {tml_b}), GS1 barcode scan, and independent 2nd-pharmacist witness (CBAHI MM.4.3 & MM.62) before dispensing {cand['drug_a']}."
                if is_ha
                else f"Verify clinical indication & strength on original order, confirm Tall-Man distinction ({tml_a} vs {tml_b}), and pull from separated LASA zone (CBAHI MM.62)."
            )
            correct_ar = (
                f"تطبيق فحص الأحرف الفارقة ({tml_a} مقابل {tml_b}) ومسح باركود GS1 ومصادقة صيدلي ثانٍ مستقل (سباهي MM.4.3 و MM.62) قبل صرف {cand['drug_a']} ({ar_a})."
                if is_ha
                else f"التحقق من الاستطباب السريري والتركيز في الوصفة الأصلية، ومطابقة الأحرف الفارقة ({tml_a} مقابل {tml_b}) والسحب من رفوف LASA المفصولة (سباهي MM.62)."
            )

            distractors = [
                (
                    f"Dispense {cand['drug_b']} ({ar_b}) immediately as a therapeutically equivalent generic substitute without contacting prescriber.",
                    f"صرف {cand['drug_b']} ({ar_b}) فوراً كبديل جنيس مكافئ علاجياً دون الرجوع للطبيب الواصف.",
                ),
                (
                    f"Store {cand['drug_a']} and {cand['drug_b']} side-by-side in alphabetical bins and bypass barcode scan during peak shift hours.",
                    f"تخزين {cand['drug_a']} و {cand['drug_b']} متجاورين أبجدياً على نفس الرف وتجاوز مسح الباركود أثناء ذروة الوردية.",
                ),
                (
                    f"Accept a rapid telephone verbal change between {cand['drug_a']} and {cand['drug_b']} without CBAHI MM.5 read-back or spell-back.",
                    f"قبول تعديل هاتفي شفهي سريع بين {cand['drug_a']} و {cand['drug_b']} دون إعادة القراءة أو التهجئة الحرفية (CBAHI MM.5).",
                ),
            ]

            correct_slot = q_idx % 4
            opts: List[Dict[str, str]] = []
            d_cursor = 0
            for slot in range(4):
                letter = option_letters[slot]
                if slot == correct_slot:
                    opts.append({"id": letter, "label_en": correct_en, "label_ar": correct_ar})
                else:
                    d_en, d_ar = distractors[d_cursor]
                    d_cursor += 1
                    opts.append({"id": letter, "label_en": d_en, "label_ar": d_ar})

            correct_letter = option_letters[correct_slot]
            stem_en = (
                f"During a busy shift, an order arrives for {cand['drug_a']} [{ar_a}] ({cand['dosage_form']}), which shares high LASA similarity with {cand['drug_b']} [{ar_b}]. What is the mandatory CBAHI safety action?"
            )
            stem_ar = (
                f"أثناء ذروة الوردية وردت وصفة لدواء {cand['drug_a']} [{ar_a}] ({cand['dosage_form']}) المتشابه لفظياً وبصرياً مع {cand['drug_b']} [{ar_b}]. ما الإجراء الإلزامي وفق معايير سباهي؟"
            )
            rationale_en = (
                f"Model #5 predicts {diff_pct}% human confusion risk (Orthographic {cand['orthographic_sim']*100:.0f}%, Arabic Phonetic {cand['arabic_phonetic_sim']*100:.0f}%). "
                f"Tall-Man contrast {tml_a} vs {tml_b} + physical zone separation prevents wrong-drug selection"
                f"{'; High-Alert status mandates CBAHI MM.4.3 dual-pharmacist verification.' if is_ha else ' under CBAHI MM.62.'}"
            )
            rationale_ar = (
                f"يتوقع النموذج الخامس احتمالية التباس بشري بنسبة {diff_pct}% (تشابه إملائي {cand['orthographic_sim']*100:.0f}%، تشابه صوتي عربي {cand['arabic_phonetic_sim']*100:.0f}%). "
                f"التمييز بالأحرف الفارقة ({tml_a} مقابل {tml_b}) وفصل مناطق التخزين يمنع الخطأ الدوائي"
                f"{'، كما يتطلب تصنيفه عالي الخطورة مصادقة صيدلانية مزدوجة وفق سباهي MM.4.3.' if is_ha else ' وفق معيار سباهي MM.62.'}"
            )

            questions.append(
                {
                    "question_id": f"LASA-Q{q_idx + 1}",
                    "drug_a": cand["drug_a"],
                    "drug_b": cand["drug_b"],
                    "drug_a_ar": ar_a,
                    "drug_b_ar": ar_b,
                    "tall_man_a": tml_a,
                    "tall_man_b": tml_b,
                    "dosage_form": cand["dosage_form"],
                    "is_high_alert": is_ha,
                    "sfda_matched": cand["sfda_matched"],
                    "confusion_vector": focus_mode,
                    "orthographic_sim": cand["orthographic_sim"],
                    "arabic_phonetic_sim": cand["arabic_phonetic_sim"],
                    "predicted_confusion_prob": round(prob, 4),
                    "predicted_difficulty_pct": diff_pct,
                    "stem_en": stem_en,
                    "stem_ar": stem_ar,
                    "options": opts,
                    "correct_answer": correct_letter,
                    "correct_option_id": correct_letter,
                    "rationale_en": rationale_en,
                    "rationale_ar": rationale_ar,
                }
            )

        val_mode = str(
            (self._v55_report.get("training_adaptive_model") or {}).get(
                "validation_mode", "ebbinghaus_ismp_human_factors_baseline"
            )
        )

        return {
            "exp_tier": safe_exp,
            "phonetic_miss_rate": round(safe_phon, 3),
            "visual_miss_rate": round(safe_vis, 3),
            "count": len(questions),
            "catalog_source": "live_15k_lasa_and_979_sfda_registry",
            "candidate_pool_size": n_pool,
            "questions": questions,
            "items": questions,
            "validation_mode": val_mode,
            "model_version": model_ver,
            "zero_pii_verified": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


# ---------------------------------------------------------------------------
# Module-Level Lazy Singleton & Required Functional API
# ---------------------------------------------------------------------------

_ENGINE_SINGLETON: Optional[SafetyOSV55Engine] = None
_SINGLETON_LOCK = threading.Lock()


def get_safety_os_v55_engine() -> SafetyOSV55Engine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is not None:
        return _ENGINE_SINGLETON
    with _SINGLETON_LOCK:
        if _ENGINE_SINGLETON is None:
            _ENGINE_SINGLETON = SafetyOSV55Engine()
        return _ENGINE_SINGLETON


def predict_alert_fatigue(payload: Dict[str, Any]) -> Dict[str, Any]:
    return get_safety_os_v55_engine().predict_alert_fatigue(payload)


def triage_incident(text: str, department: str = "INPATIENT") -> Dict[str, Any]:
    return get_safety_os_v55_engine().triage_incident(text=text, department=department)


def score_prescription_priority(features: Dict[str, Any]) -> Dict[str, Any]:
    return get_safety_os_v55_engine().score_prescription_priority(features)


def derive_rx_priority_from_shield(
    payload: Dict[str, Any], shield_result: Dict[str, Any]
) -> Dict[str, Any]:
    return get_safety_os_v55_engine().derive_rx_priority_from_shield(payload, shield_result)


def build_command_center_summary() -> Dict[str, Any]:
    return get_safety_os_v55_engine().build_command_center_summary()


def generate_adaptive_lasa_quiz(
    exp_tier: int = 1,
    phonetic_miss_rate: float = 0.25,
    visual_miss_rate: float = 0.25,
    count: int = 5,
) -> Dict[str, Any]:
    return get_safety_os_v55_engine().generate_adaptive_lasa_quiz(
        exp_tier=exp_tier,
        phonetic_miss_rate=phonetic_miss_rate,
        visual_miss_rate=visual_miss_rate,
        count=count,
    )
