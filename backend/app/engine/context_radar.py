"""Layer 3 — Pharmaceutical Context Radar: Route, 10x Dose, Release Suffix, ISMP Abbreviations."""
from __future__ import annotations

import re
from typing import Any

from rapidfuzz.distance import Levenshtein

_EXTENDED_TOKENS = {"er", "xr", "sr", "cr", "la", "xl", "cd", "mr", "sa", "succinate"}
_IMMEDIATE_TOKENS = {"ir", "dr", "odt", "sl", "ec", "tartrate"}

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_DOSE_RE = re.compile(
    r"(?<![a-z0-9])(\d+(?:\.\d+)?|\.\d+)\s*(mcg|µg|μg|ug|mg|g|ml|l|units|unit|iu|u|meq|%)(?![a-z])",
    re.IGNORECASE,
)

# Unit normalization factors to base unit within compatible physical group.
_UNIT_GROUPS: dict[str, tuple[str, float]] = {
    "mcg": ("mass_mg", 0.001),
    "µg": ("mass_mg", 0.001),
    "μg": ("mass_mg", 0.001),
    "ug": ("mass_mg", 0.001),
    "mg": ("mass_mg", 1.0),
    "g": ("mass_mg", 1000.0),
    "ml": ("vol_ml", 1.0),
    "l": ("vol_ml", 1000.0),
    "u": ("units", 1.0),
    "unit": ("units", 1.0),
    "units": ("units", 1.0),
    "iu": ("iu", 1.0),
    "meq": ("meq", 1.0),
    "%": ("pct", 1.0),
}

# ISMP Do-Not-Use / Error-Prone Abbreviations specification.
_ISMP_PATTERNS: list[tuple[re.Pattern[str], str, str, str, str, str]] = [
    (
        re.compile(r"(?<=\d)\s*U\b|(?<=\d)\s*u\b"),
        "unit_u",
        "units",
        "Mistaken for '0' (zero), the number '4', or 'cc' — risking 10x overdose.",
        "قد يُقرأ كـ '0' أو '4' أو 'cc' مما قد يؤدي إلى جرعة مضاعفة 10 مرات.",
        "critical",
    ),
    (
        re.compile(r"\bIU\b"),
        "international_units_iu",
        "international units",
        "Mistaken for IV (intravenous) or the number 10.",
        "قد يُلتبس مع IV (وريدي) أو الرقم 10.",
        "critical",
    ),
    (
        re.compile(r"(?<![a-zA-Z])(?:ug|µg|μg)\b"),
        "microgram_ug",
        "mcg",
        "Mistaken for mg (milligrams) — risking 1,000-fold overdose.",
        "قد يُقرأ كـ mg (مليغرام) مما يسبب جرعة زائدة بمقدار 1000 ضعف.",
        "critical",
    ),
    (
        re.compile(r"\bQ\.?D\.?\b", re.IGNORECASE),
        "frequency_qd",
        "daily",
        "Period after Q or handwritten QD mistaken for QID (4x/day).",
        "قد يُقرأ كـ QID (4 مرات يومياً) بدلاً من مرة يومياً.",
        "warning",
    ),
    (
        re.compile(r"\bQ\.?O\.?D\.?\b", re.IGNORECASE),
        "frequency_qod",
        "every other day",
        "Mistaken for QD (daily) or QID (four times daily).",
        "قد يُلتبس مع QD (يومياً) أو QID (أربع مرات يومياً).",
        "warning",
    ),
    (
        re.compile(r"\b(?:MSO4|MgSO4)\b", re.IGNORECASE),
        "sulfate_abbrev",
        "morphine sulfate / magnesium sulfate",
        "Can be confused for one another — write full generic names.",
        "اختصار ملتبس بين كبريتات المورفين وكبريتات المغنيسيوم — يُكتب الاسم الكامل.",
        "critical",
    ),
    (
        re.compile(r"\b\d+\.0+\s*(?:mg|mcg|g|mL|ml|units|u|%)?\b", re.IGNORECASE),
        "trailing_zero",
        "remove trailing .0 (e.g., 5 mg)",
        "Trailing zero can be missed, causing a 10x overdose (e.g., 5.0 mg read as 50 mg).",
        "قد لا يُرى الفاصل العشري فيُقرأ 5.0 mg كـ 50 mg (جرعة 10 أضعاف).",
        "critical",
    ),
    (
        re.compile(r"(?<!\d)\.\d+\s*(?:mg|mcg|g|mL|ml|units|u|%)?", re.IGNORECASE),
        "leading_decimal",
        "add leading zero (e.g., 0.5 mg)",
        "Lack of leading zero causes .5 mg to be read as 5 mg (10x overdose).",
        "غياب الصفر قبل الفاصل العشري يؤدي لقراءة ‎.5 mg كـ 5 mg (جرعة 10 أضعاف).",
        "critical",
    ),
]


def extract_release_modifier(text: str) -> tuple[str, str | None, str | None]:
    """Return (base_stem, modifier_token, release_class) from a drug name."""
    tokens = [t for t in _TOKEN_SPLIT_RE.split((text or "").lower()) if t]
    modifier_tok: str | None = None
    release_cls: str | None = None
    stem_tokens: list[str] = []
    for tok in tokens:
        if tok in _EXTENDED_TOKENS and release_cls is None:
            modifier_tok = tok.upper()
            release_cls = "extended"
        elif tok in _IMMEDIATE_TOKENS and release_cls is None:
            modifier_tok = tok.upper()
            release_cls = "immediate"
        else:
            stem_tokens.append(tok)
    stem = " ".join(stem_tokens).strip()
    return stem, modifier_tok, release_cls


def detect_release_suffix_conflict(drug_a: str, drug_b: str) -> dict[str, Any]:
    stem_a, mod_a, cls_a = extract_release_modifier(drug_a)
    stem_b, mod_b, cls_b = extract_release_modifier(drug_b)
    if not stem_a or not stem_b:
        return {"conflict": False}
    stem_sim = float(Levenshtein.normalized_similarity(stem_a, stem_b))
    is_conflict = bool(
        stem_sim >= 0.72
        and cls_a is not None
        and cls_b is not None
        and cls_a != cls_b
    )
    if not is_conflict:
        return {"conflict": False, "mod_a": mod_a, "mod_b": mod_b, "stem_sim": round(stem_sim, 3)}
    return {
        "conflict": True,
        "mod_a": mod_a,
        "mod_b": mod_b,
        "class_a": cls_a,
        "class_b": cls_b,
        "stem": stem_a,
        "stem_sim": round(stem_sim, 3),
        "message_en": f"Release formulation conflict: {mod_a} ({cls_a}) vs {mod_b} ({cls_b}) on '{stem_a}'.",
        "message_ar": f"تعارض شكل التحرر الدوائي: {mod_a} مقابل {mod_b} لنفس المادة الفعالة ({stem_a}).",
    }


def _parse_dose(text: str) -> tuple[float, str, str, str] | None:
    if not text:
        return None
    m = _DOSE_RE.search(text)
    if not m:
        return None
    raw_val, raw_unit = m.group(1), m.group(2).lower()
    grp = _UNIT_GROUPS.get(raw_unit)
    if not grp:
        return None
    group_name, factor = grp
    val = float(raw_val)
    return (val * factor, group_name, raw_val, m.group(2))


def detect_ten_x_dose(dose_a: str, dose_b: str, drug_a: str = "", drug_b: str = "") -> dict[str, Any]:
    pa = _parse_dose(dose_a) or _parse_dose(drug_a)
    pb = _parse_dose(dose_b) or _parse_dose(drug_b)
    if not pa or not pb:
        return {"is_ten_x": False, "ratio": None}
    val_a, grp_a, raw_a, unit_a = pa
    val_b, grp_b, raw_b, unit_b = pb
    if grp_a != grp_b or val_a <= 0 or val_b <= 0:
        return {"is_ten_x": False, "ratio": None}
    ratio = max(val_a, val_b) / min(val_a, val_b)
    is_ten_x = (8.5 <= ratio <= 11.5) or (85.0 <= ratio <= 115.0)
    if not is_ten_x:
        return {"is_ten_x": False, "ratio": round(ratio, 2)}
    return {
        "is_ten_x": True,
        "ratio": round(ratio, 2),
        "dose_a": f"{raw_a} {unit_a}",
        "dose_b": f"{raw_b} {unit_b}",
        "message_en": f"Ten-fold dose discrepancy detected ({raw_a} {unit_a} vs {raw_b} {unit_b} — {ratio:.1f}x ratio).",
        "message_ar": f"تم رصد خطأ جرعة بعامل 10 أضعاف ({raw_a} {unit_a} مقابل {raw_b} {unit_b} — نسبة {ratio:.1f}x).",
    }


def scan_ismp_banned_abbreviations(*texts: str) -> list[dict[str, str]]:
    """Scan order fields and sig text for ISMP error-prone / banned abbreviations."""
    combined = " | ".join(t for t in texts if t and t.strip())
    if not combined:
        return []
    hits: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pattern, category, safe_rep, reason_en, reason_ar, severity in _ISMP_PATTERNS:
        for match in pattern.finditer(combined):
            token = match.group(0).strip()
            # Filter false-positive bare punctuation matches from naked decimal
            if not token:
                continue
            key = (category, token.lower())
            if key in seen:
                continue
            seen.add(key)
            hits.append(
                {
                    "token": token,
                    "category": category,
                    "safe_replacement": safe_rep,
                    "reason_en": reason_en,
                    "reason_ar": reason_ar,
                    "severity": severity,
                }
            )
    return hits


def compute_layer3(
    *,
    drug_a: str,
    drug_b: str,
    dose_a: str,
    dose_b: str,
    route: str,
    routes_a: list[str],
    routes_b: list[str],
    prescription_sig: str,
) -> dict[str, Any]:
    set_a = {r.strip().lower() for r in routes_a if r}
    set_b = {r.strip().lower() for r in routes_b if r}
    if route and route.strip():
        rt = route.strip().lower()
        route_match = 1.0 if ((not set_a or rt in set_a) and (not set_b or rt in set_b)) else 0.0
    elif set_a and set_b:
        route_match = 1.0 if (set_a & set_b) else 0.0
    else:
        route_match = 0.5

    ten_x = detect_ten_x_dose(dose_a, dose_b, drug_a, drug_b)
    rel_conflict = detect_release_suffix_conflict(drug_a, drug_b)
    banned = scan_ismp_banned_abbreviations(drug_a, drug_b, dose_a, dose_b, prescription_sig)

    score = 0.0
    score += 30.0 * route_match
    if ten_x.get("is_ten_x"):
        score += 45.0
    if rel_conflict.get("conflict"):
        score += 45.0
    if banned:
        score += min(30.0, 12.0 * len(banned))

    return {
        "route_match": round(route_match, 3),
        "ten_x_dose_risk": 1.0 if ten_x.get("is_ten_x") else 0.0,
        "ten_x_detail": ten_x if ten_x.get("is_ten_x") else None,
        "release_suffix_conflict": 1.0 if rel_conflict.get("conflict") else 0.0,
        "release_detail": rel_conflict if rel_conflict.get("conflict") else None,
        "banned_abbreviations": banned,
        "layer3_score": round(min(100.0, max(0.0, score)), 2),
    }
