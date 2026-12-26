"""Real GS1 ECC 200 2D DataMatrix parser and SFDA RSD package verifier."""
from __future__ import annotations

import calendar
import re
import uuid
from datetime import date
from typing import Any

from app.config import EVIDENCE_BADGE_V3
from app.db.database import get_settings, insert_audit_record
from app.engine.gs1_util import validate_gtin14
from app.engine.pipeline import SafeDoseEngine
from app.schemas import AnalyzeRequest

_GS = "\x1d"
_SYMBOLOGY_PREFIXES = ("]d2", "]C1", "]e0", "]Q3", "]d1")

# Simulated SFDA RSD Recall Registry (explicitly tagged as Sandbox Recall List).
RECALLED_LOTS: dict[str, dict[str, str]] = {
    "SFDA-REC-2026-09": {
        "class": "Class I",
        "authority": "SFDA RSD Sandbox",
        "reason_en": "Confirmed packaging label mix-up between extended-release (ER) and immediate-release (IR) lots.",
        "reason_ar": "تأكيد اختلاط ملصقات العبوات بين تشغيلات التحرر الممتد (ER) والفوري (IR).",
    },
    "LOT-REC-8842": {
        "class": "Class II",
        "authority": "SFDA RSD Sandbox",
        "reason_en": "Sub-potent active pharmaceutical ingredient assay detected during stability testing.",
        "reason_ar": "تم رصد انخفاض تركيز المادة الفعالة أثناء اختبارات الثباتية.",
    },
}

# Four built-in test samples using REAL Mod-10 verified GTIN-14 identifiers from lasa_registry.json.
GS1_PRESETS: list[dict[str, Any]] = [
    {
        "id": "valid",
        "dot_level": "safe",
        "title_en": "Valid Package",
        "title_ar": "عبوة مطابقة وسليمة",
        "subtitle_en": "Prednisone 5mg — Valid Mod-10, registered, unexpired, clean lot",
        "subtitle_ar": "بريدنيزون 5mg — تحقق Mod-10 سليم، مسجّلة، صالحة، غير مسحوبة",
        "expected_drug": "Prednisone",
        "raw_barcode": "(01)06281000000014(21)RSD90112045(17)281031(10)LOT-PRD-2026A",
    },
    {
        "id": "lasa_mismatch",
        "dot_level": "critical",
        "title_en": "LASA Mismatch",
        "title_ar": "تطابق خاطئ LASA",
        "subtitle_en": "Scanned Vinblastine vs. Prescribed Vincristine (High-Alert Oncology)",
        "subtitle_ar": "تم مسح فينبلاستين مقابل وصفة فينكريستين (أورام عالي الخطورة)",
        "expected_drug": "Vincristine",
        "raw_barcode": "(01)06281001000020(21)ONC4410291(17)280815(10)LOT-VBL-8841",
    },
    {
        "id": "expired",
        "dot_level": "critical",
        "title_en": "Expired Batch",
        "title_ar": "تشغيلة منتهية الصلاحية",
        "subtitle_en": "Hydralazine 25mg — Expiry 2024-05-31 (past shelf life)",
        "subtitle_ar": "هيدرالازين 25mg — انتهت صلاحيتها في 2024-05-31",
        "expected_drug": "Hydralazine",
        "raw_barcode": "(01)06281000000038(21)CV33019822(17)240531(10)LOT-HYD-2022X",
    },
    {
        "id": "recalled",
        "dot_level": "critical",
        "title_en": "Recalled Lot",
        "title_ar": "تشغيلة مسحوبة SFDA",
        "subtitle_en": "Metoprolol ER 50mg — Lot SFDA-REC-2026-09 (Class I Recall)",
        "subtitle_ar": "ميتوبرولول ER 50mg — تشغيلة SFDA-REC-2026-09 (سحب الفئة الأولى)",
        "expected_drug": "Metoprolol ER",
        "raw_barcode": "(01)06281000000045(21)RSD7740118(17)280720(10)SFDA-REC-2026-09",
    },
]

_PAREN_AI_RE = re.compile(r"\((\d{2})\)([^()]+)")


def _parse_gs1_expiry(yymmdd: str) -> tuple[str | None, bool]:
    """Parse GS1 AI (17) YYMMDD into ISO YYYY-MM-DD and whether it is expired."""
    s = (yymmdd or "").strip()
    if len(s) != 6 or not s.isdigit():
        return (None, False)
    yy = int(s[0:2])
    mm = int(s[2:4])
    dd = int(s[4:6])
    year = 2000 + yy if yy < 80 else 1900 + yy
    if not (1 <= mm <= 12):
        return (None, False)
    last_day = calendar.monthrange(year, mm)[1]
    if dd == 0:
        day = last_day
    elif 1 <= dd <= last_day:
        day = dd
    else:
        return (None, False)
    exp = date(year, mm, day)
    return (exp.isoformat(), exp < date.today())


def parse_gs1_datamatrix(raw: str) -> dict[str, Any]:
    """Parse a GS1 ECC 200 DataMatrix string in either parenthesized or FNC1 (GS \\x1d) format."""
    cleaned = (raw or "").strip().replace("<GS>", _GS).replace("[GS]", _GS)
    symbology = None
    for pref in _SYMBOLOGY_PREFIXES:
        if cleaned.startswith(pref):
            symbology = pref
            cleaned = cleaned[len(pref):]
            break

    ais: dict[str, str] = {}
    parse_mode = "unknown"

    if "(" in cleaned and ")" in cleaned:
        parse_mode = "parenthesized_hri"
        for m in _PAREN_AI_RE.finditer(cleaned):
            ai_code, ai_val = m.group(1), m.group(2).strip().strip(_GS)
            ais[ai_code] = ai_val
    else:
        parse_mode = "fnc1_raw"
        idx = 0
        n = len(cleaned)
        while idx < n:
            if cleaned[idx] == _GS:
                idx += 1
                continue
            code = cleaned[idx : idx + 2]
            if code == "01" and idx + 16 <= n:
                ais["01"] = cleaned[idx + 2 : idx + 16]
                idx += 16
            elif code == "17" and idx + 8 <= n:
                ais["17"] = cleaned[idx + 2 : idx + 8]
                idx += 8
            elif code in ("10", "21"):
                idx += 2
                end = cleaned.find(_GS, idx)
                if end == -1:
                    end = min(n, idx + 20)
                val = cleaned[idx:end].strip()
                ais[code] = val[:20]
                idx = end + 1 if end < n and cleaned[end] == _GS else end
            else:
                # Skip unknown char to avoid infinite loop
                idx += 1

    gtin14 = ais.get("01", "")
    serial = ais.get("21", "")
    expiry_raw = ais.get("17", "")
    batch_lot = ais.get("10", "")

    mod10_ok = validate_gtin14(gtin14) if gtin14 else False
    expiry_iso, is_expired = _parse_gs1_expiry(expiry_raw)

    return {
        "raw_input": raw,
        "symbology": symbology or "]d2 (GS1 ECC 200)",
        "parse_mode": parse_mode,
        "gtin14": gtin14,
        "gtin_mod10_valid": mod10_ok,
        "serial": serial,
        "expiry_raw": expiry_raw,
        "expiry_iso": expiry_iso,
        "is_expired": is_expired,
        "batch_lot": batch_lot,
        "ais_found": sorted(ais.keys()),
    }


def _build_gtin_index(engine: SafeDoseEngine) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for p in engine.registry.pairs:
        idx[p["gtin_a"]] = {
            "drug_name": p["drug_a"],
            "tall_man": p["tall_man_a"],
            "atc": p["atc_a"],
            "high_alert": bool(p.get("high_alert", False)),
            "ncc_merp_level": p.get("ncc_merp_level", "Category D"),
            "partner_name": p["drug_b"],
            "partner_tall_man": p["tall_man_b"],
            "routes": p.get("routes_a", []),
            "strengths": p.get("strengths_a", []),
            "storage_group": p.get("storage_group", ""),
        }
        idx[p["gtin_b"]] = {
            "drug_name": p["drug_b"],
            "tall_man": p["tall_man_b"],
            "atc": p["atc_b"],
            "high_alert": bool(p.get("high_alert", False)),
            "ncc_merp_level": p.get("ncc_merp_level", "Category D"),
            "partner_name": p["drug_a"],
            "partner_tall_man": p["tall_man_a"],
            "routes": p.get("routes_b", []),
            "strengths": p.get("strengths_b", []),
            "storage_group": p.get("storage_group", ""),
        }
    return idx


def verify_gs1_package(
    *,
    raw_barcode: str,
    expected_drug: str,
    engine: SafeDoseEngine,
    db_path=None,
) -> dict[str, Any]:
    parsed = parse_gs1_datamatrix(raw_barcode)
    gtin_index = _build_gtin_index(engine)
    gtin14 = parsed["gtin14"]
    lot = parsed["batch_lot"]
    expected_clean = (expected_drug or "").strip()

    matched_drug = gtin_index.get(gtin14) if parsed["gtin_mod10_valid"] else None
    recall_info = RECALLED_LOTS.get(lot.upper()) if lot else None

    lasa_analysis: dict[str, Any] | None = None
    is_lasa_mismatch = False
    tall_man_expected = ""
    tall_man_scanned = matched_drug["tall_man"] if matched_drug else ""

    if matched_drug and expected_clean:
        resolved_exp = engine.registry.resolve_canonical_name(expected_clean)
        if resolved_exp.lower() != matched_drug["drug_name"].lower():
            is_lasa_mismatch = True
            lasa_analysis = engine.analyze(
                AnalyzeRequest(
                    drug_a=resolved_exp,
                    drug_b=matched_drug["drug_name"],
                    source_module="visual",
                ),
                db_path=db_path,
            )
            tall_man_expected = lasa_analysis["tall_man_a"]
            tall_man_scanned = lasa_analysis["tall_man_b"]
        else:
            tall_man_expected = matched_drug["tall_man"]

    # Strict clinical verdict precedence (NEVER return VALID on any safety failure).
    if not parsed["gtin_mod10_valid"]:
        verdict = "INVALID_MOD10"
        alert_tier = 4
        risk_level = "critical"
        risk_score = 98.0
        title_en = "INVALID GS1 MOD-10 CHECK DIGIT"
        title_ar = "فشل رقم التحقق GS1 Mod-10"
        detail_en = f"GTIN-14 '{gtin14 or 'missing'}' failed the GS1 Mod-10 check-digit audit. Quarantine package and verify manually."
        detail_ar = f"فشل المعرّف '{gtin14 or 'مفقود'}' في فحص GS1 Mod-10. اعزل العبوة وتحقق منها يدوياً."
    elif matched_drug is None:
        verdict = "UNREGISTERED_GTIN"
        alert_tier = 3
        risk_level = "critical"
        risk_score = 82.0
        title_en = "UNREGISTERED GTIN-14"
        title_ar = "رمز GTIN-14 غير مسجّل"
        detail_en = f"GTIN-14 {gtin14} passed Mod-10 syntax but is not registered in the Safe-Dose 158-pair SFDA/RSD sandbox registry."
        detail_ar = f"اجتاز الرمز {gtin14} فحص الصيغة لكنه غير مسجّل في قاعدة SFDA/RSD المرجعية."
    elif recall_info is not None:
        verdict = "RECALLED"
        alert_tier = 4
        risk_level = "critical"
        risk_score = 99.0
        title_en = f"SFDA RSD RECALLED LOT ({recall_info['class']})"
        title_ar = f"تشغيلة مسحوبة من SFDA RSD ({recall_info['class']})"
        detail_en = f"Batch/Lot {lot} for {matched_drug['drug_name']} is actively recalled: {recall_info['reason_en']}"
        detail_ar = f"التشغيلة {lot} لدواء {matched_drug['drug_name']} مسحوبة حالياً: {recall_info['reason_ar']}"
    elif parsed["is_expired"]:
        verdict = "EXPIRED"
        alert_tier = 4
        risk_level = "critical"
        risk_score = 96.0
        title_en = "EXPIRED MEDICATION BATCH"
        title_ar = "تشغيلة دوائية منتهية الصلاحية"
        detail_en = f"{matched_drug['drug_name']} (Lot {lot}) expired on {parsed['expiry_iso']}. Do NOT dispense."
        detail_ar = f"انتهت صلاحية {matched_drug['drug_name']} (التشغيلة {lot}) بتاريخ {parsed['expiry_iso']}. يُمنع الصرف."
    elif is_lasa_mismatch:
        verdict = "LASA_MISMATCH"
        alert_tier = 4
        risk_level = "critical"
        risk_score = max(95.0, float(lasa_analysis["final_score"]) if lasa_analysis else 95.0)
        title_en = "CRITICAL LASA PACKAGE MISMATCH"
        title_ar = "تعارض حرج بين العبوة والوصفة (LASA)"
        detail_en = (
            f"Scanned package is {tall_man_scanned} ({matched_drug['atc']}), NOT prescribed {tall_man_expected}. "
            "Hold dispensing immediately and re-pick from segregated shelf."
        )
        detail_ar = (
            f"العبوة الممسوحة هي {tall_man_scanned} ({matched_drug['atc']}) وليست الدواء الموصوف {tall_man_expected}. "
            "أوقف الصرف فوراً وأعد السحب من الرف المفصول."
        )
    else:
        verdict = "VALID"
        alert_tier = 1
        risk_level = "safe"
        risk_score = 5.0
        title_en = "VERIFIED SAFE PACKAGE"
        title_ar = "عبوة موثّقة وآمنة للصرف"
        detail_en = (
            f"{matched_drug['drug_name']} ({matched_drug['atc']}) passed GS1 Mod-10 verification, "
            f"registry match, expiry check ({parsed['expiry_iso'] or 'N/A'}), and SFDA RSD recall screen."
        )
        detail_ar = (
            f"اجتازت عبوة {matched_drug['drug_name']} ({matched_drug['atc']}) التحقق GS1 Mod-10 ومطابقة السجل "
            f"والصلاحية ({parsed['expiry_iso'] or '—'}) وفحص السحوبات SFDA RSD."
        )

    settings = get_settings(db_path)
    request_id = f"gs1-{uuid.uuid4().hex[:10]}"
    if lasa_analysis is None:
        insert_audit_record(
            request_id=request_id,
            source_module="visual",
            drug_a=expected_clean or (matched_drug["drug_name"] if matched_drug else gtin14 or "UNKNOWN"),
            drug_b=matched_drug["drug_name"] if matched_drug else f"UNREG:{gtin14}",
            dose_a="",
            dose_b="",
            route="",
            icd10_code="",
            final_score=risk_score,
            ml_probability=risk_score,
            alert_tier=alert_tier,
            alert_label=title_en,
            overrides=[{"override_id": f"GS1_{verdict}", "label_en": title_en, "label_ar": title_ar}] if alert_tier >= 3 else [],
            banned_abbrevs=[],
            shadow_mode=bool(settings["shadow_mode"]),
            department_preset=str(settings["department_preset"]),
            db_path=db_path,
        )

    return {
        "request_id": request_id,
        "evidence_badge": EVIDENCE_BADGE_V3,
        "verdict": verdict,
        "alert_tier": alert_tier,
        "risk_level": risk_level,
        "risk_score": round(risk_score, 1),
        "title_en": title_en,
        "title_ar": title_ar,
        "detail_en": detail_en,
        "detail_ar": detail_ar,
        "parsed": parsed,
        "matched_drug": matched_drug,
        "expected_drug": expected_clean,
        "tall_man_expected": tall_man_expected,
        "tall_man_scanned": tall_man_scanned,
        "recall_info": recall_info,
        "is_recalled": recall_info is not None,
        "is_expired": bool(parsed["is_expired"]),
        "is_lasa_mismatch": is_lasa_mismatch,
        "lasa_score": lasa_analysis["final_score"] if lasa_analysis else None,
        "sfda_sandbox_note": "SFDA RSD Sandbox Mode — local 158-pair GS1 Mod-10 registry & simulated recalls.",
    }
