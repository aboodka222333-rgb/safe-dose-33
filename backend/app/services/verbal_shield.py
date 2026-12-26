"""Workspace 3 — Verbal Order ASR Shield, AR-EN Phonetic Confusion Matrix & WHO Read-Back/Spell-Back."""
from __future__ import annotations

import uuid
from typing import Any

from app.config import EVIDENCE_BADGE_V3
from app.db.database import get_settings, get_telemetry_summary, insert_audit_record, insert_telemetry_decision
from app.engine.phonetic import compute_layer2, detect_phonetic_confusions
from app.engine.pipeline import SafeDoseEngine
from app.schemas import AnalyzeRequest

ALL_CONFUSION_CLASSES = ["P↔B", "V↔F", "C↔K↔Q", "S↔Z", "PH↔F", "TH↔T"]

REQUIRED_CHECKLIST_IDS = {
    "read_back_full",
    "spell_back_tml",
    "verify_indication",
    "document_prescriber",
}

NATO_ALPHABET = {
    "A": "Alpha", "B": "Bravo", "C": "Charlie", "D": "Delta", "E": "Echo", "F": "Foxtrot",
    "G": "Golf", "H": "Hotel", "I": "India", "J": "Juliett", "K": "Kilo", "L": "Lima",
    "M": "Mike", "N": "November", "O": "Oscar", "P": "Papa", "Q": "Quebec", "R": "Romeo",
    "S": "Sierra", "T": "Tango", "U": "Uniform", "V": "Victor", "W": "Whiskey", "X": "X-ray",
    "Y": "Yankee", "Z": "Zulu",
}

VERBAL_SIMULATORS: list[dict[str, Any]] = [
    {
        "id": "icu-oncology-vf",
        "dot_level": "critical",
        "noise_level": "high",
        "speaker_accent": "ar_en",
        "title_en": "ICU Oncology Call (V↔F)",
        "title_ar": "مكالمة أورام العناية المركزة (V↔F)",
        "subtitle_en": "High phone static — Finblastine heard vs. Vincristine (C91.0)",
        "subtitle_ar": "ضوضاء هاتفية عالية — سُمع Finblastine مقابل Vincristine",
        "payload": {
            "transcript": "ICU urgent phone order: give Finblastine 1mg IV stat for C91.0 protocol",
            "heard_drug": "Finblastine",
            "candidate_drug": "Vincristine",
            "dose": "1mg",
            "route": "IV",
            "icd10_code": "C91.0",
            "noise_level": "high",
            "speaker_accent": "ar_en",
        },
    },
    {
        "id": "er-pb-abbrev",
        "dot_level": "warning",
        "noise_level": "moderate",
        "speaker_accent": "ar_en",
        "title_en": "ER Handoff (P↔B + Abbrev)",
        "title_ar": "تسليم الطوارئ (P↔B + اختصار)",
        "subtitle_en": "Arabic–English P↔B confusion: Banadol vs. Panadol + 5.0mg QD",
        "subtitle_ar": "التباس صوتي عربي–إنجليزي P↔B: بانادول + 5.0mg QD",
        "payload": {
            "transcript": "ER handoff static: start Banadol 500mg or Prednisone 5.0mg QD",
            "heard_drug": "Banadol",
            "candidate_drug": "Panadol",
            "dose": "5.0mg",
            "route": "PO",
            "icd10_code": "J45",
            "noise_level": "moderate",
            "speaker_accent": "ar_en",
        },
    },
    {
        "id": "ward-ckq-sz",
        "dot_level": "critical",
        "noise_level": "high",
        "speaker_accent": "ar_en",
        "title_en": "Ward Phone Order (C↔K↔Q / S↔Z)",
        "title_ar": "أمر هاتفي بالقسم (C↔K↔Q / S↔Z)",
        "subtitle_en": "Kelebrex vs. Celebrex & Zyrtec vs. Syrtec in noisy ward",
        "subtitle_ar": "التباس Kelebrex مقابل Celebrex و Zyrtec مقابل Syrtec",
        "payload": {
            "transcript": "Noisy ward order: give Kelebrex 200mg PO and check Syrtec versus Zyrtec 10mg",
            "heard_drug": "Kelebrex Syrtec",
            "candidate_drug": "Celebrex Zyrtec",
            "dose": "200mg",
            "route": "PO",
            "icd10_code": "M06",
            "noise_level": "high",
            "speaker_accent": "ar_en",
        },
    },
    {
        "id": "arabic-phf-tht",
        "dot_level": "warning",
        "noise_level": "moderate",
        "speaker_accent": "ar",
        "title_en": "Clinic Call (PH↔F / TH↔T)",
        "title_ar": "مكالمة العيادة (PH↔F / TH↔T)",
        "subtitle_en": "Phoslo / Foslo & Thiamine / Tiamine bilingual call",
        "subtitle_ar": "اتصال ثنائي اللغة: Phoslo/Foslo و Thiamine/Tiamine",
        "payload": {
            "transcript": "أمر هاتفي: صرف Phoslo (Foslo) أو Thiamine (Tiamine) 100mg وريدي",
            "heard_drug": "Phoslo Thiamine",
            "candidate_drug": "Foslo Tiamine",
            "dose": "100mg",
            "route": "IV",
            "icd10_code": "E51",
            "noise_level": "moderate",
            "speaker_accent": "ar",
        },
    },
]


def _build_spell_back_guide(tall_man: str) -> list[dict[str, Any]]:
    letters: list[dict[str, Any]] = []
    for ch in tall_man:
        if not ch.isalpha():
            continue
        up = ch.upper()
        letters.append(
            {
                "char": ch,
                "is_tall_man": ch.isupper(),
                "nato": NATO_ALPHABET.get(up, up),
            }
        )
    return letters[:20]


def analyze_verbal_order(
    *,
    transcript: str,
    heard_drug: str,
    candidate_drug: str,
    dose: str,
    route: str,
    icd10_code: str,
    noise_level: str,
    speaker_accent: str,
    engine: SafeDoseEngine,
    db_path=None,
) -> dict[str, Any]:
    heard = (heard_drug or "").strip() or (transcript.split()[0] if transcript.strip() else "Unknown")
    cand = (candidate_drug or "").strip()

    l2 = compute_layer2(heard, cand) if cand else compute_layer2(heard, heard)
    confusions = list(l2["confusions_detected"])

    # When comparing multi-token medication inputs (e.g. "Kelebrex Syrtec" vs "Celebrex Zyrtec"),
    # run phonetic confusion detection pairwise on aligned drug tokens ONLY — never against
    # unrelated filler words in the full verbal transcript.
    heard_tokens = heard.split()
    cand_tokens = cand.split()
    if len(heard_tokens) > 1 or len(cand_tokens) > 1:
        for h_tok, c_tok in zip(heard_tokens, cand_tokens):
            for c in detect_phonetic_confusions(h_tok, c_tok):
                if c not in confusions:
                    confusions.append(c)

    # Full 4-layer clinical risk evaluation (logs to SQLite audit_trail with source_module='verbal')
    analysis = engine.analyze(
        AnalyzeRequest(
            drug_a=heard,
            drug_b=cand,
            dose_a=dose,
            dose_b=dose,
            route=route,
            icd10_code=icd10_code,
            prescription_sig=transcript,
            source_module="verbal",
        ),
        db_path=db_path,
    )

    # Ensure Layer 2 confusions include our direct verbal phonetic scan
    merged_confusions = list(dict.fromkeys(confusions + analysis["phonetic_confusions"]))

    matrix = [
        {
            "pair": cls,
            "detected": cls in merged_confusions,
            "example_en": {
                "P↔B": "Panadol ↔ Banadol",
                "V↔F": "Vinblastine ↔ Finblastine",
                "C↔K↔Q": "Celebrex ↔ Kelebrex",
                "S↔Z": "Zyrtec ↔ Syrtec",
                "PH↔F": "Phoslo ↔ Foslo",
                "TH↔T": "Thiamine ↔ Tiamine",
            }[cls],
        }
        for cls in ALL_CONFUSION_CLASSES
    ]

    requires_readback = bool(
        analysis["alert_tier"] >= 2
        or len(merged_confusions) > 0
        or noise_level in ("moderate", "high")
    )

    checklist = [
        {
            "id": "read_back_full",
            "required": True,
            "label_en": f"Read back full order verbatim: {analysis['resolved_drug_a']} {dose or ''} {route or ''}".strip(),
            "label_ar": f"إعادة قراءة الأمر كاملاً: {analysis['resolved_drug_a']} {dose or ''} {route or ''}".strip(),
        },
        {
            "id": "spell_back_tml",
            "required": True,
            "label_en": f"Spell back Tall Man differential letters ({analysis['tall_man_a']} vs. {analysis['tall_man_b']}).",
            "label_ar": f"تهجئة الحروف المميِّزة حرفاً بحرف ({analysis['tall_man_a']} مقابل {analysis['tall_man_b']}).",
        },
        {
            "id": "verify_indication",
            "required": True,
            "label_en": f"Verify clinical indication matches ({icd10_code or 'patient diagnosis'}).",
            "label_ar": f"التحقق من تطابق الاستطباب السريري ({icd10_code or 'تشخيص المريض'}).",
        },
        {
            "id": "document_prescriber",
            "required": True,
            "label_en": "Document prescriber name, read-back confirmation, and timestamp in EHR.",
            "label_ar": "توثيق اسم الطبيب الواصف وتأكيد إعادة القراءة والوقت في السجل الطبي.",
        },
    ]

    return {
        "request_id": analysis["request_id"],
        "evidence_badge": EVIDENCE_BADGE_V3,
        "transcript": transcript,
        "heard_drug": heard,
        "resolved_drug_a": analysis["resolved_drug_a"],
        "resolved_drug_b": analysis["resolved_drug_b"],
        "tall_man_a": analysis["tall_man_a"],
        "tall_man_b": analysis["tall_man_b"],
        "noise_level": noise_level,
        "speaker_accent": speaker_accent,
        "final_score": analysis["final_score"],
        "alert_tier": analysis["alert_tier"],
        "alert_label_en": analysis["alert_label_en"],
        "alert_label_ar": analysis["alert_label_ar"],
        "risk_level": analysis["risk_level"],
        "phonetic_score": l2["layer2_score"],
        "metaphone_a": l2["metaphone_a"],
        "metaphone_b": l2["metaphone_b"],
        "ipa_a": l2["ipa_a"],
        "ipa_b": l2["ipa_b"],
        "confusions_detected": merged_confusions,
        "confusion_matrix": matrix,
        "banned_abbreviations": analysis["banned_abbreviations"],
        "overrides": analysis["overrides"],
        "spell_back_guide": _build_spell_back_guide(analysis["tall_man_a"]),
        "requires_readback": requires_readback,
        "checklist": checklist,
        "explanation_en": analysis["explanation_en"],
        "explanation_ar": analysis["explanation_ar"],
    }


def confirm_verbal_order(
    *,
    audit_request_id: str | None,
    drug_a: str,
    drug_b: str,
    alert_tier: int,
    action: str,
    checked_ids: list[str],
    requires_readback: bool,
    note: str,
    db_path=None,
) -> dict[str, Any]:
    if action not in ("cleared", "held"):
        raise ValueError(f"Invalid verbal action: {action!r}")

    checked_set = set(checked_ids)
    missing = sorted(REQUIRED_CHECKLIST_IDS - checked_set)
    if action == "cleared" and requires_readback and missing:
        raise ValueError(
            f"WHO Read-Back & Spell-Back checklist incomplete. Missing required items: {', '.join(missing)}"
        )

    settings = get_settings(db_path)
    telemetry_action = "accepted" if action == "held" or alert_tier <= 2 else "overridden"
    insert_telemetry_decision(
        audit_request_id=audit_request_id,
        source_module="dispense",
        drug_a=drug_a,
        drug_b=drug_b,
        alert_tier=alert_tier,
        action=telemetry_action,
        override_reason_code="WHO_READBACK_VERIFIED" if action == "cleared" else "HELD_FOR_PRESCRIBER",
        override_reason_text=note or ("All 4 WHO Read-Back & Spell-Back checks completed." if action == "cleared" else "Verbal order held pending prescriber confirmation."),
        db_path=db_path,
    )

    verif_id = f"vrb-{uuid.uuid4().hex[:10]}"
    insert_audit_record(
        request_id=verif_id,
        source_module="verbal",
        drug_a=drug_a,
        drug_b=drug_b,
        dose_a="",
        dose_b="",
        route="",
        icd10_code="",
        final_score=0.0 if action == "cleared" else 100.0,
        ml_probability=0.0,
        alert_tier=alert_tier,
        alert_label=f"VERBAL_{action.upper()}",
        overrides=[],
        banned_abbrevs=[],
        shadow_mode=bool(settings["shadow_mode"]),
        department_preset=str(settings["department_preset"]),
        db_path=db_path,
    )

    return {
        "verification_id": verif_id,
        "action": action,
        "checks_completed": len(REQUIRED_CHECKLIST_IDS & checked_set),
        "checks_total": len(REQUIRED_CHECKLIST_IDS),
        "telemetry_summary": get_telemetry_summary(db_path=db_path),
    }
