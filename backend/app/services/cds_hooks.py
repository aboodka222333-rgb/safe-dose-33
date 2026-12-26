"""Workspace 4 — HL7 FHIR R4 & CDS Hooks 2.0/3.0 Sandbox Service."""
from __future__ import annotations

import re
import uuid
from typing import Any

from app.config import EVIDENCE_BADGE_V3
from app.db.database import get_telemetry_summary, insert_telemetry_decision
from app.engine.pipeline import SafeDoseEngine
from app.schemas import AnalyzeRequest

OVERRIDE_REASON_CODINGS = [
    {
        "code": "VERIFIED_PROTOCOL",
        "system": "http://safedose.clinical/override-reasons",
        "display": "Verified against oncology or clinical protocol",
    },
    {
        "code": "PRESCRIBER_CONFIRMED",
        "system": "http://safedose.clinical/override-reasons",
        "display": "Confirmed directly with prescriber",
    },
    {
        "code": "DUAL_PHARMACIST_CHECK",
        "system": "http://safedose.clinical/override-reasons",
        "display": "Independent double-check completed",
    },
    {
        "code": "PATIENT_CHRONIC_THERAPY",
        "system": "http://safedose.clinical/override-reasons",
        "display": "Verified chronic patient therapy",
    },
]

# In-memory index mapping card UUID -> audit metadata so /feedback persists exact drug context.
_CARD_REGISTRY: dict[str, dict[str, Any]] = {}


def _strip_markdown(text: str) -> str:
    """Guarantee ZERO raw Markdown syntax (** or #) inside CDS Hooks card strings."""
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", text or "")
    cleaned = re.sub(r"(?m)^#{1,6}\s*", "", cleaned)
    cleaned = cleaned.replace("**", "")
    return cleaned.strip()


def get_discovery_document() -> dict[str, Any]:
    return {
        "services": [
            {
                "id": "safedose-order-select",
                "hook": "order-select",
                "title": "Safe-Dose 3.0 LASA & Indication Check (Order Select)",
                "description": (
                    "Evaluates draft HL7 FHIR R4 MedicationRequest orders for LASA risk, "
                    "ICD-10 mismatch, release suffix conflicts, 10x dosing, and ISMP banned abbreviations."
                ),
                "prefetch": {
                    "patient": "Patient/{{context.patientId}}",
                    "medications": "MedicationRequest?patient={{context.patientId}}&status=active",
                },
            },
            {
                "id": "safedose-order-sign",
                "hook": "order-sign",
                "title": "Safe-Dose 3.0 Final Safety Gate (Order Sign)",
                "description": (
                    "Final pre-signature HL7 FHIR R4 clinical safety check with Hard Safety Overrides "
                    "and structured overrideReasons coding."
                ),
                "prefetch": {
                    "patient": "Patient/{{context.patientId}}",
                    "medications": "MedicationRequest?patient={{context.patientId}}&status=active",
                },
            },
        ]
    }


def _build_fhir_request(
    *,
    hook: str,
    patient_id: str,
    drug_a: str,
    drug_b: str,
    dose_a: str,
    dose_b: str,
    route: str,
    icd10_code: str,
    sig: str,
) -> dict[str, Any]:
    return {
        "hook": hook,
        "hookInstance": f"hi-{uuid.uuid4().hex[:12]}",
        "context": {
            "userId": "Practitioner/PH-2088",
            "patientId": patient_id,
            "draftOrders": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "draft-med-1",
                            "status": "draft",
                            "intent": "order",
                            "subject": {"reference": f"Patient/{patient_id}"},
                            "medicationCodeableConcept": {
                                "text": drug_a,
                                "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "display": drug_a}],
                            },
                            "reasonCode": [{"coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": icd10_code}]}]
                            if icd10_code
                            else [],
                            "dosageInstruction": [
                                {
                                    "text": sig,
                                    "route": {"text": route} if route else {},
                                    "doseAndRate": [{"doseQuantity": {"value": dose_a}}] if dose_a else [],
                                }
                            ],
                        }
                    }
                ],
            },
        },
        "prefetch": {
            "patient": {"resourceType": "Patient", "id": patient_id, "gender": "unknown"},
            "medications": {
                "resourceType": "Bundle",
                "type": "searchset",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "active-med-1",
                            "status": "active",
                            "intent": "order",
                            "medicationCodeableConcept": {"text": drug_b},
                            "dosageInstruction": [
                                {"doseAndRate": [{"doseQuantity": {"value": dose_b}}]}
                            ]
                            if dose_b
                            else [],
                        }
                    }
                ]
                if drug_b
                else [],
            },
        },
    }


def get_ehr_scenarios() -> list[dict[str, Any]]:
    return [
        {
            "id": "ehr-hydroxyzine-i10",
            "service_id": "safedose-order-select",
            "hook": "order-select",
            "dot_level": "critical",
            "title_en": "Hydroxyzine + I10 (Order Select)",
            "title_ar": "هيدروكسيزين + I10 (اختيار أمر)",
            "patient_id": "PAT-40219",
            "order": {
                "drug_a": "Hydroxyzine",
                "drug_b": "Hydralazine",
                "dose_a": "25mg",
                "dose_b": "25mg",
                "route": "PO",
                "icd10_code": "I10",
                "sig": "Take 25 mg orally twice daily for hypertension",
            },
        },
        {
            "id": "ehr-vincristine-c91",
            "service_id": "safedose-order-sign",
            "hook": "order-sign",
            "dot_level": "critical",
            "title_en": "Vincristine / Vinblastine (Order Sign)",
            "title_ar": "فينكريستين / فينبلاستين (توقيع أمر)",
            "patient_id": "PAT-ONC-88",
            "order": {
                "drug_a": "Vncristine (VCR)",
                "drug_b": "Vnblastine (VBL)",
                "dose_a": "1mg",
                "dose_b": "1mg",
                "route": "IV",
                "icd10_code": "C91.0",
                "sig": "Oncology IV infusion protocol — verify vinca alkaloid",
            },
        },
        {
            "id": "ehr-metoprolol-er-ir",
            "service_id": "safedose-order-select",
            "hook": "order-select",
            "dot_level": "critical",
            "title_en": "Metoprolol ER/IR + 10 U + QD",
            "title_ar": "ميتوبرولول ER/IR + 10 U + QD",
            "patient_id": "PAT-CV-115",
            "order": {
                "drug_a": "Metoprolol ER",
                "drug_b": "Metoprolol IR",
                "dose_a": "50mg",
                "dose_b": "50mg",
                "route": "PO",
                "icd10_code": "I10",
                "sig": "Give 50mg QD; concomitant insulin 10 U SC",
            },
        },
        {
            "id": "ehr-amoxicillin-safe",
            "service_id": "safedose-order-sign",
            "hook": "order-sign",
            "dot_level": "safe",
            "title_en": "Amoxicillin / Metformin (Safe Sign)",
            "title_ar": "أموكسيسيلين / ميتفورمين (توقيع آمن)",
            "patient_id": "PAT-OPD-902",
            "order": {
                "drug_a": "Amoxicillin",
                "drug_b": "Metformin",
                "dose_a": "500mg",
                "dose_b": "500mg",
                "route": "PO",
                "icd10_code": "J03",
                "sig": "Take 500 mg orally three times daily for 7 days",
            },
        },
    ]


def _extract_order_from_fhir(hook_request: dict[str, Any]) -> dict[str, str]:
    context = hook_request.get("context") or {}
    draft_entries = (context.get("draftOrders") or {}).get("entry") or []
    med_res: dict[str, Any] = {}
    if draft_entries:
        med_res = draft_entries[0].get("resource") or {}

    drug_a = (
        ((med_res.get("medicationCodeableConcept") or {}).get("text"))
        or ""
    )
    if not drug_a:
        codings = (med_res.get("medicationCodeableConcept") or {}).get("coding") or []
        if codings:
            drug_a = str(codings[0].get("display") or codings[0].get("code") or "")

    dose_a = ""
    route = ""
    sig = ""
    dosages = med_res.get("dosageInstruction") or []
    if dosages:
        d0 = dosages[0]
        sig = str(d0.get("text") or "")
        route = str((d0.get("route") or {}).get("text") or "")
        dar = d0.get("doseAndRate") or []
        if dar:
            dq = (dar[0].get("doseQuantity") or {}).get("value")
            if dq is not None:
                dose_a = str(dq)

    icd10 = ""
    reasons = med_res.get("reasonCode") or []
    if reasons:
        rc_coding = reasons[0].get("coding") or []
        if rc_coding:
            icd10 = str(rc_coding[0].get("code") or "")
        else:
            icd10 = str(reasons[0].get("text") or "")

    # Extract comparison / active medication from prefetch or second draft order
    drug_b = ""
    dose_b = ""
    if len(draft_entries) >= 2:
        res2 = draft_entries[1].get("resource") or {}
        drug_b = str((res2.get("medicationCodeableConcept") or {}).get("text") or "")
    if not drug_b:
        pref_entries = ((hook_request.get("prefetch") or {}).get("medications") or {}).get("entry") or []
        if pref_entries:
            p0 = pref_entries[0].get("resource") or {}
            drug_b = str((p0.get("medicationCodeableConcept") or {}).get("text") or "")
            p_dos = p0.get("dosageInstruction") or []
            if p_dos:
                pdar = p_dos[0].get("doseAndRate") or []
                if pdar:
                    pdq = (pdar[0].get("doseQuantity") or {}).get("value")
                    if pdq is not None:
                        dose_b = str(pdq)

    return {
        "drug_a": drug_a.strip() or "Prednisone",
        "drug_b": drug_b.strip(),
        "dose_a": dose_a.strip(),
        "dose_b": dose_b.strip(),
        "route": route.strip(),
        "icd10_code": icd10.strip(),
        "prescription_sig": sig.strip(),
    }


def evaluate_cds_hook(
    *,
    service_id: str,
    hook_request: dict[str, Any],
    engine: SafeDoseEngine,
    db_path=None,
) -> dict[str, Any]:
    extracted = _extract_order_from_fhir(hook_request)
    res = engine.analyze(
        AnalyzeRequest(
            drug_a=extracted["drug_a"],
            drug_b=extracted["drug_b"],
            dose_a=extracted["dose_a"],
            dose_b=extracted["dose_b"],
            route=extracted["route"],
            icd10_code=extracted["icd10_code"],
            prescription_sig=extracted["prescription_sig"],
            source_module="fhir",
        ),
        db_path=db_path,
    )

    tier = int(res["alert_tier"])
    indicator = "critical" if tier >= 3 else "warning" if tier == 2 else "info"
    card_uuid = str(uuid.uuid4())
    _CARD_REGISTRY[card_uuid] = {
        "audit_request_id": res["request_id"],
        "service_id": service_id,
        "drug_a": res["resolved_drug_a"],
        "drug_b": res["resolved_drug_b"],
        "alert_tier": tier,
    }

    raw_summary = (
        f"LASA Tier {tier} ({res['final_score']:.1f}%): "
        f"{res['tall_man_a']} vs {res['tall_man_b']}"
    )
    summary = _strip_markdown(raw_summary)[:140]
    detail = _strip_markdown(res["explanation_en"])

    suggestions: list[dict[str, Any]] = []
    if tier >= 2:
        suggestions.append(
            {
                "label": f"Hold dispensing & verify {res['tall_man_a']} vs {res['tall_man_b']}",
                "uuid": str(uuid.uuid4()),
                "isRecommended": True,
                "actions": [
                    {
                        "type": "update",
                        "description": _strip_markdown(res["counseling_en"]),
                    }
                ],
            }
        )
        if res["banned_abbreviations"]:
            suggestions.append(
                {
                    "label": "Replace ISMP banned abbreviations with full safe notation",
                    "uuid": str(uuid.uuid4()),
                    "isRecommended": True,
                    "actions": [
                        {
                            "type": "update",
                            "description": ", ".join(
                                f"{h['token']} -> {h['safe_replacement']}"
                                for h in res["banned_abbreviations"]
                            ),
                        }
                    ],
                }
            )

    card: dict[str, Any] = {
        "uuid": card_uuid,
        "summary": summary,
        "detail": detail,
        "indicator": indicator,
        "source": {
            "label": "Safe-Dose 3.0 CDSS",
            "url": "https://safedose.local/cdss",
            "topic": {
                "code": "lasa-medication-safety",
                "system": "http://safedose.clinical/topics",
                "display": "LASA Medication Safety",
            },
        },
        "selectionBehavior": "at-most-one",
        "suggestions": suggestions,
        "overrideReasons": OVERRIDE_REASON_CODINGS if tier >= 2 else [],
        "links": [
            {
                "label": "ISMP Tall Man Lettering Reference",
                "url": "https://www.ismp.org/recommendations/tall-man-letters-list",
                "type": "absolute",
            }
        ],
        "extension": {
            "request_id": res["request_id"],
            "service_id": service_id,
            "final_score": res["final_score"],
            "ml_probability": res["ml_probability"],
            "alert_tier": tier,
            "alert_label_en": res["alert_label_en"],
            "alert_label_ar": res["alert_label_ar"],
            "tall_man_a": res["tall_man_a"],
            "tall_man_b": res["tall_man_b"],
            "resolved_drug_a": res["resolved_drug_a"],
            "resolved_drug_b": res["resolved_drug_b"],
            "overrides": res["overrides"],
            "banned_abbreviations": res["banned_abbreviations"],
            "v1_gap_resolved": res["v1_gap_resolved"],
            "detail_ar": _strip_markdown(res["explanation_ar"]),
            "counseling_ar": _strip_markdown(res["counseling_ar"]),
            "counseling_en": _strip_markdown(res["counseling_en"]),
            "evidence_badge": EVIDENCE_BADGE_V3,
        },
    }

    return {"cards": [card]}


def record_cds_feedback(
    *,
    service_id: str,
    feedback_payload: dict[str, Any],
    db_path=None,
) -> dict[str, Any]:
    if service_id not in ("safedose-order-select", "safedose-order-sign"):
        raise ValueError(f"Unknown CDS Hooks service_id: {service_id!r}")

    items = feedback_payload.get("feedback") or []
    recorded = 0
    for item in items:
        card_uuid = str(item.get("card") or "")
        outcome = str(item.get("outcome") or "").lower()
        if outcome not in ("accepted", "overridden"):
            raise ValueError(f"Invalid feedback outcome: {outcome!r}")
        ovr = item.get("overrideReason") or {}
        reason_obj = ovr.get("reason") or {}
        reason_code = reason_obj.get("code")
        reason_text = ovr.get("userComment") or reason_obj.get("display")

        meta = _CARD_REGISTRY.get(card_uuid, {})
        insert_telemetry_decision(
            audit_request_id=meta.get("audit_request_id"),
            source_module="cds_hooks",
            service_id=service_id,
            card_uuid=card_uuid or None,
            drug_a=str(meta.get("drug_a") or item.get("drug_a") or "FHIR Order"),
            drug_b=str(meta.get("drug_b") or item.get("drug_b") or ""),
            alert_tier=int(meta.get("alert_tier") or 3),
            action=outcome,
            override_reason_code=str(reason_code) if reason_code else None,
            override_reason_text=str(reason_text) if reason_text else None,
            db_path=db_path,
        )
        recorded += 1

    return {
        "status": "recorded",
        "service_id": service_id,
        "recorded": recorded,
        "telemetry_summary": get_telemetry_summary(db_path=db_path),
    }


def build_sample_fhir_bundle(
    *,
    hook: str,
    patient_id: str,
    drug_a: str,
    drug_b: str,
    dose_a: str,
    dose_b: str,
    route: str,
    icd10_code: str,
    sig: str,
) -> dict[str, Any]:
    return _build_fhir_request(
        hook=hook,
        patient_id=patient_id,
        drug_a=drug_a,
        drug_b=drug_b,
        dose_a=dose_a,
        dose_b=dose_b,
        route=route,
        icd10_code=icd10_code,
        sig=sig,
    )
