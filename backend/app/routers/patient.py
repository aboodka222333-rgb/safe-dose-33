"""Protected Consumer Patient & Treatment Portal API with strict IDOR checks."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Request, Security, status
from pydantic import BaseModel, Field

from app.auth import AuthUser, get_current_user, get_request_db
from app.db.database import (
    delete_patient_medication,
    get_patient_medication,
    insert_patient_medication,
    list_patient_medications,
    update_patient_medication_action,
)
from app.db.demo_seed import load_demo_fixture
from app.engine.pipeline import SafeDoseEngine
from app.schemas import AnalyzeRequest

router = APIRouter(prefix="/api/patient", tags=["Patient & Treatment Portal"])


class PatientMedicationCreate(BaseModel):
    generic_name: str = Field(..., min_length=2, max_length=120)
    brand_name: str = Field(default="", max_length=120)
    dosage: str = Field(default="25 mg tablet", max_length=60)
    form: str = Field(default="tablet", pattern="^(tablet|capsule|syrup|injection|inhaler)$")
    schedule_slot: str = Field(default="morning", pattern="^(morning|noon|evening|bedtime)$")
    schedule_time: str = Field(default="08:00", max_length=10)
    purpose_en: str = Field(default="", max_length=300)
    purpose_ar: str = Field(default="", max_length=300)
    instructions_en: str = Field(default="", max_length=300)
    instructions_ar: str = Field(default="", max_length=300)
    refill_days_left: int = Field(default=30, ge=0, le=365)


class PatientMedicationAction(BaseModel):
    action: str = Field(..., pattern="^(take|untake|snooze)$")
    snooze_minutes: int = Field(default=15, ge=1, le=120)


def _compute_med_stats(meds: list[dict]) -> dict:
    total = len(meds)
    taken = sum(1 for m in meds if m["taken_today"])
    adherence_pct = round((taken / total) * 100.0, 1) if total > 0 else 0.0
    refill_alerts = [
        {"id": m["id"], "generic_name": m["generic_name"], "refill_days_left": m["refill_days_left"]}
        for m in meds
        if int(m["refill_days_left"]) <= 7
    ]
    lasa_watchlist = [
        {
            "id": m["id"],
            "generic_name": m["generic_name"],
            "tall_man_name": m["tall_man_name"],
            "partner": m["lasa_partner"],
            "risk_tier": m["lasa_risk_tier"],
            "warning_en": m["lasa_warning_en"],
            "warning_ar": m["lasa_warning_ar"],
        }
        for m in meds
        if m.get("lasa_partner")
    ]
    return {
        "total_medications": total,
        "taken_today": taken,
        "remaining_today": max(0, total - taken),
        "adherence_pct": adherence_pct,
        "refill_alerts": refill_alerts,
        "lasa_watchlist": lasa_watchlist,
    }


def _assert_owner(med: dict | None, user: AuthUser) -> dict:
    if med is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Medication not found.")
    if med["owner_user_id"] != user.sub:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own this medication record.",
        )
    return med


@router.get("/medications")
async def get_my_medications(
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["patient:read"]),
):
    db_path = get_request_db(request)
    meds = list_patient_medications(user.sub, db_path=db_path)
    return {
        "owner_id": user.sub,
        "is_demo": user.is_demo,
        "medications": meds,
        "stats": _compute_med_stats(meds),
    }


@router.post("/medications", status_code=status.HTTP_201_CREATED)
async def add_my_medication(
    payload: PatientMedicationCreate,
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["patient:write"]),
):
    db_path = get_request_db(request)
    engine: SafeDoseEngine = request.app.state.engine
    existing = list_patient_medications(user.sub, db_path=db_path)

    drug_meta = next(
        (d for d in engine.registry.search_drugs(payload.generic_name, limit=5)
         if d["name"].lower() == payload.generic_name.strip().lower()),
        None,
    )
    tall_man = (drug_meta or {}).get("tall_man") or payload.generic_name.strip()
    atc_code = (drug_meta or {}).get("atc")
    rxnorm_cui = (drug_meta or {}).get("rxcui")

    # Auto-detect LASA risk against every medication already in the patient's cabinet
    best_partner = None
    best_score = 0.0
    for m in existing:
        if m["generic_name"].lower() == payload.generic_name.strip().lower():
            continue
        res = engine.analyze(
            AnalyzeRequest(
                drug_a=payload.generic_name.strip(),
                drug_b=m["generic_name"],
                dose_a="",
                dose_b="",
                route="PO",
                source_module="dispense",
            ),
            db_path=db_path,
        )
        if res["final_score"] > best_score and res["final_score"] >= 55.0:
            best_score = float(res["final_score"])
            best_partner = m["generic_name"]

    risk_tier = 4
    warn_en = None
    warn_ar = None
    if best_partner:
        if best_score >= 82.0:
            risk_tier = 1
            warn_en = f"CRITICAL STOP: Looks or sounds very similar to {best_partner} in your schedule. Store separately."
            warn_ar = f"توقف حرج: يشبه دواء {best_partner} في جدولك اليومي. احتفظ بهما في مكانين منفصلين."
        else:
            risk_tier = 2
            warn_en = f"CAUTION: Name resembles {best_partner} in your schedule. Double-check the label before taking."
            warn_ar = f"تحذير: يشبه الاسم دواء {best_partner} في جدولك. تحقق من الملصق قبل التناول."

    med_id = f"med-{uuid.uuid4().hex[:12]}"
    created = insert_patient_medication(
        {
            "id": med_id,
            "owner_user_id": user.sub,
            "generic_name": payload.generic_name.strip(),
            "brand_name": payload.brand_name.strip() or payload.generic_name.strip(),
            "tall_man_name": tall_man,
            "dosage": payload.dosage.strip(),
            "form": payload.form,
            "schedule_slot": payload.schedule_slot,
            "schedule_time": payload.schedule_time.strip(),
            "purpose_en": payload.purpose_en.strip() or "Prescribed medication — confirm indication with your pharmacist.",
            "purpose_ar": payload.purpose_ar.strip() or "دواء موصوف — تأكد من سبب الاستخدام مع الصيدلي.",
            "instructions_en": payload.instructions_en.strip() or "Take as directed on your pharmacy label with water.",
            "instructions_ar": payload.instructions_ar.strip() or "تناوله حسب إرشادات ملصق الصيدلية مع الماء.",
            "lasa_partner": best_partner,
            "lasa_risk_tier": risk_tier,
            "lasa_warning_en": warn_en,
            "lasa_warning_ar": warn_ar,
            "manufacturer_change_alert": False,
            "refill_days_left": payload.refill_days_left,
            "taken_today": False,
            "atc_code": atc_code,
            "rxnorm_cui": rxnorm_cui,
            "cyp450_note": "Consult pharmacist monograph for CYP450 interaction screening.",
            "renal_note": "Verify renal dosing threshold with prescriber if eGFR < 60 mL/min.",
            "appearance_shape": "capsule" if payload.form == "capsule" else "tablet",
            "appearance_color": "#F8FAFC" if payload.form == "capsule" else "#F4F4F6",
            "appearance_secondary_color": "#2563EB" if payload.form == "capsule" else None,
        },
        db_path=db_path,
    )
    meds = list_patient_medications(user.sub, db_path=db_path)
    return {"medication": created, "stats": _compute_med_stats(meds)}


@router.get("/medications/{med_id}")
async def get_medication_detail(
    med_id: str,
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["patient:read"]),
):
    db_path = get_request_db(request)
    med = _assert_owner(get_patient_medication(med_id, db_path=db_path), user)
    return {"medication": med}


@router.patch("/medications/{med_id}/action")
async def update_medication_action(
    med_id: str,
    payload: PatientMedicationAction,
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["patient:write"]),
):
    db_path = get_request_db(request)
    _assert_owner(get_patient_medication(med_id, db_path=db_path), user)
    updated = update_patient_medication_action(
        med_id,
        action=payload.action,
        snooze_minutes=payload.snooze_minutes,
        db_path=db_path,
    )
    meds = list_patient_medications(user.sub, db_path=db_path)
    return {"medication": updated, "stats": _compute_med_stats(meds)}


@router.delete("/medications/{med_id}")
async def remove_medication(
    med_id: str,
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["patient:write"]),
):
    db_path = get_request_db(request)
    _assert_owner(get_patient_medication(med_id, db_path=db_path), user)
    delete_patient_medication(med_id, db_path=db_path)
    meds = list_patient_medications(user.sub, db_path=db_path)
    return {"deleted": med_id, "stats": _compute_med_stats(meds)}


@router.post("/medications/load-sample")
async def load_sample_treatment_plan(
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["patient:write"]),
):
    db_path = get_request_db(request)
    existing = list_patient_medications(user.sub, db_path=db_path)
    existing_names = {m["generic_name"].lower() for m in existing}
    fixture = load_demo_fixture()
    added = 0
    for template in fixture["patient_medications"]:
        if template["generic_name"].lower() in existing_names:
            continue
        med_copy = {
            **template,
            "id": f"med-{uuid.uuid4().hex[:12]}",
            "owner_user_id": user.sub,
        }
        insert_patient_medication(med_copy, db_path=db_path)
        added += 1
    meds = list_patient_medications(user.sub, db_path=db_path)
    return {"added": added, "medications": meds, "stats": _compute_med_stats(meds)}


@router.get("/caregiver-summary")
async def get_caregiver_summary(
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["patient:read"]),
):
    db_path = get_request_db(request)
    meds = list_patient_medications(user.sub, db_path=db_path)
    stats = _compute_med_stats(meds)
    return {
        "patient_name": user.name,
        "is_demo": user.is_demo,
        "taken_list": [
            {"id": m["id"], "generic_name": m["generic_name"], "dosage": m["dosage"], "time": m["schedule_time"]}
            for m in meds
            if m["taken_today"]
        ],
        "missed_or_pending_list": [
            {"id": m["id"], "generic_name": m["generic_name"], "dosage": m["dosage"], "slot": m["schedule_slot"], "time": m["schedule_time"]}
            for m in meds
            if not m["taken_today"]
        ],
        "stats": stats,
    }
