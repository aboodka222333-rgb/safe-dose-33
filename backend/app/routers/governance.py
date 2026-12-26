"""FastAPI router for Workspace 8 — Validation V1.0, Governance V3.0, Near-Miss & Settings."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.auth import get_request_db
from app.db.database import (
    get_near_miss_summary,
    get_settings,
    insert_near_miss,
    list_near_misses,
    update_settings,
)
from app.services.governance_service import get_governance_summary, get_v1_baseline_payload

router = APIRouter(prefix="/api/v1/governance", tags=["Validation & Governance"])


class NearMissCreate(BaseModel):
    ncc_merp_category: str = Field(pattern="^[A-Ia-i]$")
    drug_ordered: str = Field(min_length=1, max_length=120)
    drug_near_dispensed: str = Field(min_length=1, max_length=120)
    department: str = Field(default="Inpatient Pharmacy", max_length=120)
    contributing_factors: list[str] = Field(default_factory=list, max_length=10)
    corrective_action: str = Field(default="", max_length=500)
    reporter_role: str = Field(default="Pharmacist", max_length=80)
    is_anonymous: bool = True


class SettingsUpdate(BaseModel):
    shadow_mode: bool | None = None
    department_preset: str | None = Field(default=None, pattern="^(standard|icu|outpatient)$")


@router.get("/v1-baseline")
async def get_v1_baseline():
    return get_v1_baseline_payload()


@router.get("/summary")
async def get_summary(request: Request):
    return get_governance_summary(db_path=get_request_db(request))


@router.get("/near-miss")
async def get_near_miss_list(request: Request, limit: int = Query(50, ge=1, le=200)):
    db_path = get_request_db(request)
    return {
        "summary": get_near_miss_summary(db_path),
        "items": list_near_misses(limit=limit, db_path=db_path),
    }


@router.post("/near-miss")
async def post_near_miss(payload: NearMissCreate, request: Request):
    db_path = get_request_db(request)
    try:
        saved = insert_near_miss(
            ncc_merp_category=payload.ncc_merp_category,
            drug_ordered=payload.drug_ordered,
            drug_near_dispensed=payload.drug_near_dispensed,
            department=payload.department,
            contributing_factors=payload.contributing_factors,
            corrective_action=payload.corrective_action,
            reporter_role=payload.reporter_role,
            is_anonymous=payload.is_anonymous,
            db_path=db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "item": saved,
        "summary": get_near_miss_summary(db_path),
    }


@router.get("/settings")
async def get_governance_settings(request: Request):
    return get_settings(get_request_db(request))


@router.put("/settings")
async def put_governance_settings(payload: SettingsUpdate, request: Request):
    try:
        updated = update_settings(
            shadow_mode=payload.shadow_mode,
            department_preset=payload.department_preset,
            db_path=get_request_db(request),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return updated
