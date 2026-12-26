"""HL7 FHIR R4 & CDS Hooks 2.0/3.0 endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.auth import get_request_db
from app.services.cds_hooks import (
    evaluate_cds_hook,
    get_discovery_document,
    get_ehr_scenarios,
    record_cds_feedback,
)

router = APIRouter(tags=["HL7 FHIR R4 & CDS Hooks"])


@router.get("/cds-services")
async def cds_discovery():
    return get_discovery_document()


@router.post("/cds-services/safedose-order-select")
async def cds_order_select(hook_request: dict[str, Any], request: Request):
    engine = request.app.state.engine
    db_path = get_request_db(request)
    return evaluate_cds_hook(
        service_id="safedose-order-select",
        hook_request=hook_request,
        engine=engine,
        db_path=db_path,
    )


@router.post("/cds-services/safedose-order-sign")
async def cds_order_sign(hook_request: dict[str, Any], request: Request):
    engine = request.app.state.engine
    db_path = get_request_db(request)
    return evaluate_cds_hook(
        service_id="safedose-order-sign",
        hook_request=hook_request,
        engine=engine,
        db_path=db_path,
    )


@router.post("/cds-services/{service_id}/feedback")
async def cds_feedback(service_id: str, feedback_payload: dict[str, Any], request: Request):
    db_path = get_request_db(request)
    try:
        return record_cds_feedback(
            service_id=service_id,
            feedback_payload=feedback_payload,
            db_path=db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/v1/ehr/scenarios")
async def ehr_scenarios():
    return get_ehr_scenarios()
