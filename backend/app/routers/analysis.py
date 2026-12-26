"""Analysis, presets, drug autocomplete, and live telemetry routers."""
from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.auth import get_request_db
from app.db.database import get_telemetry_summary, insert_telemetry_decision
from app.engine.pipeline import PRESET_SCENARIOS, SafeDoseEngine
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    DrugSearchResult,
    PresetScenario,
    TelemetryDecisionRequest,
    TelemetryDecisionResponse,
    TelemetrySummary,
)

router = APIRouter(prefix="/api/v1", tags=["Clinical Analysis"])


def _get_engine(request: Request) -> SafeDoseEngine:
    return request.app.state.engine


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_order(payload: AnalyzeRequest, request: Request):
    engine = _get_engine(request)
    db_path = get_request_db(request)
    return engine.analyze(payload, db_path=db_path)


@router.get("/presets", response_model=list[PresetScenario])
async def list_presets():
    return PRESET_SCENARIOS


@router.get("/drugs", response_model=list[DrugSearchResult])
async def search_drugs(
    request: Request,
    q: str = Query(default="", max_length=80),
    limit: int = Query(default=15, ge=1, le=50),
):
    engine = _get_engine(request)
    return engine.registry.search_drugs(q, limit=limit)


@router.post("/telemetry/decision", response_model=TelemetryDecisionResponse)
async def record_decision(payload: TelemetryDecisionRequest, request: Request):
    db_path = get_request_db(request)
    row = insert_telemetry_decision(
        audit_request_id=payload.audit_request_id,
        source_module=payload.source_module,
        drug_a=payload.drug_a,
        drug_b=payload.drug_b,
        alert_tier=payload.alert_tier,
        action=payload.action,
        override_reason_code=payload.override_reason_code,
        override_reason_text=payload.override_reason_text,
        db_path=db_path,
    )
    summary = get_telemetry_summary(db_path=db_path)
    return {
        "decision_id": row["id"],
        "audit_request_id": row["audit_request_id"],
        "action": row["action"],
        "created_at": row["created_at"],
        "summary": summary,
    }


@router.get("/telemetry/summary", response_model=TelemetrySummary)
async def telemetry_summary(request: Request):
    db_path = get_request_db(request)
    return get_telemetry_summary(db_path=db_path)
