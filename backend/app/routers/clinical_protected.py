"""Scope-protected Clinical APIs enforcing strict RBAC (Patient JWT -> 403)."""
from __future__ import annotations

from fastapi import APIRouter, Query, Request, Security

from app.auth import AuthUser, get_current_user, get_request_db
from app.db.database import get_recent_audit_trail
from app.engine.pipeline import SafeDoseEngine
from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.services.governance_service import get_governance_summary

router = APIRouter(prefix="/api/clinical", tags=["Clinical RBAC API"])


@router.get("/summary")
async def clinical_summary(
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["clinical:read"]),
):
    db_path = get_request_db(request)
    summary = get_governance_summary(db_path=db_path)
    return {
        "role": user.role,
        "is_demo": user.is_demo,
        "db_isolated": db_path.name,
        "summary": summary,
    }


@router.post("/analyze", response_model=AnalyzeResponse)
async def clinical_analyze(
    payload: AnalyzeRequest,
    request: Request,
    user: AuthUser = Security(get_current_user, scopes=["clinical:write"]),
):
    engine: SafeDoseEngine = request.app.state.engine
    db_path = get_request_db(request)
    return engine.analyze(payload, db_path=db_path)


@router.get("/audit-trail")
async def clinical_audit_trail(
    request: Request,
    limit: int = Query(default=25, ge=1, le=200),
    user: AuthUser = Security(get_current_user, scopes=["clinical:read"]),
):
    db_path = get_request_db(request)
    return {
        "role": user.role,
        "is_demo": user.is_demo,
        "db_isolated": db_path.name,
        "items": get_recent_audit_trail(limit=limit, db_path=db_path),
    }
