"""FastAPI router for Workspace 7 — OSCE Timed Academy."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.auth import get_request_db
from app.db.database import get_osce_summary, insert_osce_session, list_osce_sessions
from app.services.osce_service import get_osce_cases

router = APIRouter(prefix="/api/v1/osce", tags=["OSCE Academy"])


class OsceSessionCreate(BaseModel):
    user_label: str = Field(default="Pharmacy Trainee", max_length=120)
    difficulty: str = Field(default="tier_1", pattern="^tier_[123]$")
    score_pct: float = Field(ge=0.0, le=100.0)
    total_cases: int = Field(ge=1, le=50)
    correct_cases: int = Field(ge=0, le=50)
    elapsed_seconds: float = Field(ge=0.0, le=7200.0)
    category_scores: dict[str, float] = Field(default_factory=dict)


@router.get("/cases")
async def get_cases(difficulty: str = Query("tier_1", pattern="^tier_[123]$")):
    return get_osce_cases(difficulty=difficulty)


@router.get("/sessions")
async def get_sessions(request: Request, limit: int = Query(25, ge=1, le=100)):
    db_path = get_request_db(request)
    return {
        "summary": get_osce_summary(db_path),
        "sessions": list_osce_sessions(limit=limit, db_path=db_path),
    }


@router.post("/sessions")
async def create_session(payload: OsceSessionCreate, request: Request):
    if payload.correct_cases > payload.total_cases:
        raise HTTPException(status_code=400, detail="correct_cases cannot exceed total_cases")
    db_path = get_request_db(request)
    saved = insert_osce_session(
        user_label=payload.user_label,
        difficulty=payload.difficulty,
        score_pct=payload.score_pct,
        total_cases=payload.total_cases,
        correct_cases=payload.correct_cases,
        elapsed_seconds=payload.elapsed_seconds,
        category_scores=payload.category_scores,
        db_path=db_path,
    )
    return {
        "session": saved,
        "summary": get_osce_summary(db_path),
    }
