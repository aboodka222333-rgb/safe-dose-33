"""FastAPI router for Workspace 6 — AI Shelf Segregation Optimizer & Bulk Shift Auditor."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from app.auth import get_request_db
from app.engine.pipeline import SafeDoseEngine
from app.services.operations_service import (
    generate_sample_shift,
    optimize_shelf_layout,
    run_bulk_audit,
)

router = APIRouter(prefix="/api/v1/operations", tags=["Operations"])


class ShelfOptimizeRequest(BaseModel):
    drugs: list[str] | None = Field(default=None, max_length=24)


class BulkAuditRequest(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list, max_length=100)


@router.post("/shelf/optimize")
async def post_shelf_optimize(payload: ShelfOptimizeRequest, request: Request):
    eng: SafeDoseEngine = request.app.state.engine
    return optimize_shelf_layout(eng, custom_drugs=payload.drugs)


@router.get("/bulk/sample-shift")
async def get_sample_shift(request: Request, count: int = Query(50, ge=10, le=100)):
    eng: SafeDoseEngine = request.app.state.engine
    return {"items": generate_sample_shift(eng, count=count)}


@router.post("/bulk/audit")
async def post_bulk_audit(payload: BulkAuditRequest, request: Request):
    eng: SafeDoseEngine = request.app.state.engine
    return run_bulk_audit(eng, payload.items, db_path=get_request_db(request))
