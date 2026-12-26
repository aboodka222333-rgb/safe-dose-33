"""FastAPI router for Workspace 5 — Cytoscape.js LASA Knowledge Graph."""
from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.engine.pipeline import SafeDoseEngine
from app.services.graph_service import build_knowledge_graph

router = APIRouter(prefix="/api/v1/graph", tags=["Knowledge Graph"])


@router.get("")
async def get_lasa_graph(
    request: Request,
    cluster: str = Query("all", max_length=40),
    q: str = Query("", max_length=80),
    high_alert_only: bool = Query(False),
):
    eng: SafeDoseEngine = request.app.state.engine
    return build_knowledge_graph(
        eng,
        cluster=cluster,
        query=q,
        high_alert_only=high_alert_only,
    )
