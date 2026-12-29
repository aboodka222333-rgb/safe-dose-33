"""FastAPI router for Safe-Dose 3.4 — 15,000-Pair LASA Search, Check, Smart Graph & Live Stats."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query, Request

from app.services.lasa_15k_service import (
    build_smart_lasa_graph,
    check_lasa_pair,
    get_lasa_stats,
    query_lasa_pairs,
    search_lasa_15k_drugs,
)

router = APIRouter(prefix="/api/lasa", tags=["LASA 15K Master Catalog"])


def _get_catalog_db(request: Request) -> Path:
    return Path(request.app.state.db_path)


@router.get("/pairs")
async def get_lasa_pairs_endpoint(
    request: Request,
    q: str = Query(default="", max_length=120),
    tier: str = Query(default="", max_length=80),
    category: str = Query(default="", max_length=60),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=50, ge=1),
):
    return query_lasa_pairs(
        _get_catalog_db(request),
        q=q,
        tier=tier,
        category=category,
        page=page,
        limit=min(limit, 100),
    )


@router.get("/check")
async def check_lasa_pair_endpoint(
    request: Request,
    drug_a: str = Query(default="", max_length=140),
    drug_b: str = Query(default="", max_length=140),
):
    return check_lasa_pair(
        _get_catalog_db(request),
        drug_a=drug_a,
        drug_b=drug_b,
    )


@router.get("/graph")
async def get_smart_lasa_graph_endpoint(
    request: Request,
    drug: str = Query(default="", max_length=140),
    tier: str = Query(default="", max_length=80),
    limit: int = Query(default=100, ge=1),
):
    return build_smart_lasa_graph(
        _get_catalog_db(request),
        drug=drug,
        tier=tier,
        limit=min(limit, 200),
    )


@router.get("/stats")
async def get_lasa_stats_endpoint(request: Request):
    return get_lasa_stats(_get_catalog_db(request))


@router.get("/drugs")
async def search_lasa_drugs_endpoint(
    request: Request,
    q: str = Query(default="", max_length=120),
    limit: int = Query(default=15, ge=1),
):
    return {
        "items": search_lasa_15k_drugs(
            _get_catalog_db(request),
            q=q,
            limit=min(limit, 50),
        )
    }
