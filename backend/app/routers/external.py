"""External NIH RxNorm and openFDA lookup routes with caching and offline fallback."""
from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.auth import get_request_db
from app.schemas import ExternalOpenFDAResponse, ExternalRxNormResponse
from app.services.external_apis import lookup_openfda, lookup_rxnorm

router = APIRouter(prefix="/api/v1/external", tags=["External Clinical APIs"])


@router.get("/rxnorm", response_model=ExternalRxNormResponse)
async def get_rxnorm(request: Request, term: str = Query(..., min_length=1, max_length=120)):
    engine = request.app.state.engine
    db_path = get_request_db(request)
    return await lookup_rxnorm(term, registry=engine.registry, db_path=db_path)


@router.get("/openfda", response_model=ExternalOpenFDAResponse)
async def get_openfda(request: Request, drug: str = Query(..., min_length=1, max_length=120)):
    engine = request.app.state.engine
    db_path = get_request_db(request)
    return await lookup_openfda(drug, registry=engine.registry, db_path=db_path)
