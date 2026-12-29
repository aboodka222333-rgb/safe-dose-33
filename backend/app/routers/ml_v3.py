"""FastAPI V3.4 Distilled LightGBM ML Inference, CBAHI MM.62 Audit & Validation Metrics Router."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel, Field

from app.config import BACKEND_DIR

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.ml_engine import get_ml_engine  # noqa: E402

router = APIRouter(prefix="/api/v3", tags=["Safe-Dose V3.4 Distilled ML Engine"])


class PredictPairV3Request(BaseModel):
    drug_a: str = Field(default="", max_length=160, description="Prescribed medication name (EN or AR)")
    drug_b: str = Field(default="", max_length=160, description="Candidate medication name (EN or AR)")
    drug_a_ar: str = Field(default="", max_length=160, description="Optional Arabic medication A name")
    drug_b_ar: str = Field(default="", max_length=160, description="Optional Arabic medication B name")


class CbahiMm62AuditRequest(BaseModel):
    drug_list: Optional[List[Union[str, Dict[str, Any]]]] = Field(
        default=None,
        max_length=500,
        description="Formulary medication list (up to 500 items)",
    )
    drugs: Optional[List[Union[str, Dict[str, Any]]]] = Field(
        default=None,
        max_length=500,
        description="Alias for drug_list",
    )


@router.post("/predict-pair")
async def post_predict_pair_v3(payload: PredictPairV3Request) -> Dict[str, Any]:
    engine = get_ml_engine()
    try:
        return engine.predict_pair(
            drug_a=payload.drug_a,
            drug_b=payload.drug_b,
            drug_a_ar=payload.drug_a_ar,
            drug_b_ar=payload.drug_b_ar,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/audit/cbahi-mm62")
async def post_cbahi_mm62_audit(
    payload: Union[CbahiMm62AuditRequest, List[Union[str, Dict[str, Any]]]] = Body(...),
) -> Dict[str, Any]:
    if isinstance(payload, list):
        items = payload
    else:
        items = payload.drug_list if payload.drug_list is not None else (payload.drugs or [])

    if len(items) > 500:
        raise HTTPException(status_code=422, detail="CBAHI MM.62 batch audit supports up to 500 medications per request.")

    engine = get_ml_engine()
    try:
        return engine.run_cbahi_mm62_audit(items)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/ml-metrics")
async def get_v34_ml_metrics() -> Dict[str, Any]:
    """
    Serve pre-trained V3.4 Distilled LightGBM validation metrics.
    Strictly separated from the immutable V1.0 Validated Clinical Baseline (n=250, Acc 97.6%).
    """
    return get_ml_engine().get_validation_report()
