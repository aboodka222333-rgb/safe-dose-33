"""Multimodal Shields router: Zero-Retention Visual Shield, GS1 ECC 200 DataMatrix & Verbal ASR Shield."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.auth import get_request_db
from app.services.gs1_parser import GS1_PRESETS, verify_gs1_package
from app.services.verbal_shield import VERBAL_SIMULATORS, analyze_verbal_order, confirm_verbal_order
from app.services.vision_shield import inspect_package_in_memory

router = APIRouter(prefix="/api/v1/multimodal", tags=["Multimodal Shields"])


class Gs1ParseRequest(BaseModel):
    raw_barcode: str = Field(..., min_length=4, max_length=240)
    expected_drug: str = Field(default="", max_length=140)


class VerbalAnalyzeRequest(BaseModel):
    transcript: str = Field(default="", max_length=600)
    heard_drug: str = Field(..., min_length=1, max_length=140)
    candidate_drug: str = Field(default="", max_length=140)
    dose: str = Field(default="", max_length=60)
    route: str = Field(default="", max_length=40)
    icd10_code: str = Field(default="", max_length=24)
    noise_level: str = Field(default="moderate", pattern="^(low|moderate|high)$")
    speaker_accent: str = Field(default="ar_en", pattern="^(ar_en|en|ar)$")


class VerbalConfirmRequest(BaseModel):
    audit_request_id: str | None = None
    drug_a: str = Field(..., min_length=1, max_length=140)
    drug_b: str = Field(default="", max_length=140)
    alert_tier: int = Field(..., ge=1, le=4)
    action: str = Field(..., pattern="^(cleared|held)$")
    checked_ids: list[str] = Field(default_factory=list)
    requires_readback: bool = True
    note: str = Field(default="", max_length=400)


@router.post("/visual/inspect")
async def visual_inspect(
    request: Request,
    file: UploadFile = File(...),
    expected_drug: str = Form(""),
    observed_label_text: str = Form(""),
):
    # Read strictly into volatile RAM; never call .save() or persist image bytes to disk.
    raw_bytes = await file.read()
    await file.close()
    engine = request.app.state.engine
    db_path = get_request_db(request)
    try:
        return inspect_package_in_memory(
            raw_bytes=raw_bytes,
            content_type=file.content_type or "",
            expected_drug=expected_drug,
            observed_label_text=observed_label_text,
            engine=engine,
            db_path=db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        del raw_bytes


@router.get("/gs1/presets")
async def gs1_presets():
    return GS1_PRESETS


@router.post("/gs1/parse")
async def gs1_parse(payload: Gs1ParseRequest, request: Request):
    engine = request.app.state.engine
    db_path = get_request_db(request)
    return verify_gs1_package(
        raw_barcode=payload.raw_barcode,
        expected_drug=payload.expected_drug,
        engine=engine,
        db_path=db_path,
    )


@router.get("/verbal/simulators")
async def verbal_simulators():
    return VERBAL_SIMULATORS


@router.post("/verbal/analyze")
async def verbal_analyze(payload: VerbalAnalyzeRequest, request: Request):
    engine = request.app.state.engine
    db_path = get_request_db(request)
    return analyze_verbal_order(
        transcript=payload.transcript,
        heard_drug=payload.heard_drug,
        candidate_drug=payload.candidate_drug,
        dose=payload.dose,
        route=payload.route,
        icd10_code=payload.icd10_code,
        noise_level=payload.noise_level,
        speaker_accent=payload.speaker_accent,
        engine=engine,
        db_path=db_path,
    )


@router.post("/verbal/confirm")
async def verbal_confirm(payload: VerbalConfirmRequest, request: Request):
    db_path = get_request_db(request)
    try:
        return confirm_verbal_order(
            audit_request_id=payload.audit_request_id,
            drug_a=payload.drug_a,
            drug_b=payload.drug_b,
            alert_tier=payload.alert_tier,
            action=payload.action,
            checked_ids=payload.checked_ids,
            requires_readback=payload.requires_readback,
            note=payload.note,
            db_path=db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
