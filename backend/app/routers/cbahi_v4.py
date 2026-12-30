"""
Safe-Dose 4.0 Priority 4 — CBAHI MM.62 Compliance Audit & Executive Shadow Report Router
----------------------------------------------------------------------------------------
Exposes:
  - POST /api/v3/cbahi/audit        : Full CBAHI Standard MM.62 formulary audit (JSON) via
                                      multipart file upload (.csv / .xlsx / .json), JSON body
                                      (`drugs`, `hospital_name`), or automatic built-in SFDA
                                      formulary (`sfda_formulary.db`) fallback.
  - POST /api/v3/cbahi/report/excel : Downloadable 4-tab styled `.xlsx` CBAHI MM.62 workbook.
  - POST /api/v3/cbahi/report/pdf   : Downloadable executive `.pdf` CBAHI MM.62 audit report.
  - GET  /api/v3/shadow/report      : Zero-PII Silent Pilot (Shadow Mode) lookback telemetry
                                      in `json` or executive `pdf` format.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple, Union

from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.config import DB_PATH
from app.core.alert_fatigue_engine import get_alert_fatigue_engine
from app.core.alert_logger import FORBIDDEN_PII_KEYS, get_alert_logger
from app.core.cbahi_audit_engine import (
    DEFAULT_HOSPITAL_NAME,
    generate_cbahi_excel,
    generate_cbahi_pdf,
    generate_shadow_pdf,
    run_cbahi_formulary_audit,
)

router = APIRouter(
    prefix="/api/v3",
    tags=["CBAHI MM.62 Audit Engine & Executive Shadow Reports (V4.0)"],
)

_CBAHI_OPENAPI_EXTRA: Dict[str, Any] = {
    "requestBody": {
        "required": False,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "hospital_name": {
                            "type": "string",
                            "default": DEFAULT_HOSPITAL_NAME,
                            "description": "Target hospital or health cluster name.",
                        },
                        "drugs": {
                            "type": "array",
                            "items": {"oneOf": [{"type": "string"}, {"type": "object"}]},
                            "description": (
                                "Optional hospital formulary list. Omit to automatically "
                                "audit the built-in Saudi FDA (SFDA) formulary."
                            ),
                        },
                    },
                }
            },
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "Optional hospital formulary file (.csv, .xlsx, or .json).",
                        },
                        "hospital_name": {
                            "type": "string",
                            "default": DEFAULT_HOSPITAL_NAME,
                        },
                    },
                }
            },
        },
    }
}


async def _extract_cbahi_inputs(
    request: Request,
    hospital_name_query: Optional[str] = None,
) -> Tuple[Optional[List[Union[str, Dict[str, Any]]]], Optional[bytes], str, Optional[str]]:
    """
    Extract `(drugs_list, uploaded_file_bytes, uploaded_filename, resolved_hospital_name)`
    from multipart form-data, JSON body, or empty/fallback POST requests.
    """
    content_type = (request.headers.get("content-type") or "").lower()
    drugs_list: Optional[List[Union[str, Dict[str, Any]]]] = None
    file_bytes: Optional[bytes] = None
    filename = ""
    resolved_hospital = (hospital_name_query or "").strip()

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        form_hosp = form.get("hospital_name")
        if isinstance(form_hosp, str) and form_hosp.strip():
            resolved_hospital = form_hosp.strip()

        upload_obj: Any = form.get("file") or form.get("formulary") or form.get("upload")
        if upload_obj is None:
            for val in form.values():
                if hasattr(val, "read") and hasattr(val, "filename"):
                    upload_obj = val
                    break

        if upload_obj is not None and hasattr(upload_obj, "read"):
            try:
                raw_bytes = await upload_obj.read()
                filename = str(getattr(upload_obj, "filename", "") or "")
            finally:
                close_fn = getattr(upload_obj, "close", None)
                if callable(close_fn):
                    res = close_fn()
                    if hasattr(res, "__await__"):
                        await res
            if not raw_bytes:
                raise HTTPException(status_code=422, detail="Uploaded formulary file is empty.")
            file_bytes = raw_bytes

        form_drugs = form.get("drugs")
        if file_bytes is None and isinstance(form_drugs, str) and form_drugs.strip():
            txt = form_drugs.strip()
            if txt.startswith("["):
                try:
                    parsed = json.loads(txt)
                except json.JSONDecodeError as exc:
                    raise HTTPException(
                        status_code=422, detail=f"Invalid JSON in 'drugs' form field: {exc}"
                    ) from exc
                if not isinstance(parsed, list):
                    raise HTTPException(status_code=422, detail="'drugs' form field must be a JSON list.")
                if parsed:
                    drugs_list = parsed
            else:
                split_items = [line.strip() for line in txt.replace(",", "\n").splitlines() if line.strip()]
                if split_items:
                    drugs_list = split_items
    else:
        raw_body = await request.body()
        if raw_body and raw_body.strip():
            try:
                payload = json.loads(raw_body.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=422, detail=f"Malformed JSON request body: {exc}") from exc

            if isinstance(payload, list):
                if payload:
                    drugs_list = payload
            elif isinstance(payload, dict):
                forbidden = FORBIDDEN_PII_KEYS.intersection({str(k).lower() for k in payload.keys()})
                if forbidden:
                    raise HTTPException(
                        status_code=422,
                        detail=f"HIPAA/PDPL Zero-PII policy prohibits patient identifiers: {sorted(forbidden)}",
                    )
                if payload.get("hospital_name") is not None and str(payload["hospital_name"]).strip():
                    resolved_hospital = str(payload["hospital_name"]).strip()

                raw_drugs = (
                    payload.get("drugs")
                    if "drugs" in payload
                    else (
                        payload.get("drug_list")
                        if "drug_list" in payload
                        else payload.get("formulary")
                    )
                )
                if raw_drugs is not None:
                    if not isinstance(raw_drugs, list):
                        raise HTTPException(
                            status_code=422,
                            detail="'drugs' field must be an array of medication names or objects.",
                        )
                    if raw_drugs:
                        drugs_list = raw_drugs
            else:
                raise HTTPException(
                    status_code=422,
                    detail="JSON payload must be an object with 'drugs'/'hospital_name' or a medication array.",
                )

    return drugs_list, file_bytes, filename, (resolved_hospital or None)


async def _run_audit_for_request(
    request: Request,
    hospital_name_query: Optional[str] = None,
) -> Dict[str, Any]:
    drugs_list, file_bytes, filename, eff_hospital = await _extract_cbahi_inputs(
        request,
        hospital_name_query=hospital_name_query,
    )
    lasa_db_path = getattr(request.app.state, "db_path", DB_PATH)
    try:
        return run_cbahi_formulary_audit(
            drugs=drugs_list,
            file_bytes=file_bytes,
            filename=filename,
            hospital_name=eff_hospital,
            lasa_db_path=lasa_db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/cbahi/audit",
    summary="Run CBAHI Standard MM.62 Formulary LASA Audit (JSON Summary)",
    openapi_extra=_CBAHI_OPENAPI_EXTRA,
)
async def post_cbahi_v4_audit(
    request: Request,
    hospital_name: Optional[str] = Query(
        default=None,
        max_length=160,
        description="Optional hospital name override (default: 'Saudi Hospital Formulary').",
    ),
) -> Dict[str, Any]:
    return await _run_audit_for_request(request, hospital_name_query=hospital_name)


@router.post(
    "/cbahi/report/excel",
    summary="Export CBAHI Standard MM.62 4-Tab Styled Excel Workbook (.xlsx)",
    openapi_extra=_CBAHI_OPENAPI_EXTRA,
)
async def post_cbahi_v4_excel_report(
    request: Request,
    hospital_name: Optional[str] = Query(
        default=None,
        max_length=160,
        description="Optional hospital name override (default: 'Saudi Hospital Formulary').",
    ),
) -> Response:
    audit_result = await _run_audit_for_request(request, hospital_name_query=hospital_name)
    xlsx_bytes = generate_cbahi_excel(audit_result)
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": 'attachment; filename="SafeDose_CBAHI_MM62_Report.xlsx"',
        },
    )


@router.post(
    "/cbahi/report/pdf",
    summary="Export CBAHI Standard MM.62 Executive PDF Report (.pdf)",
    openapi_extra=_CBAHI_OPENAPI_EXTRA,
)
async def post_cbahi_v4_pdf_report(
    request: Request,
    hospital_name: Optional[str] = Query(
        default=None,
        max_length=160,
        description="Optional hospital name override (default: 'Saudi Hospital Formulary').",
    ),
) -> Response:
    audit_result = await _run_audit_for_request(request, hospital_name_query=hospital_name)
    pdf_bytes = generate_cbahi_pdf(audit_result)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="SafeDose_CBAHI_MM62_Report.pdf"',
        },
    )


@router.get(
    "/shadow/report",
    summary="Executive Silent Pilot (Shadow Mode) Zero-PII Lookback Report (JSON or PDF)",
)
async def get_shadow_mode_executive_report(
    days: int = Query(
        default=14,
        ge=1,
        le=3650,
        description="Lookback window in UTC days (default: 14).",
    ),
    hospital_name: str = Query(
        default="Hospital Silent Pilot",
        min_length=1,
        max_length=160,
        description="Target hospital name for the Silent Pilot executive header.",
    ),
    format: str = Query(
        default="json",
        description="Output format: 'json' or 'pdf'.",
    ),
) -> Any:
    fmt = (format or "json").strip().lower()
    if fmt not in ("json", "pdf"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported report format {format!r}. Expected 'json' or 'pdf'.",
        )

    policy = get_alert_fatigue_engine().get_policy()
    report = get_alert_logger().get_shadow_report(
        days=days,
        hospital_name=hospital_name,
        shadow_mode_enabled=policy.shadow_mode_enabled,
    )

    if fmt == "pdf":
        pdf_bytes = generate_shadow_pdf(report)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": 'attachment; filename="SafeDose_Shadow_Mode_Report.pdf"',
            },
        )

    return report
