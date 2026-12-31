"""FastAPI entry point for Safe-Dose 3.4 — Unified Consumer, Clinical, Enterprise & Dev CDSS."""
from __future__ import annotations

import io
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from scalar_fastapi import get_scalar_api_reference

from app.config import BACKEND_DIR, DB_PATH, EVIDENCE_BADGE_V3, FRONTEND_DIST_DIR
from app.core.smart_config import router as smart_config_router
from app.db.database import get_settings, init_db
from app.db.demo_seed import seed_demo_db
from app.engine.pipeline import SafeDoseEngine
from app.routes.cds_hooks import router as cds_hooks_v2_router, warm_cds_lasa_index
from app.routers import (
    alert_fatigue_v3,
    analysis,
    auth_demo,
    barcode_v3,
    cbahi_v4,
    cds_hooks,
    clinical_protected,
    external,
    governance,
    graph,
    lasa_15k,
    ml_v3,
    multimodal,
    operations,
    osce,
    patient,
)

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.import_15k_lasa import ensure_15k_lasa_imported
from scripts.ingest_sfda_formulary import ensure_sfda_db_seeded
from ml.ml_engine import get_ml_engine
from prescription_shield_engine import analyze_prescription
from shelf_optimizer_engine import build_cbahi_shelf_excel, optimize_formulary_shelves
from verbal_order_engine import screen_verbal_order
from pydantic import BaseModel, ConfigDict, Field
from typing import Any, Dict, List, Literal, Optional


class ShieldMedicationLine(BaseModel):
    """Zero-PII medication line (no patient identifiers accepted)."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    dose: str = Field(default="", max_length=120)
    frequency: str = Field(default="", max_length=120)
    route: str = Field(default="", max_length=120)


class ShieldPatientContext(BaseModel):
    """Anonymized clinical biometrics only."""

    model_config = ConfigDict(extra="forbid")
    age_years: Optional[float] = Field(default=None, ge=0, le=120)
    weight_kg: Optional[float] = Field(default=None, ge=0.3, le=400)
    serum_creatinine_mg_dl: Optional[float] = Field(default=None, ge=0.1, le=30)
    sex: Optional[Literal["M", "F"]] = None
    pregnant: bool = False


class PrescriptionShieldRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    medications: List[ShieldMedicationLine] = Field(min_length=2, max_length=15)
    patient_context: Optional[ShieldPatientContext] = None

class ShelfOptimizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hospital_name: str = Field(default="", max_length=160)
    drugs: List[str] = Field(min_length=2, max_length=2000)
    threshold: float = Field(default=0.65, ge=0.05, le=0.99)


class VerbalOrderScreenRequest(BaseModel):
    """Zero-PII spoken or transcribed verbal medication order screening request (CBAHI MM.5)."""

    model_config = ConfigDict(extra="forbid")
    spoken_text: str = Field(min_length=1, max_length=160)
    language: str = Field(default="ar-SA", min_length=2, max_length=16)
    top_k: int = Field(default=5, ge=1, le=15)


audit_logger = logging.getLogger("safedose.zero_retention")


def create_app(db_path: Path | None = None, demo_db_path: Path | None = None) -> FastAPI:
    resolved_db = Path(db_path) if db_path is not None else DB_PATH
    resolved_demo_db = (
        Path(demo_db_path)
        if demo_db_path is not None
        else resolved_db.parent / "demo_seed.sqlite"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        journal_mode = init_db(resolved_db)
        lasa_import_info = ensure_15k_lasa_imported(resolved_db)
        demo_info = seed_demo_db(resolved_demo_db, reset=False)
        app.state.db_path = resolved_db
        app.state.demo_db_path = resolved_demo_db
        app.state.db_journal_mode = journal_mode
        app.state.lasa_import_info = lasa_import_info
        app.state.demo_seed_info = demo_info
        app.state.engine = SafeDoseEngine()
        app.state.ml_v34 = get_ml_engine()
        app.state.sfda_seed_info = ensure_sfda_db_seeded()
        warm_cds_lasa_index(resolved_db)
        yield

    app = FastAPI(
        title="Safe-Dose 3.4 — Enterprise Clinical Decision Support System (CDSS)",
        description=(
            "Multimodal LASA Medication Safety Platform supporting Consumers, Pharmacists, "
            "Physicians, and HL7 FHIR R4 / GS1 DataMatrix Developers. "
            "15,000-Pair SQLite WAL Master Catalog + Dual-DB Isolation (`prod.sqlite` vs `demo_seed.sqlite`)."
        ),
        version="3.4.0",
        openapi_url="/api/openapi.json",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    # Zero-Retention structured access logger: emits ONLY correlation ID, method, route, status, latency.
    # NEVER logs request bodies, camera frames, passwords, or PHI.
    @app.middleware("http")
    async def zero_retention_logging_middleware(request: Request, call_next):
        corr_id = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Correlation-ID"] = corr_id
        audit_logger.info(
            "cid=%s method=%s path=%s status=%s latency_ms=%.2f",
            corr_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "https://sandbox.cds-hooks.org",
            "https://fhir.epic.com",
            "https://open.epic.com",
            "https://safe-dose-330.netlify.app",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/docs", include_in_schema=False)
    async def scalar_docs():
        return get_scalar_api_reference(
            openapi_url=app.openapi_url,
            title="Safe-Dose 3.2 API Reference (Scalar)",
        )

    @app.get("/api/v1/health", tags=["System"])
    async def health_check():
        eng: SafeDoseEngine = app.state.engine
        settings = get_settings(app.state.db_path)
        return {
            "status": "ok",
            "version": "3.0.0",
            "platform_release": "3.4.0",
            "evidence_badge": EVIDENCE_BADGE_V3,
            "db_journal_mode": app.state.db_journal_mode,
            "dual_db_isolation": True,
            "prod_db": app.state.db_path.name,
            "demo_db": app.state.demo_db_path.name,
            "kb_pairs": len(eng.registry.pairs),
            "kb_unique_drugs": len(eng.registry.drugs),
            "lasa_15k_rows": int(app.state.lasa_import_info.get("row_count", 0)),
            "gs1_mod10_verified": bool(eng.registry.metadata.get("gs1_mod10_verified", False)),
            "settings": settings,
            "ml_cv_metrics": eng.ml.cv_metrics,
        }

    # Auth, Demo Sandbox, Patient Portal & Scope-Protected Clinical APIs
    app.include_router(auth_demo.router)
    app.include_router(patient.router)
    app.include_router(clinical_protected.router)

    # Core Safe-Dose 3.0 APIs (dual-DB aware via get_request_db)
    app.include_router(analysis.router)
    app.include_router(external.router)
    app.include_router(multimodal.router)
    app.include_router(cds_hooks_v2_router)
    app.include_router(smart_config_router)
    app.include_router(cds_hooks.router)
    app.include_router(graph.router)
    app.include_router(lasa_15k.router)
    app.include_router(operations.router)
    app.include_router(osce.router)
    app.include_router(governance.router)
    app.include_router(ml_v3.router)
    app.include_router(barcode_v3.router)
    app.include_router(alert_fatigue_v3.router)
    app.include_router(cbahi_v4.router)

    @app.post("/api/v5/prescription/analyze", tags=["Prescription Shield V5.0"])
    def prescription_shield_analyze(body: PrescriptionShieldRequest) -> Dict[str, Any]:
        """Full-order multi-drug safety analysis (Zero-PII, nothing persisted)."""
        payload = body.model_dump(exclude_none=True)
        try:
            return analyze_prescription(payload, get_ml_engine())
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _run_shelf_optimizer(body: ShelfOptimizeRequest) -> Dict[str, Any]:
        try:
            return optimize_formulary_shelves(
                body.drugs, body.hospital_name, get_ml_engine(), threshold=body.threshold
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v5/formulary/shelf-optimize", tags=["Shelf Optimizer V5.0"])
    def formulary_shelf_optimize(body: ShelfOptimizeRequest) -> Dict[str, Any]:
        """Formulary shelf-separation plan: V5.0 LASA collisions, adjacency traps, zones, Tall-Man."""
        return _run_shelf_optimizer(body)

    @app.post("/api/v5/formulary/cbahi-pack/excel", tags=["Shelf Optimizer V5.0"])
    def formulary_cbahi_pack_excel(body: ShelfOptimizeRequest) -> StreamingResponse:
        """Styled 3-sheet CBAHI MM.62 workbook for the shelf-separation plan."""
        data = build_cbahi_shelf_excel(_run_shelf_optimizer(body))
        return StreamingResponse(
            io.BytesIO(data),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="SafeDose_CBAHI_Shelf_Plan.xlsx"'},
        )

    @app.post("/api/v5/verbal-order/screen", tags=["Verbal Order Voice Shield V5.0 (CBAHI MM.5)"])
    def verbal_order_screen_v5(body: VerbalOrderScreenRequest) -> Dict[str, Any]:
        """Arabic-English phonetic verbal-order LASA screener & CBAHI MM.5 read-back checklist (Zero-PII)."""
        try:
            return screen_verbal_order(
                spoken_text=body.spoken_text,
                language=body.language,
                ml_engine=get_ml_engine(),
                top_k=body.top_k,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Single-port SPA serving when frontend/dist exists (registered AFTER /api routes).
    assets_dir = FRONTEND_DIST_DIR / "assets"
    index_html = FRONTEND_DIST_DIR / "index.html"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    if index_html.exists():
        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path == "api" or full_path.startswith("cds-services"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            candidate = FRONTEND_DIST_DIR / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(index_html))

    return app


app = create_app()
