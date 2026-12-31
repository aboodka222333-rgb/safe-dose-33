"""
SFDA Formulary Search & GS1 GTIN Barcode LASA Safety Endpoints (V4.0 Priority 2)
--------------------------------------------------------------------------------
Exposes:
- POST /api/v3/check/barcode : O(1) SFDA GTIN-14 / SFDA Code resolution +
  Hybrid 15K + Saudi SFDA + V3.4 Distilled LightGBM LASA inference (< 5ms)
  with native C++ TreeSHAP attributions, Tall-Man diffs, and Tier-4 Hard-Stop.
- GET /api/v3/sfda/search    : Bilingual Arabic/English Saudi FDA formulary search.
"""
from __future__ import annotations

import re
import sys
import time
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, model_validator

from app.config import BACKEND_DIR, DB_PATH
from app.core.alert_fatigue_engine import InterventionLevel, get_alert_fatigue_engine
from app.core.alert_logger import get_alert_logger
from app.db.sfda_store import get_sfda_store

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.sfda_lasa_matcher import get_sfda_lasa_matcher  # noqa: E402
from scripts.ingest_sfda_formulary import normalize_gtin  # noqa: E402

router = APIRouter(prefix="/api/v3", tags=["SFDA Formulary & GS1 Barcode Safety (V4.0)"])

RiskTierLiteral = Literal[
    "TIER_4_HARD_STOP",
    "TIER_1_CONFIRMED",
    "ML_HIGH_RISK",
    "TIER_2_SCREENING",
    "LOW_RISK",
]


class BarcodeCheckRequest(BaseModel):
    gtin: Optional[str] = Field(
        default=None,
        description="GS1 GTIN-13 or GTIN-14 barcode (auto-normalized to 14-digit GS1 GTIN-14).",
        examples=["06281086000017"],
    )
    sfda_code: Optional[str] = Field(
        default=None,
        description="Saudi FDA (SFDA) Registration Number (e.g., '1-210-01').",
        examples=["1-210-01"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of ranked LASA collisions to return.",
    )

    @model_validator(mode="after")
    def _require_gtin_or_sfda_code(self) -> "BarcodeCheckRequest":
        clean_gtin = re.sub(r"\D+", "", str(self.gtin or ""))
        clean_code = str(self.sfda_code or "").strip()
        if not clean_gtin and not clean_code:
            raise ValueError("At least one of 'gtin' or 'sfda_code' must be provided.")
        return self


class SFDADrugSummary(BaseModel):
    sfda_code: str
    gtin: str
    trade_name_en: str
    trade_name_ar: str
    scientific_name: str
    strength: str
    dosage_form: str
    route: str
    is_high_alert: bool
    high_alert_class: str = ""


class ShapDriverItem(BaseModel):
    feature: str
    label_en: str
    label_ar: str
    feature_value: float
    shap_value: float
    impact_pct: float
    direction: str


class ContextComparison(BaseModel):
    same_dosage_form: bool
    same_route: bool
    same_strength: bool
    shared_attributes_count: int


class BarcodeLasaMatch(BaseModel):
    rank: int
    confusable_drug_en: str
    confusable_drug_ar: str
    scientific_name: str
    sfda_code: Optional[str] = None
    gtin: Optional[str] = None
    strength: str = ""
    dosage_form: str = ""
    route: str = ""
    is_high_alert: bool
    high_alert_class: str = ""
    calibrated_probability: float
    calibrated_probability_pct: float
    v40_contextual_score: Optional[float] = None
    v40_model_active: bool = False
    risk_tier: RiskTierLiteral
    poca_tier: str
    evidence_cohort: Literal["TIER_1_CONFIRMED", "SFDA_SAUDI_EN_AR", "TIER_2_POCA_SCREENING"]
    source_origin: str
    tier4_hard_stop: bool
    clinical_action: str
    either_high_alert: bool
    both_high_alert: bool
    same_dosage_form: bool
    same_route: bool
    same_strength: bool
    context_comparison: ContextComparison
    poca_scores: Dict[str, float]
    tall_man_pair: Dict[str, Any]
    shap_base_value: float
    top_shap_drivers: List[ShapDriverItem]
    model_version: Optional[str] = None
    shap_groups: Optional[Dict[str, float]] = None
    arabic_translit_a: Optional[str] = None
    arabic_translit_b: Optional[str] = None
    guidance_en: str
    guidance_ar: str
    intervention_level: InterventionLevel = "INTERRUPTIVE"
    suppression_reason: Optional[str] = None


class EvidenceSeparationSummary(BaseModel):
    tier1_confirmed_and_sfda_real_count: int
    tier2_poca_screening_count: int
    tier1_vs_tier2_evaluation_mixing: bool


class BarcodeCheckResponse(BaseModel):
    lookup_mode: Literal["gtin", "sfda_code"]
    normalized_gtin: str
    scanned_drug: SFDADrugSummary
    tier4_hard_stop: bool
    highest_risk_tier: RiskTierLiteral
    model_version: Optional[str] = None
    v40_model_active: bool = False
    v40_contextual_score: Optional[float] = None
    clinical_alert_en: str
    clinical_alert_ar: str
    lasa_matches: List[BarcodeLasaMatch]
    evidence_separation: EvidenceSeparationSummary
    inference_ms: float


class SFDASearchResponse(BaseModel):
    query: str
    count: int
    results: List[SFDADrugSummary]
    latency_ms: float


@router.post(
    "/check/barcode",
    response_model=BarcodeCheckResponse,
    summary="Check GS1 GTIN Barcode or SFDA Code for LASA Collisions & Tier-4 Hard-Stop",
    description=(
        "Resolves a GS1 GTIN-13/14 barcode or Saudi FDA registration code in O(1) via SQLite WAL "
        "and evaluates hybrid LASA collisions across the 15,000-pair catalog and Saudi SFDA formulary "
        "using the V3.4 Distilled LightGBM Student + native C++ TreeSHAP."
    ),
)
async def check_barcode_lasa(
    payload: BarcodeCheckRequest,
    request: Request,
    response: Response,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    store = get_sfda_store()

    drug: Optional[Dict[str, Any]] = None
    lookup_mode: Literal["gtin", "sfda_code"] = "gtin"
    norm_gtin = normalize_gtin(payload.gtin) if payload.gtin else ""

    if norm_gtin:
        drug = store.lookup_by_gtin(norm_gtin)
        lookup_mode = "gtin"
    if drug is None and payload.sfda_code and payload.sfda_code.strip():
        drug = store.lookup_by_sfda_code(payload.sfda_code)
        lookup_mode = "sfda_code"

    if drug is None:
        ident = f"GTIN={norm_gtin}" if norm_gtin else f"sfda_code={payload.sfda_code}"
        raise HTTPException(
            status_code=404,
            detail=f"Medication not found in Saudi FDA (SFDA) formulary store ({ident}).",
        )

    lasa_db_path = getattr(request.app.state, "db_path", DB_PATH)
    matcher = get_sfda_lasa_matcher()
    evaluation = matcher.evaluate_scanned_drug(
        scanned_drug=drug,
        top_k=payload.top_k,
        lasa_db_path=lasa_db_path,
        sfda_store=store,
    )

    fatigue_engine = get_alert_fatigue_engine()
    policy = fatigue_engine.get_policy()
    scanned_summary = evaluation.get("scanned_drug") or drug
    incoming_label = str(
        scanned_summary.get("trade_name_en") or scanned_summary.get("scientific_name") or ""
    ).strip()
    incoming_route = str(scanned_summary.get("route") or "")
    incoming_form = str(scanned_summary.get("dosage_form") or "")
    incoming_ha = bool(scanned_summary.get("is_high_alert"))

    batch_logs: List[Dict[str, Any]] = []
    for match in evaluation.get("lasa_matches") or []:
        ml_prob = float(match.get("calibrated_probability", 0.0))
        poca_comb = float((match.get("poca_scores") or {}).get("combined", 0.0))
        is_t4 = bool(
            match.get("tier4_hard_stop") or match.get("risk_tier") == "TIER_4_HARD_STOP"
        )
        is_t1 = bool(
            match.get("evidence_cohort") == "TIER_1_CONFIRMED"
            or match.get("risk_tier") == "TIER_1_CONFIRMED"
        )
        matched_label = str(
            match.get("confusable_drug_en") or match.get("scientific_name") or ""
        ).strip()

        decision = fatigue_engine.evaluate(
            drug_incoming=incoming_label,
            drug_matched=matched_label,
            ml_risk_score=ml_prob,
            poca_score=poca_comb,
            tier_num=1 if is_t1 else 2,
            incoming_route=incoming_route,
            matched_route=str(match.get("route") or ""),
            incoming_form=incoming_form,
            matched_form=str(match.get("dosage_form") or ""),
            is_tier4_hard_stop=is_t4,
            either_high_alert=bool(match.get("either_high_alert")),
            incoming_is_high_alert=incoming_ha,
            policy=policy,
        )
        match["intervention_level"] = decision.action_taken
        match["suppression_reason"] = decision.suppression_reason

        batch_logs.append(
            {
                "source_channel": "barcode",
                "hook_name": "barcode-check",
                "drug_incoming": incoming_label,
                "drug_matched": matched_label,
                "risk_tier": decision.risk_tier,
                "ml_risk_score": ml_prob,
                "poca_score": poca_comb,
                "action_taken": decision.action_taken,
                "suppression_reason": decision.suppression_reason,
                "shadow_mode": 1 if policy.shadow_mode_enabled else 0,
                "latency_ms": 0.0,
            }
        )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if batch_logs:
        for entry in batch_logs:
            entry["latency_ms"] = total_ms
        get_alert_logger().log_alerts_batch(batch_logs)

    evaluation["inference_ms"] = total_ms
    evaluation["lookup_mode"] = lookup_mode
    evaluation["normalized_gtin"] = drug["gtin"]
    response.headers["X-SafeDose-Inference-Ms"] = f"{total_ms:.3f}"
    return evaluation


@router.get(
    "/sfda/search",
    response_model=SFDASearchResponse,
    summary="Bilingual Arabic/English Saudi FDA (SFDA) Formulary Search",
    description=(
        "Search SFDA registered medications by English trade name, normalized Arabic trade name, "
        "scientific/generic name, GS1 GTIN barcode, or SFDA registration number."
    ),
)
async def search_sfda_formulary(
    q: str = Query(
        ...,
        min_length=1,
        max_length=120,
        description="Bilingual search query (Arabic/English trade name, scientific name, GTIN, or SFDA code).",
    ),
    limit: int = Query(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of matching SFDA medications to return.",
    ),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    store = get_sfda_store()
    raw_results = store.search(query=q, limit=limit)
    results = [
        {
            "sfda_code": item["sfda_code"],
            "gtin": item["gtin"],
            "trade_name_en": item["trade_name_en"],
            "trade_name_ar": item["trade_name_ar"],
            "scientific_name": item["scientific_name"],
            "strength": item["strength"],
            "dosage_form": item["dosage_form"],
            "route": item["route"],
            "is_high_alert": item["is_high_alert"],
            "high_alert_class": item["high_alert_class"],
        }
        for item in raw_results
    ]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "query": q,
        "count": len(results),
        "results": results,
        "latency_ms": latency_ms,
    }
