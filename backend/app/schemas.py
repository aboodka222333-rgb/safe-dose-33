"""Strict Pydantic v2 request and response schemas for Safe-Dose 3.0."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    drug_a: str = Field(..., min_length=1, max_length=140, description="Prescribed medication name")
    drug_b: str = Field(default="", max_length=140, description="Dispensed candidate (blank auto-discovers top LASA neighbor)")
    dose_a: str = Field(default="", max_length=60)
    dose_b: str = Field(default="", max_length=60)
    route: str = Field(default="", max_length=40)
    icd10_code: str = Field(default="", max_length=24)
    prescription_sig: str = Field(default="", max_length=400)
    source_module: Literal["dispense", "visual", "verbal", "fhir", "bulk"] = "dispense"


class BannedAbbreviationHit(BaseModel):
    token: str
    category: str
    safe_replacement: str
    reason_en: str
    reason_ar: str
    severity: Literal["critical", "warning"] = "warning"


class OverrideEvent(BaseModel):
    override_id: str
    label_en: str
    label_ar: str
    floor_score_pct: float
    detail_en: str
    detail_ar: str


class ShapContribution(BaseModel):
    feature: str
    label_en: str
    label_ar: str
    raw_value: float
    contribution_pct: float
    kind: Literal["feature", "override"] = "feature"


class LayerBreakdown(BaseModel):
    layer1_orthographic: float
    layer1_details: dict[str, Any]
    layer2_phonetic: float
    layer2_details: dict[str, Any]
    layer3_context: float
    layer3_details: dict[str, Any]
    layer4_clinical: float
    layer4_details: dict[str, Any]


class DrugClinicalMeta(BaseModel):
    atc_a: str = ""
    atc_b: str = ""
    icd10_a: list[str] = Field(default_factory=list)
    icd10_b: list[str] = Field(default_factory=list)
    routes_a: list[str] = Field(default_factory=list)
    routes_b: list[str] = Field(default_factory=list)
    strengths_a: list[str] = Field(default_factory=list)
    strengths_b: list[str] = Field(default_factory=list)
    brands_a: list[str] = Field(default_factory=list)
    brands_b: list[str] = Field(default_factory=list)
    gtin_a: str = ""
    gtin_b: str = ""
    high_alert: bool = False
    ncc_merp_level: str = "Category D"
    storage_group: str = ""
    source: str = "Local LASA KB"
    kb_pair_id: int | None = None
    auto_discovered_neighbor: bool = False


class AnalyzeResponse(BaseModel):
    request_id: str
    evidence_badge: str = "V3.0 Engineering Architecture"
    drug_a: str
    drug_b: str
    resolved_drug_a: str
    resolved_drug_b: str
    tall_man_a: str
    tall_man_b: str
    final_score: float
    ml_probability: float
    base_rate: float
    alert_tier: Literal[1, 2, 3, 4]
    alert_label_en: str
    alert_label_ar: str
    risk_level: Literal["critical", "warning", "safe"]
    shadow_mode: bool
    department_preset: str
    v1_gap_resolved: bool = False
    v1_gap_note_en: str | None = None
    v1_gap_note_ar: str | None = None
    layers: LayerBreakdown
    shap_waterfall: list[ShapContribution]
    overrides: list[OverrideEvent]
    banned_abbreviations: list[BannedAbbreviationHit]
    phonetic_confusions: list[str]
    ten_x_dose_alert: dict[str, Any] | None = None
    release_suffix_alert: dict[str, Any] | None = None
    clinical_meta: DrugClinicalMeta
    explanation_en: str
    explanation_ar: str
    counseling_en: str
    counseling_ar: str
    ml_model_meta: dict[str, Any]
    created_at: str


class TelemetryDecisionRequest(BaseModel):
    audit_request_id: str | None = None
    source_module: Literal["dispense", "cds_hooks"] = "dispense"
    drug_a: str = Field(..., min_length=1, max_length=140)
    drug_b: str = Field(default="", max_length=140)
    alert_tier: int = Field(..., ge=1, le=4)
    action: Literal["accepted", "overridden"]
    override_reason_code: str | None = Field(default=None, max_length=80)
    override_reason_text: str | None = Field(default=None, max_length=500)


class TelemetrySummary(BaseModel):
    total_decisions: int
    accepted_count: int
    overridden_count: int
    ppv_pct: float
    override_rate_pct: float
    audit_evaluations_count: int
    recent_decisions: list[dict[str, Any]] = Field(default_factory=list)


class TelemetryDecisionResponse(BaseModel):
    decision_id: int
    audit_request_id: str | None
    action: Literal["accepted", "overridden"]
    created_at: str
    summary: TelemetrySummary


class PresetScenario(BaseModel):
    id: str
    dot_level: Literal["critical", "warning", "safe"]
    title_en: str
    title_ar: str
    subtitle_en: str
    subtitle_ar: str
    payload: AnalyzeRequest


class DrugSearchResult(BaseModel):
    name: str
    tall_man: str
    atc: str
    routes: list[str]
    strengths: list[str]
    brands: list[str]
    icd10: list[str]
    high_alert: bool
    gtin: str
    storage_group: str
    paired_with: list[str]


class ExternalRxNormResponse(BaseModel):
    query: str
    source: Literal["live_api", "sqlite_cache", "local_kb_offline"]
    timeout_sec: float
    candidates: list[dict[str, Any]]
    properties: dict[str, Any] | None = None
    offline_reason: str | None = None
    fetched_at: str | None = None


class ExternalOpenFDAResponse(BaseModel):
    query: str
    source: Literal["live_api", "sqlite_cache", "local_kb_offline"]
    timeout_sec: float
    warnings: list[str]
    boxed_warning: str | None = None
    recalls: list[dict[str, Any]]
    local_safety_summary: dict[str, Any] | None = None
    offline_reason: str | None = None
    fetched_at: str | None = None
