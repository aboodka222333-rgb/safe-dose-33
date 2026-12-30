"""
Safe-Dose 4.0 Priority 3 — Alert Fatigue Analytics, Clinician Feedback & Policy Router
--------------------------------------------------------------------------------------
Exposes:
  - GET  /api/v3/analytics/alert-fatigue : Live CBAHI-ready metrics with strictly isolated
                                           Tier-1, Tier-2, and Tier-4 distributions.
  - POST /api/v3/cds/feedback            : Records clinician/pharmacist decision (`accepted` |
                                           `overridden`) + optional `override_reason` in `alert_logs`.
  - GET  /api/v3/config/thresholds       : Returns active `HospitalPolicyConfig`.
  - PUT  /api/v3/config/thresholds       : Updates policy thresholds and `shadow_mode_enabled`,
                                           protected by `X-SafeDose-Admin-Key` verified via
                                           `hmac.compare_digest` against `SAFEDOSE_ADMIN_KEY`.
"""
from __future__ import annotations

import hmac
import os
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.alert_fatigue_engine import (
    HospitalPolicyConfig,
    get_alert_fatigue_engine,
)
from app.core.alert_logger import FORBIDDEN_PII_KEYS, get_alert_logger

router = APIRouter(
    prefix="/api/v3",
    tags=["Alert Fatigue Control, Shadow Mode & Zero-PII Audit (V4.0)"],
)


class HospitalPolicyUpdateRequest(BaseModel):
    """Partial or full update payload for `PUT /api/v3/config/thresholds`."""

    model_config = ConfigDict(extra="forbid")

    min_poca_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum POCA score threshold (0..1) for non-Tier-4 alerts.",
    )
    min_ml_risk_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum calibrated ML collision probability threshold (0..1) for non-Tier-4 alerts.",
    )
    suppress_cross_route: Optional[bool] = Field(
        default=None,
        description="Enable or disable cross-route suppression/downgrade for non-Tier-4 alerts.",
    )
    shadow_mode_enabled: Optional[bool] = Field(
        default=None,
        description="Enable or disable Silent Pilot Shadow Mode across CDS Hooks.",
    )


class CDSFeedbackV3Request(BaseModel):
    """Zero-PII clinician feedback payload for `POST /api/v3/cds/feedback`."""

    model_config = ConfigDict(extra="forbid")

    log_id: Optional[int] = Field(
        default=None,
        ge=1,
        description="Target `alert_logs.id` to update.",
    )
    drug_incoming: Optional[str] = Field(
        default=None,
        max_length=160,
        description="Incoming ordered/scanned medication name (when `log_id` is omitted).",
    )
    drug_matched: Optional[str] = Field(
        default=None,
        max_length=160,
        description="Confusable matched medication name (when `log_id` is omitted).",
    )
    action: Literal["accepted", "overridden"] = Field(
        ...,
        description="Clinician or pharmacist decision ('accepted' or 'overridden').",
    )
    override_reason: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Structured override reason code or non-PII clinical justification.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_pii_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            forbidden = FORBIDDEN_PII_KEYS.intersection({str(k).lower() for k in data.keys()})
            if forbidden:
                raise ValueError(
                    f"HIPAA/PDPL Zero-PII policy prohibits patient identifiers: {sorted(forbidden)}"
                )
        return data

    @model_validator(mode="after")
    def _validate_target_identifier(self) -> "CDSFeedbackV3Request":
        has_log_id = self.log_id is not None
        has_pair = bool((self.drug_incoming or "").strip() and (self.drug_matched or "").strip())
        if not has_log_id and not has_pair:
            raise ValueError(
                "Provide either 'log_id' or both 'drug_incoming' and 'drug_matched'."
            )
        return self


class TopAlertPairMetric(BaseModel):
    drug_incoming: str
    drug_matched: str
    risk_tier: Literal["Tier-1", "Tier-2", "Tier-4"]
    count: int
    hard_stop_count: int
    interruptive_count: int
    suppressed_count: int
    avg_ml_risk_score: float
    avg_poca_score: float


class AlertFatigueAnalyticsResponse(BaseModel):
    standard: str = "CBAHI MM.62 / ISMP Alert Fatigue & Silent Pilot Governance"
    total_checks: int
    interruptive_rate_pct: float
    alert_fatigue_reduction_pct: float
    tier_distribution: Dict[str, int]
    action_distribution: Dict[str, int]
    suppression_reasons: Dict[str, int]
    top_10_pairs: List[TopAlertPairMetric]
    override_reasons: Dict[str, int]
    feedback_summary: Dict[str, Any]
    avg_latency_ms: float
    shadow_mode_enabled: bool
    shadow_logged_count: int


def _verify_admin_key(provided_key: Optional[str]) -> None:
    """
    Verify `X-SafeDose-Admin-Key` header against `os.environ.get("SAFEDOSE_ADMIN_KEY")`
    using constant-time `hmac.compare_digest` (zero hardcoded secrets).
    """
    configured_secret = os.environ.get("SAFEDOSE_ADMIN_KEY")
    if configured_secret is None or not configured_secret.strip():
        raise HTTPException(
            status_code=503,
            detail="SAFEDOSE_ADMIN_KEY environment variable is not configured on this server.",
        )

    if provided_key is None or not provided_key.strip():
        raise HTTPException(
            status_code=401,
            detail="Missing required X-SafeDose-Admin-Key header.",
        )

    is_valid = hmac.compare_digest(
        provided_key.encode("utf-8"),
        configured_secret.encode("utf-8"),
    )
    if not is_valid:
        raise HTTPException(
            status_code=403,
            detail="Invalid X-SafeDose-Admin-Key header.",
        )


@router.get(
    "/analytics/alert-fatigue",
    response_model=AlertFatigueAnalyticsResponse,
    summary="Live CBAHI-Ready Alert Fatigue & Shadow Mode Telemetry",
)
async def get_alert_fatigue_analytics() -> Dict[str, Any]:
    policy = get_alert_fatigue_engine().get_policy()
    metrics = get_alert_logger().get_analytics(shadow_mode_enabled=policy.shadow_mode_enabled)
    return {
        "standard": "CBAHI MM.62 / ISMP Alert Fatigue & Silent Pilot Governance",
        **metrics,
    }


@router.post(
    "/cds/feedback",
    summary="Record Zero-PII Clinician / Pharmacist Alert Decision",
)
async def post_cds_feedback_v3(payload: CDSFeedbackV3Request) -> Dict[str, Any]:
    logger = get_alert_logger()
    try:
        updated_row = logger.record_feedback(
            action=payload.action,
            override_reason=payload.override_reason,
            log_id=payload.log_id,
            drug_incoming=payload.drug_incoming,
            drug_matched=payload.drug_matched,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "status": "recorded",
        "log_id": int(updated_row["id"]),
        "drug_incoming": updated_row.get("drug_incoming"),
        "drug_matched": updated_row.get("drug_matched"),
        "risk_tier": updated_row.get("risk_tier"),
        "action_taken": updated_row.get("action_taken"),
        "feedback_action": updated_row.get("feedback_action"),
        "override_reason": updated_row.get("override_reason"),
    }


@router.get(
    "/config/thresholds",
    response_model=HospitalPolicyConfig,
    summary="Get Current Hospital Alert Fatigue & Shadow Mode Policy",
)
async def get_hospital_policy_thresholds() -> HospitalPolicyConfig:
    return get_alert_fatigue_engine().get_policy()


@router.put(
    "/config/thresholds",
    response_model=HospitalPolicyConfig,
    summary="Update Hospital Alert Fatigue Thresholds & Shadow Mode (Admin Key Protected)",
)
async def put_hospital_policy_thresholds(
    payload: HospitalPolicyUpdateRequest,
    x_safedose_admin_key: Optional[str] = Header(default=None, alias="X-SafeDose-Admin-Key"),
) -> HospitalPolicyConfig:
    _verify_admin_key(x_safedose_admin_key)
    engine = get_alert_fatigue_engine()
    return engine.update_policy(
        min_poca_threshold=payload.min_poca_threshold,
        min_ml_risk_threshold=payload.min_ml_risk_threshold,
        suppress_cross_route=payload.suppress_cross_route,
        shadow_mode_enabled=payload.shadow_mode_enabled,
    )
