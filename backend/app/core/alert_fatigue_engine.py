"""
Safe-Dose 4.0 Priority 3 — Contextual Alert Fatigue Control Engine
------------------------------------------------------------------
Classifies every candidate LASA collision into one of 4 clinical intervention levels:
  - HARD_STOP    : Tier-4 or context-matched High-Alert (NEVER suppressed under any
                   threshold or cross-route rule).
  - INTERRUPTIVE : Visible warning requiring clinician action with `overrideReasons`.
  - PASSIVE      : Silent/info non-interruptive clinical notice.
  - SUPPRESSED   : Suppressed to prevent alert fatigue, returning an explicit
                   `suppression_reason` (`cross_route_mismatch`, `below_ml_threshold`,
                   `below_poca_threshold`).

Maintains strict cohort isolation between `Tier-1` (regulatory confirmed ISMP/FDA/SFDA),
`Tier-2` (computational POCA/formulary screening), and `Tier-4` (High-Alert Hard-Stop).
Persists `HospitalPolicyConfig` lightweight in `backend/data/hospital_policy.json`.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.config import BACKEND_DIR

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.features import is_high_alert  # noqa: E402

DEFAULT_POLICY_PATH: Path = BACKEND_DIR / "data" / "hospital_policy.json"

InterventionLevel = Literal["HARD_STOP", "INTERRUPTIVE", "PASSIVE", "SUPPRESSED"]
CanonicalRiskTier = Literal["Tier-1", "Tier-2", "Tier-4"]
CdsIndicatorType = Optional[Literal["info", "warning", "critical"]]
RouteGroupType = Literal[
    "systemic_enteral",
    "parenteral",
    "topical_local",
    "ophthalmic_otic",
    "respiratory",
    "rectal_vaginal",
    "unknown",
]

_LOCAL_ROUTE_GROUPS = frozenset(
    {
        "topical_local",
        "ophthalmic_otic",
        "respiratory",
        "rectal_vaginal",
    }
)

# Ordered from most anatomically specific local routes to systemic forms so
# strings like "Ophthalmic Solution" or "Injectable Solution" never misclassify as oral.
_OPHTHALMIC_OTIC_RE = re.compile(
    r"\b(?:ophthalmic|ocular|eye\s+drops?|eye\s+ointment|eye|otic|auricular|ear\s+drops?|ear)\b",
    re.IGNORECASE,
)
_TOPICAL_LOCAL_RE = re.compile(
    r"\b(?:topical|dermal|cutaneous|transdermal|external|cream|ointment|lotion|liniment|shampoo|paste|patch)\b",
    re.IGNORECASE,
)
_RESPIRATORY_RE = re.compile(
    r"\b(?:inhalation|inhaled|inhaler|nebulizer|nebulized|nebuliser|nasal|intranasal)\b",
    re.IGNORECASE,
)
_RECTAL_VAGINAL_RE = re.compile(
    r"\b(?:rectal|vaginal|intravaginal|suppository|suppositories|enema|pessary|pr)\b",
    re.IGNORECASE,
)
_PARENTERAL_RE = re.compile(
    r"\b(?:intravenous|intramuscular|subcutaneous|intrathecal|epidural|intraosseous|"
    r"parenteral|injectable|injection|infusion|iv|im|sc|sq|vial|ampoule|ampule|syringe)\b",
    re.IGNORECASE,
)
_ENTERAL_RE = re.compile(
    r"\b(?:oral|orally|po|enteral|sublingual|sl|buccal|nasogastric|ng|"
    r"tablet|tablets|tab|capsule|capsules|cap|syrup|elixir|chewable|lozenge|odt|pill|pills)\b",
    re.IGNORECASE,
)
_TOPICAL_GEL_RE = re.compile(r"\b(?:gel)\b", re.IGNORECASE)


class HospitalPolicyConfig(BaseModel):
    """Configurable hospital alert-fatigue & silent-pilot policy persisted in JSON."""

    min_poca_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Minimum POCA orthographic/phonetic combined score (0..1) for non-Tier-4 alerts.",
    )
    min_ml_risk_threshold: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Minimum calibrated ML collision probability (0..1) for non-Tier-4 alerts.",
    )
    suppress_cross_route: bool = Field(
        default=True,
        description="Suppress or downgrade non-overlapping administration routes unless Tier-4 Hard-Stop.",
    )
    shadow_mode_enabled: bool = Field(
        default=False,
        description="When True, CDS Hooks runs full detection & logs shadow_mode=1 while returning empty cards.",
    )


@dataclass(frozen=True)
class AlertFatigueDecision:
    """Immutable classification result produced by AlertFatigueEngine."""

    risk_tier: CanonicalRiskTier
    action_taken: InterventionLevel
    suppression_reason: Optional[str]
    cds_indicator: CdsIndicatorType
    requires_override_reason: bool
    incoming_route_group: RouteGroupType
    matched_route_group: RouteGroupType
    cross_route_mismatch: bool
    cross_route_downgraded: bool
    shadow_mode_enabled: bool


def _match_route_blob(blob: str) -> RouteGroupType:
    if not blob:
        return "unknown"
    if _OPHTHALMIC_OTIC_RE.search(blob):
        return "ophthalmic_otic"
    if _TOPICAL_LOCAL_RE.search(blob):
        return "topical_local"
    if _RESPIRATORY_RE.search(blob):
        return "respiratory"
    if _RECTAL_VAGINAL_RE.search(blob):
        return "rectal_vaginal"
    if _PARENTERAL_RE.search(blob):
        return "parenteral"
    if _ENTERAL_RE.search(blob):
        return "systemic_enteral"
    if _TOPICAL_GEL_RE.search(blob):
        return "topical_local"
    return "unknown"


def classify_route_group(
    route: str = "",
    dosage_form: str = "",
    drug_name: str = "",
) -> RouteGroupType:
    """
    Map administration route, dosage form, and optional raw medication string to a
    canonical clinical route family (`unknown` if unspecified).
    """
    explicit_route = _match_route_blob(str(route or "").strip())
    if explicit_route != "unknown":
        return explicit_route

    explicit_form = _match_route_blob(str(dosage_form or "").strip())
    if explicit_form != "unknown":
        return explicit_form

    return _match_route_blob(str(drug_name or "").strip())


def assess_cross_route_mismatch(
    incoming_group: RouteGroupType,
    matched_group: RouteGroupType,
) -> Tuple[bool, Literal["none", "local_vs_other", "enteral_vs_parenteral"]]:
    """
    Evaluate whether two route families are non-overlapping:
      - ("none")                 : Either route is unknown, or both belong to the same family.
      - ("local_vs_other")       : Topical / Ophthalmic / Otic / Respiratory / Rectal-Vaginal
                                   vs Systemic (Oral / IV / Injection) or another local site.
      - ("enteral_vs_parenteral"): Systemic Oral vs Parenteral Injection/Infusion.
    """
    if incoming_group == "unknown" or matched_group == "unknown":
        return False, "none"
    if incoming_group == matched_group:
        return False, "none"
    if incoming_group in _LOCAL_ROUTE_GROUPS or matched_group in _LOCAL_ROUTE_GROUPS:
        return True, "local_vs_other"
    return True, "enteral_vs_parenteral"


class AlertFatigueEngine:
    """Thread-safe contextual alert fatigue classifier backed by `hospital_policy.json`."""

    def __init__(self, policy_path: Optional[Path | str] = None) -> None:
        self._lock = threading.RLock()
        self._policy_path: Path = (
            Path(policy_path).resolve() if policy_path is not None else DEFAULT_POLICY_PATH.resolve()
        )
        self._cached_policy: Optional[HospitalPolicyConfig] = None
        self._cached_mtime_ns: int = -1

    @property
    def policy_path(self) -> Path:
        return self._policy_path

    def set_policy_path(self, policy_path: Optional[Path | str] = None) -> None:
        """Rebind policy JSON file path (used by isolated test fixtures)."""
        with self._lock:
            self._policy_path = (
                Path(policy_path).resolve() if policy_path is not None else DEFAULT_POLICY_PATH.resolve()
            )
            self._cached_policy = None
            self._cached_mtime_ns = -1

    def get_policy(self) -> HospitalPolicyConfig:
        """Load `HospitalPolicyConfig` with sub-microsecond mtime cache coherence."""
        with self._lock:
            try:
                stat = self._policy_path.stat()
                if self._cached_policy is not None and stat.st_mtime_ns == self._cached_mtime_ns:
                    return self._cached_policy.model_copy()
                raw = json.loads(self._policy_path.read_text(encoding="utf-8"))
                cfg = HospitalPolicyConfig(**raw)
                self._cached_policy = cfg
                self._cached_mtime_ns = stat.st_mtime_ns
                return cfg.model_copy()
            except FileNotFoundError:
                default_cfg = HospitalPolicyConfig()
                self._write_policy_locked(default_cfg)
                return default_cfg.model_copy()
            except (OSError, ValueError, TypeError):
                default_cfg = HospitalPolicyConfig()
                self._cached_policy = default_cfg
                return default_cfg.model_copy()

    def _write_policy_locked(self, config: HospitalPolicyConfig) -> HospitalPolicyConfig:
        self._policy_path.parent.mkdir(parents=True, exist_ok=True)
        payload_txt = json.dumps(config.model_dump(), indent=2) + "\n"
        tmp_path = self._policy_path.with_suffix(".json.tmp")
        tmp_path.write_text(payload_txt, encoding="utf-8")
        os.replace(str(tmp_path), str(self._policy_path))
        self._cached_policy = config.model_copy()
        try:
            self._cached_mtime_ns = self._policy_path.stat().st_mtime_ns
        except OSError:
            self._cached_mtime_ns = -1
        return config.model_copy()

    def update_policy(
        self,
        config: Optional[HospitalPolicyConfig] = None,
        *,
        min_poca_threshold: Optional[float] = None,
        min_ml_risk_threshold: Optional[float] = None,
        suppress_cross_route: Optional[bool] = None,
        shadow_mode_enabled: Optional[bool] = None,
    ) -> HospitalPolicyConfig:
        """Atomically persist updated `HospitalPolicyConfig` to `hospital_policy.json`."""
        with self._lock:
            base = config.model_copy() if config is not None else self.get_policy()
            merged = HospitalPolicyConfig(
                min_poca_threshold=(
                    float(min_poca_threshold)
                    if min_poca_threshold is not None
                    else base.min_poca_threshold
                ),
                min_ml_risk_threshold=(
                    float(min_ml_risk_threshold)
                    if min_ml_risk_threshold is not None
                    else base.min_ml_risk_threshold
                ),
                suppress_cross_route=(
                    bool(suppress_cross_route)
                    if suppress_cross_route is not None
                    else base.suppress_cross_route
                ),
                shadow_mode_enabled=(
                    bool(shadow_mode_enabled)
                    if shadow_mode_enabled is not None
                    else base.shadow_mode_enabled
                ),
            )
            return self._write_policy_locked(merged)

    def reset_policy(self) -> HospitalPolicyConfig:
        """Reset `hospital_policy.json` back to factory defaults."""
        with self._lock:
            return self._write_policy_locked(HospitalPolicyConfig())

    def resolve_canonical_tier(
        self,
        *,
        drug_incoming: str,
        drug_matched: str,
        ml_risk_score: float,
        poca_score: float,
        risk_tier: Optional[str] = None,
        tier_num: Optional[int] = None,
        is_tier4_hard_stop: bool = False,
        either_high_alert: bool = False,
        incoming_is_high_alert: bool = False,
    ) -> CanonicalRiskTier:
        """
        Resolve strictly isolated canonical risk tier (`Tier-1`, `Tier-2`, or `Tier-4`).
        Never conflates `Tier-1` (regulatory confirmed) with `Tier-2` (POCA screening).
        """
        raw_t = str(risk_tier or "").strip().upper()
        is_t1 = (tier_num == 1) or (
            raw_t in ("TIER-1", "TIER_1", "TIER 1", "TIER_1_CONFIRMED")
        )

        ha_in = bool(incoming_is_high_alert or is_high_alert(drug_incoming))
        ha_any = bool(either_high_alert or ha_in or is_high_alert(drug_matched))

        is_t4 = bool(
            is_tier4_hard_stop
            or tier_num == 4
            or raw_t in ("TIER-4", "TIER_4", "TIER 4", "TIER_4_HARD_STOP", "CRITICAL_HARD_STOP")
            or (ha_any and (is_t1 or ml_risk_score >= 0.55 or poca_score >= 0.65))
            or (ha_in and (ml_risk_score >= 0.35 or poca_score >= 0.55))
        )
        if is_t4:
            return "Tier-4"
        if is_t1:
            return "Tier-1"
        return "Tier-2"

    def evaluate(
        self,
        *,
        drug_incoming: str,
        drug_matched: str,
        ml_risk_score: float,
        poca_score: float,
        risk_tier: Optional[str] = None,
        tier_num: Optional[int] = None,
        incoming_route: str = "",
        matched_route: str = "",
        incoming_form: str = "",
        matched_form: str = "",
        is_tier4_hard_stop: bool = False,
        either_high_alert: bool = False,
        incoming_is_high_alert: bool = False,
        policy: Optional[HospitalPolicyConfig] = None,
    ) -> AlertFatigueDecision:
        """
        Evaluate a candidate LASA collision and classify it into `HARD_STOP`,
        `INTERRUPTIVE`, `PASSIVE`, or `SUPPRESSED`.
        """
        active_policy = policy if policy is not None else self.get_policy()
        ml_prob = max(0.0, min(1.0, float(ml_risk_score)))
        poca_val = max(0.0, min(1.0, float(poca_score)))

        canonical_tier = self.resolve_canonical_tier(
            drug_incoming=drug_incoming,
            drug_matched=drug_matched,
            ml_risk_score=ml_prob,
            poca_score=poca_val,
            risk_tier=risk_tier,
            tier_num=tier_num,
            is_tier4_hard_stop=is_tier4_hard_stop,
            either_high_alert=either_high_alert,
            incoming_is_high_alert=incoming_is_high_alert,
        )

        in_group = classify_route_group(incoming_route, incoming_form, drug_incoming)
        mat_group = classify_route_group(matched_route, matched_form, drug_matched)
        is_mismatch, mismatch_kind = assess_cross_route_mismatch(in_group, mat_group)

        # 1. CRITICAL SAFETY INVARIANT: Tier-4 Hard-Stop MUST NEVER be suppressed or downgraded.
        if canonical_tier == "Tier-4":
            return AlertFatigueDecision(
                risk_tier="Tier-4",
                action_taken="HARD_STOP",
                suppression_reason=None,
                cds_indicator="critical",
                requires_override_reason=True,
                incoming_route_group=in_group,
                matched_route_group=mat_group,
                cross_route_mismatch=is_mismatch,
                cross_route_downgraded=False,
                shadow_mode_enabled=active_policy.shadow_mode_enabled,
            )

        # 2. Contextual Cross-Route Suppression / Downgrade (non-Tier-4 only).
        cross_route_downgraded = False
        if active_policy.suppress_cross_route and is_mismatch:
            if mismatch_kind == "local_vs_other" or canonical_tier == "Tier-2":
                return AlertFatigueDecision(
                    risk_tier=canonical_tier,
                    action_taken="SUPPRESSED",
                    suppression_reason="cross_route_mismatch",
                    cds_indicator=None,
                    requires_override_reason=False,
                    incoming_route_group=in_group,
                    matched_route_group=mat_group,
                    cross_route_mismatch=True,
                    cross_route_downgraded=False,
                    shadow_mode_enabled=active_policy.shadow_mode_enabled,
                )
            # Tier-1 confirmed pair across Oral vs Parenteral: downgrade interruptive -> passive
            cross_route_downgraded = True

        # 3. Hospital Policy Threshold Filtering (ML probability & POCA score).
        if ml_prob < active_policy.min_ml_risk_threshold:
            return AlertFatigueDecision(
                risk_tier=canonical_tier,
                action_taken="SUPPRESSED",
                suppression_reason="below_ml_threshold",
                cds_indicator=None,
                requires_override_reason=False,
                incoming_route_group=in_group,
                matched_route_group=mat_group,
                cross_route_mismatch=is_mismatch,
                cross_route_downgraded=False,
                shadow_mode_enabled=active_policy.shadow_mode_enabled,
            )

        if poca_val < active_policy.min_poca_threshold:
            return AlertFatigueDecision(
                risk_tier=canonical_tier,
                action_taken="SUPPRESSED",
                suppression_reason="below_poca_threshold",
                cds_indicator=None,
                requires_override_reason=False,
                incoming_route_group=in_group,
                matched_route_group=mat_group,
                cross_route_mismatch=is_mismatch,
                cross_route_downgraded=False,
                shadow_mode_enabled=active_policy.shadow_mode_enabled,
            )

        # 4. Classify remaining clinically actionable alerts into INTERRUPTIVE vs PASSIVE.
        if cross_route_downgraded:
            return AlertFatigueDecision(
                risk_tier=canonical_tier,
                action_taken="PASSIVE",
                suppression_reason=None,
                cds_indicator="info",
                requires_override_reason=False,
                incoming_route_group=in_group,
                matched_route_group=mat_group,
                cross_route_mismatch=True,
                cross_route_downgraded=True,
                shadow_mode_enabled=active_policy.shadow_mode_enabled,
            )

        if canonical_tier == "Tier-1" or ml_prob >= max(0.70, active_policy.min_ml_risk_threshold):
            return AlertFatigueDecision(
                risk_tier=canonical_tier,
                action_taken="INTERRUPTIVE",
                suppression_reason=None,
                cds_indicator="warning",
                requires_override_reason=True,
                incoming_route_group=in_group,
                matched_route_group=mat_group,
                cross_route_mismatch=is_mismatch,
                cross_route_downgraded=False,
                shadow_mode_enabled=active_policy.shadow_mode_enabled,
            )

        return AlertFatigueDecision(
            risk_tier=canonical_tier,
            action_taken="PASSIVE",
            suppression_reason=None,
            cds_indicator="info",
            requires_override_reason=False,
            incoming_route_group=in_group,
            matched_route_group=mat_group,
            cross_route_mismatch=is_mismatch,
            cross_route_downgraded=False,
            shadow_mode_enabled=active_policy.shadow_mode_enabled,
        )


_ENGINE_SINGLETON: Optional[AlertFatigueEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_alert_fatigue_engine() -> AlertFatigueEngine:
    """Return process-wide `AlertFatigueEngine` singleton."""
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        with _ENGINE_LOCK:
            if _ENGINE_SINGLETON is None:
                _ENGINE_SINGLETON = AlertFatigueEngine()
    return _ENGINE_SINGLETON
