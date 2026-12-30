"""
CDS Hooks 2.0 Compliant Medication Safety Endpoints (order-select & order-sign)
-------------------------------------------------------------------------------
Integrates HL7 FHIR R4 MedicationRequest parsing with the 15,000-pair LASA
Master Catalog and the SafeDoseMLEngine (V3.4 Distilled LightGBM + C++ TreeSHAP
+ Neurosymbolic Tier-4 Hard-Stop Guardrail) at < 5ms inference latency.
"""
from __future__ import annotations

import re
import sys
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from app.config import BACKEND_DIR, DB_PATH
from app.db.database import get_connection, init_db

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.features import is_high_alert, strip_strength_and_form  # noqa: E402
from ml.ml_engine import SafeDoseMLEngine, get_ml_engine  # noqa: E402
from scripts.import_15k_lasa import ensure_15k_lasa_imported  # noqa: E402

router = APIRouter(tags=["CDS Hooks 2.0 (Epic / HL7 FHIR R4)"])

CDS_SOURCE_METADATA: Dict[str, str] = {
    "label": "Safe-Dose LASA CDSS (V3.4)",
    "url": "https://safe-dose-330.netlify.app",
}

CDS_PREFETCH_TEMPLATE: Dict[str, str] = {
    "patient": "Patient/{{context.patientId}}",
    "draftOrders": "MedicationRequest?patient={{context.patientId}}&status=active,draft",
}

CDS_SERVICE_DESCRIPTION = (
    "Real-time neurosymbolic LASA collision & Tier-4 Hard-Stop check with TreeSHAP explainability."
)

CDS_OVERRIDE_REASONS: List[Dict[str, str]] = [
    {
        "code": "indication-verified",
        "system": "https://safe-dose-330.netlify.app/fhir/CodeSystem/override-reasons",
        "display": "Clinical indication and patient diagnosis verified against order",
    },
    {
        "code": "dual-clinician-tallman-verified",
        "system": "https://safe-dose-330.netlify.app/fhir/CodeSystem/override-reasons",
        "display": "Independent dual-clinician Tall-Man & barcode verification completed",
    },
    {
        "code": "dose-form-route-confirmed",
        "system": "https://safe-dose-330.netlify.app/fhir/CodeSystem/override-reasons",
        "display": "Strength, dosage form, and administration route confirmed by prescriber",
    },
]

_STRENGTH_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|kg|ml|l|iu|units?|meq|%)"
    r"(?:\s*/\s*\d*(?:\.\d+)?\s*(?:ml|l|mg|g|hr|h))?\b",
    re.IGNORECASE,
)
_FORM_RE = re.compile(
    r"\b(?:injectable\s+solution|oral\s+tablet|oral\s+capsule|oral\s+solution|"
    r"oral\s+suspension|chewable\s+tablet|extended[- ]release\s+tablet|"
    r"delayed[- ]release\s+tablet|tablet|tablets|capsule|capsules|injection|"
    r"injectable|solution|suspension|syrup|cream|ointment|gel|patch|infusion|vial)\b",
    re.IGNORECASE,
)
_ROUTE_RE = re.compile(
    r"\b(?:intravenous|intramuscular|subcutaneous|oral|topical|ophthalmic|"
    r"sublingual|inhalation|intrathecal|nasal|rectal|iv|im|po|sc|sq)\b",
    re.IGNORECASE,
)
_SALT_TOKENS = frozenset(
    {
        "sulfate",
        "sulphate",
        "hydrochloride",
        "hcl",
        "sodium",
        "potassium",
        "tartrate",
        "succinate",
        "mesylate",
        "besylate",
        "citrate",
        "phosphate",
        "acetate",
        "fumarate",
        "maleate",
        "calcium",
        "bromide",
        "chloride",
        "nitrate",
        "dihydrate",
        "monohydrate",
    }
)
_GENERIC_PREFIX_STOP = frozenset({"vitamin", "insulin", "sodium", "potassium", "calcium", "ferrous"})


# Candidate tuple: (partner_name, tier_number, poca_combined_score, tall_man_listed, category)
CandidateTuple = Tuple[str, int, float, bool, str]


class _CdsLasaLookupCache:
    """In-memory O(1) candidate index over the 15,000-pair LASA SQLite catalog (~1.1 MB RAM)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded_db_key: Optional[str] = None
        self._by_drug: Dict[str, List[CandidateTuple]] = {}
        self._by_rxcui: Dict[str, str] = {}

    def ensure_loaded(self, db_path: Path) -> None:
        resolved = Path(db_path).resolve()
        key = str(resolved)
        if self._loaded_db_key == key and self._by_drug:
            return
        with self._lock:
            if self._loaded_db_key == key and self._by_drug:
                return
            if not resolved.exists():
                init_db(resolved)
                ensure_15k_lasa_imported(resolved)
            conn = get_connection(resolved)
            try:
                table_exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lasa_pairs'"
                ).fetchone()
                if not table_exists:
                    conn.close()
                    init_db(resolved)
                    ensure_15k_lasa_imported(resolved)
                    conn = get_connection(resolved)

                rows = conn.execute(
                    "SELECT drug_a, drug_b, drug_a_normalized, drug_b_normalized, "
                    "evidence_tier, poca_combined_score, tall_man_listed, category, "
                    "rxcui_a, rxcui_b FROM lasa_pairs"
                ).fetchall()
            finally:
                conn.close()

            raw_buckets: Dict[str, List[CandidateTuple]] = defaultdict(list)
            rxcui_map: Dict[str, str] = {}

            for r in rows:
                drug_a = str(r["drug_a"]).strip()
                drug_b = str(r["drug_b"]).strip()
                norm_a = str(r["drug_a_normalized"]).strip().lower()
                norm_b = str(r["drug_b_normalized"]).strip().lower()
                tier_num = 1 if str(r["evidence_tier"]).startswith("Tier 1") else 2
                poca = float(r["poca_combined_score"] or 0.0)
                tml = bool(r["tall_man_listed"])
                cat = str(r["category"] or "")

                if norm_a and norm_b and norm_a != norm_b:
                    raw_buckets[norm_a].append((drug_b, tier_num, poca, tml, cat))
                    raw_buckets[norm_b].append((drug_a, tier_num, poca, tml, cat))

                rxcui_a = str(r["rxcui_a"] or "").strip()
                rxcui_b = str(r["rxcui_b"] or "").strip()
                if rxcui_a and norm_a:
                    rxcui_map[rxcui_a] = norm_a
                if rxcui_b and norm_b:
                    rxcui_map[rxcui_b] = norm_b

            ha_memo: Dict[str, bool] = {}

            def _partner_ha(name: str) -> bool:
                low = name.lower()
                res = ha_memo.get(low)
                if res is None:
                    res = bool(is_high_alert(name))
                    ha_memo[low] = res
                return res

            compact_index: Dict[str, List[CandidateTuple]] = {}
            for norm_key, cands in raw_buckets.items():
                # Deduplicate partners keeping highest priority (Tier-1 + High-Alert first, then Tier-1, then POCA)
                dedup: Dict[str, CandidateTuple] = {}
                for cand in cands:
                    p_key = cand[0].strip().lower()
                    prev = dedup.get(p_key)
                    if prev is None or (cand[1] < prev[1]) or (cand[1] == prev[1] and cand[2] > prev[2]):
                        dedup[p_key] = cand

                ranked = sorted(
                    dedup.values(),
                    key=lambda item: (
                        0
                        if (item[1] == 1 and _partner_ha(item[0]))
                        else (1 if item[1] == 1 else (2 if _partner_ha(item[0]) else 3)),
                        -item[2],
                    ),
                )
                compact_index[norm_key] = ranked[:3]

            self._by_drug = compact_index
            self._by_rxcui = rxcui_map
            self._loaded_db_key = key

    def lookup_candidates(
        self,
        db_path: Path,
        raw_drug_name: str,
        rxcui: str = "",
    ) -> Tuple[str, List[CandidateTuple]]:
        """Return (clean_core_name, top_candidates) in O(1) time."""
        self.ensure_loaded(db_path)
        core = strip_strength_and_form(raw_drug_name).strip()
        if not core:
            core = raw_drug_name.strip()
        norm_full = re.sub(r"\s+", " ", core.lower()).strip()

        keys_to_try: List[str] = []
        if norm_full:
            keys_to_try.append(norm_full)

        # Strip pharmaceutical salt words if multi-token (e.g. "vinblastine sulfate" -> "vinblastine")
        tokens = [t for t in re.split(r"[\s/\-,()]+", norm_full) if t]
        non_salt = [t for t in tokens if t not in _SALT_TOKENS]
        if non_salt:
            salt_stripped = " ".join(non_salt)
            if salt_stripped not in keys_to_try:
                keys_to_try.append(salt_stripped)
            first_tok = non_salt[0]
            if len(first_tok) >= 5 and first_tok not in _GENERIC_PREFIX_STOP and first_tok not in keys_to_try:
                keys_to_try.append(first_tok)

        if rxcui and rxcui in self._by_rxcui:
            rx_norm = self._by_rxcui[rxcui]
            if rx_norm not in keys_to_try:
                keys_to_try.append(rx_norm)

        merged: List[CandidateTuple] = []
        seen_partners = set()
        resolved_core = non_salt[0].capitalize() if len(non_salt) == 1 else (core or raw_drug_name)

        for k in keys_to_try:
            for cand in self._by_drug.get(k, ()):
                p_low = cand[0].strip().lower()
                if p_low == norm_full or (non_salt and p_low == " ".join(non_salt)):
                    continue
                if p_low in seen_partners:
                    continue
                seen_partners.add(p_low)
                merged.append(cand)
                if len(merged) >= 3:
                    return resolved_core, merged

        return resolved_core, merged


_LASA_CACHE = _CdsLasaLookupCache()


def warm_cds_lasa_index(db_path: Optional[Path] = None) -> None:
    """Pre-warm the 15K LASA candidate lookup cache during FastAPI startup."""
    _LASA_CACHE.ensure_loaded(Path(db_path) if db_path is not None else DB_PATH)


# --- Pydantic Models for Strict CDS Hooks 2.0 Request & Response ---


class CDSHookServiceDescriptor(BaseModel):
    id: str
    hook: str
    title: str
    description: str
    prefetch: Dict[str, str]


class CDSDiscoveryResponse(BaseModel):
    services: List[CDSHookServiceDescriptor]


class CDSHookRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    hook: str = Field(..., description="CDS Hooks hook name ('order-select' or 'order-sign')")
    hookInstance: str = Field(..., description="UUID/identifier for this hook invocation")
    fhirServer: Optional[str] = Field(default=None, description="Base FHIR R4 server URL")
    context: Dict[str, Any] = Field(default_factory=dict, description="Hook-specific context object")
    prefetch: Optional[Dict[str, Any]] = Field(default=None, description="Prefetched FHIR R4 resources")


class CDSCoding(BaseModel):
    code: str
    system: str
    display: str


class CDSSource(BaseModel):
    label: str
    url: Optional[str] = None


class CDSCard(BaseModel):
    uuid: str
    summary: str = Field(..., max_length=140)
    detail: str
    indicator: Literal["info", "warning", "critical"]
    source: CDSSource
    overrideReasons: Optional[List[CDSCoding]] = None


class CDSHookResponse(BaseModel):
    cards: List[CDSCard]


# --- FHIR R4 MedicationRequest Extraction ---


class ExtractedFhirOrder(BaseModel):
    resource_id: str
    drug_name: str
    rxcui: str = ""
    strength: str = ""
    dosage_form: str = ""
    route: str = ""


def _extract_codeable_text(concept: Any) -> Tuple[str, str]:
    """Extract (display_text, rxnorm_or_primary_code) from a FHIR CodeableConcept."""
    if not isinstance(concept, dict):
        return ("", "")
    text = str(concept.get("text") or "").strip()
    codings = concept.get("coding")
    best_display = ""
    best_code = ""
    if isinstance(codings, list):
        for c in codings:
            if not isinstance(c, dict):
                continue
            disp = str(c.get("display") or "").strip()
            code = str(c.get("code") or "").strip()
            sys_url = str(c.get("system") or "").lower()
            if "rxnorm" in sys_url and code:
                best_code = code
                if disp:
                    best_display = disp
                    break
            if not best_display and disp:
                best_display = disp
            if not best_code and code:
                best_code = code
    return (text or best_display, best_code)


def _index_medications_from_bundle(entries: List[Any]) -> Dict[str, Dict[str, Any]]:
    med_map: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        res = entry.get("resource") if isinstance(entry, dict) and "resource" in entry else entry
        if isinstance(res, dict) and res.get("resourceType") == "Medication":
            mid = str(res.get("id") or "").strip()
            if mid:
                med_map[mid] = res
                med_map[f"Medication/{mid}"] = res
                med_map[f"#{mid}"] = res
    return med_map


def _parse_medication_request(
    res: Dict[str, Any],
    bundle_meds: Dict[str, Dict[str, Any]],
) -> Optional[ExtractedFhirOrder]:
    if res.get("resourceType") != "MedicationRequest":
        return None

    res_id = str(res.get("id") or uuid.uuid4().hex[:8]).strip()
    contained_meds: Dict[str, Dict[str, Any]] = dict(bundle_meds)
    for c in res.get("contained") or []:
        if isinstance(c, dict) and c.get("resourceType") == "Medication":
            cid = str(c.get("id") or "").strip().lstrip("#")
            if cid:
                contained_meds[cid] = c
                contained_meds[f"#{cid}"] = c
                contained_meds[f"Medication/{cid}"] = c

    drug_name = ""
    rxcui = ""
    strength = ""
    dosage_form = ""
    route = ""

    # 1. medicationCodeableConcept
    if "medicationCodeableConcept" in res:
        drug_name, rxcui = _extract_codeable_text(res.get("medicationCodeableConcept"))

    # 2. medicationReference -> contained or bundle Medication, or reference.display
    if not drug_name and isinstance(res.get("medicationReference"), dict):
        med_ref = res["medicationReference"]
        ref_key = str(med_ref.get("reference") or "").strip()
        med_obj = contained_meds.get(ref_key) or contained_meds.get(ref_key.lstrip("#"))
        if isinstance(med_obj, dict):
            drug_name, rxcui = _extract_codeable_text(med_obj.get("code"))
            form_txt, _ = _extract_codeable_text(med_obj.get("form"))
            if form_txt:
                dosage_form = form_txt
            for ing in med_obj.get("ingredient") or []:
                if isinstance(ing, dict) and isinstance(ing.get("strength"), dict):
                    num = ing["strength"].get("numerator") or {}
                    den = ing["strength"].get("denominator") or {}
                    if isinstance(num, dict) and num.get("value") is not None:
                        s_val = f"{num.get('value')} {num.get('unit') or num.get('code') or ''}".strip()
                        if isinstance(den, dict) and den.get("value") not in (None, 1):
                            d_val = f"{den.get('value')} {den.get('unit') or den.get('code') or ''}".strip()
                            s_val = f"{s_val}/{d_val}"
                        strength = s_val
                        break
        if not drug_name:
            drug_name = str(med_ref.get("display") or "").strip()

    if not drug_name:
        return None

    # 3. dosageInstruction (strength/doseQuantity, route, free-text sig)
    dosage_list = res.get("dosageInstruction")
    if isinstance(dosage_list, list):
        for d_inst in dosage_list:
            if not isinstance(d_inst, dict):
                continue
            if not route and isinstance(d_inst.get("route"), dict):
                route_txt, _ = _extract_codeable_text(d_inst.get("route"))
                if route_txt:
                    route = route_txt
            if not strength and isinstance(d_inst.get("doseAndRate"), list):
                for dr in d_inst["doseAndRate"]:
                    if isinstance(dr, dict) and isinstance(dr.get("doseQuantity"), dict):
                        dq = dr["doseQuantity"]
                        if dq.get("value") is not None:
                            strength = f"{dq.get('value')} {dq.get('unit') or dq.get('code') or ''}".strip()
                            break
            sig_text = str(d_inst.get("text") or "").strip()
            if sig_text:
                if not strength:
                    m_s = _STRENGTH_RE.search(sig_text)
                    if m_s:
                        strength = m_s.group(0).strip()
                if not route:
                    m_r = _ROUTE_RE.search(sig_text)
                    if m_r:
                        route = m_r.group(0).strip()
                if not dosage_form:
                    m_f = _FORM_RE.search(sig_text)
                    if m_f:
                        dosage_form = m_f.group(0).strip()

    # 4. Fallback regex extraction from full medication display string
    if not strength:
        m_s = _STRENGTH_RE.search(drug_name)
        if m_s:
            strength = m_s.group(0).strip()
    if not dosage_form:
        m_f = _FORM_RE.search(drug_name)
        if m_f:
            dosage_form = m_f.group(0).strip()
    if not route:
        m_r = _ROUTE_RE.search(drug_name)
        if m_r:
            route = m_r.group(0).strip()

    return ExtractedFhirOrder(
        resource_id=res_id,
        drug_name=drug_name,
        rxcui=rxcui,
        strength=strength,
        dosage_form=dosage_form,
        route=route,
    )


def _collect_orders_from_container(container: Any) -> List[ExtractedFhirOrder]:
    if not isinstance(container, dict):
        return []
    if container.get("resourceType") == "MedicationRequest":
        parsed = _parse_medication_request(container, {})
        return [parsed] if parsed else []
    entries = container.get("entry")
    if not isinstance(entries, list):
        return []
    bundle_meds = _index_medications_from_bundle(entries)
    orders: List[ExtractedFhirOrder] = []
    for item in entries:
        res = item.get("resource") if isinstance(item, dict) and "resource" in item else item
        if isinstance(res, dict):
            parsed = _parse_medication_request(res, bundle_meds)
            if parsed is not None:
                orders.append(parsed)
    return orders


def extract_fhir_orders(payload: CDSHookRequest) -> Tuple[List[ExtractedFhirOrder], List[ExtractedFhirOrder]]:
    """
    Extract (target_orders_to_evaluate, all_context_and_prefetch_orders) from a CDS Hooks 2.0 request.
    """
    ctx = payload.context or {}
    pref = payload.prefetch or {}

    ctx_orders = _collect_orders_from_container(ctx.get("draftOrders"))
    pref_orders = _collect_orders_from_container(pref.get("draftOrders"))
    if not pref_orders and "medications" in pref:
        pref_orders = _collect_orders_from_container(pref.get("medications"))

    # Optional order-select `selections` filtering (e.g. ["MedicationRequest/medreq-1"])
    selections = ctx.get("selections")
    selected_ids = set()
    if isinstance(selections, list) and selections:
        for s in selections:
            s_str = str(s or "").strip()
            if "/" in s_str:
                selected_ids.add(s_str.split("/", 1)[1])
            elif s_str:
                selected_ids.add(s_str)

    primary_source = ctx_orders if ctx_orders else pref_orders
    if selected_ids and primary_source:
        filtered = [o for o in primary_source if o.resource_id in selected_ids]
        target_orders = filtered if filtered else primary_source
    else:
        target_orders = primary_source

    # Deduplicate target orders and build combined active/draft profile list
    dedup_targets: List[ExtractedFhirOrder] = []
    seen_target_keys = set()
    for o in target_orders:
        key = (o.resource_id, o.drug_name.lower())
        if key not in seen_target_keys:
            seen_target_keys.add(key)
            dedup_targets.append(o)

    all_orders: List[ExtractedFhirOrder] = list(dedup_targets)
    seen_all_names = {o.drug_name.lower() for o in dedup_targets}
    for o in [*ctx_orders, *pref_orders]:
        if o.drug_name.lower() not in seen_all_names:
            seen_all_names.add(o.drug_name.lower())
            all_orders.append(o)

    return dedup_targets, all_orders


# --- Card Formatting & Risk Classification ---


def _clamp_summary(text: str, max_len: int = 140) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def _classify_cds_indicator(
    pred: Dict[str, Any],
    tier_num: int,
    db_poca: float,
    ordered_is_ha: bool,
) -> Optional[Literal["info", "warning", "critical"]]:
    """
    Map V3.4 Neurosymbolic Guardrail, LightGBM calibrated probability, and 15K LASA tier
    to CDS Hooks 2.0 indicator ('critical', 'warning', 'info', or None for safe orders).
    """
    prob = float(pred.get("calibrated_probability", 0.0))
    guardrail = bool(pred.get("guardrail_triggered", False))
    action = str(pred.get("clinical_action", ""))
    either_ha = bool(pred.get("either_high_alert", False)) or ordered_is_ha

    if guardrail or action == "CRITICAL_HARD_STOP" or (either_ha and (tier_num == 1 or prob >= 0.55)):
        return "critical"

    if tier_num == 1 or prob >= 0.70 or action == "INTERRUPTIVE_DUAL_VERIFY":
        return "warning"

    if prob >= 0.60 and db_poca >= 0.72:
        return "info"

    return None


def _build_cds_card(
    *,
    hook: str,
    order: ExtractedFhirOrder,
    pred: Dict[str, Any],
    indicator: Literal["info", "warning", "critical"],
    tier_num: int,
) -> CDSCard:
    tml = pred.get("tall_man_pair") or {}
    tml_a = str(tml.get("drug_a_tml") or pred["drug_a"])
    tml_b = str(tml.get("drug_b_tml") or pred["drug_b"])
    prob_pct = float(pred.get("calibrated_probability_pct", 0.0))

    if indicator == "critical":
        raw_summary = (
            f"TIER-4 HARD STOP: {tml_a} vs {tml_b} LASA risk ({prob_pct:.1f}%) — Dual verify required"
        )
    elif indicator == "warning":
        tier_tag = "Tier-1, " if tier_num == 1 else ""
        raw_summary = (
            f"LASA WARNING: {tml_a} confusable with {tml_b} ({tier_tag}{prob_pct:.1f}%) — Verify indication"
        )
    else:
        raw_summary = f"LASA Notice: Verify Tall-Man label & strength for {tml_a} vs {tml_b} ({prob_pct:.1f}%)"

    order_ctx_parts = [f"**Ordered**: `{order.drug_name}`"]
    if order.strength:
        order_ctx_parts.append(f"**Strength**: `{order.strength}`")
    if order.dosage_form:
        order_ctx_parts.append(f"**Form**: `{order.dosage_form}`")
    if order.route:
        order_ctx_parts.append(f"**Route**: `{order.route}`")
    order_ctx_line = " | ".join(order_ctx_parts)

    tier_badge = (
        "Tier 1 — Regulatory Confirmed (ISMP/FDA)"
        if tier_num == 1
        else "Tier 2 — POCA Computational Screening"
    )
    poca = pred.get("poca_scores") or {}
    drivers = (pred.get("top_shap_drivers") or [])[:3]
    shap_bullets = "\n".join(
        f"- **{d.get('label_en', d.get('feature'))}**: `{d.get('feature_value')}` "
        f"(TreeSHAP `{d.get('shap_value'):+.3f}`, impact `{d.get('impact_pct'):+.1f}%`)"
        for d in drivers
    )

    detail_md = (
        f"### Tall-Man Distinction: **{tml_a}** vs **{tml_b}**\n"
        f"{order_ctx_line} *(Hook: `{hook}`)*\n\n"
        f"- **Collision Risk**: `{prob_pct:.1f}%` (`{pred.get('clinical_action')}`) | **Catalog**: {tier_badge}\n"
        f"- **POCA Similarity**: Combined `{poca.get('combined', 0.0):.2f}` "
        f"(Ortho `{poca.get('orthographic', 0.0):.2f}`, Phonetic `{poca.get('phonetic', 0.0):.2f}`)\n"
        f"- **Clinical Action**: {pred.get('guidance_en', '')}\n\n"
        f"**Top TreeSHAP Attribution Drivers (V3.4 LightGBM):**\n{shap_bullets}"
    )

    override_reasons = (
        [CDSCoding(**item) for item in CDS_OVERRIDE_REASONS]
        if indicator in ("critical", "warning")
        else None
    )

    return CDSCard(
        uuid=str(uuid.uuid4()),
        summary=_clamp_summary(raw_summary, 140),
        detail=detail_md,
        indicator=indicator,
        source=CDSSource(**CDS_SOURCE_METADATA),
        overrideReasons=override_reasons,
    )


def _evaluate_cds_lasa_request(
    payload: CDSHookRequest,
    db_path: Path,
    ml_engine: SafeDoseMLEngine,
) -> Tuple[CDSHookResponse, float]:
    t0 = time.perf_counter()
    hook_name = (payload.hook or "").strip()
    if hook_name not in ("order-select", "order-sign"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported CDS Hook '{hook_name}'. Expected 'order-select' or 'order-sign'.",
        )

    target_orders, all_orders = extract_fhir_orders(payload)
    if not target_orders:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return CDSHookResponse(cards=[]), elapsed_ms

    cards: List[CDSCard] = []

    for order in target_orders:
        core_name, db_candidates = _LASA_CACHE.lookup_candidates(
            db_path=db_path,
            raw_drug_name=order.drug_name,
            rxcui=order.rxcui,
        )
        ordered_is_ha = bool(is_high_alert(core_name) or is_high_alert(order.drug_name))

        # Also check live cross-order collisions inside the patient's active/draft FHIR profile
        candidate_list: List[CandidateTuple] = list(db_candidates)
        core_low = core_name.lower()
        existing_partners = {c[0].lower() for c in candidate_list}
        for other in all_orders:
            other_core = strip_strength_and_form(other.drug_name).strip() or other.drug_name.strip()
            other_low = other_core.lower()
            if other_low and other_low != core_low and other_low not in existing_partners:
                if fuzz.ratio(core_low, other_low) >= 58.0:
                    candidate_list.insert(0, (other_core, 1, 0.80, False, "Profile-Collision"))
                    existing_partners.add(other_low)

        if not candidate_list:
            continue

        best_match: Optional[Tuple[Literal["info", "warning", "critical"], Dict[str, Any], int]] = None
        severity_rank = {"critical": 3, "warning": 2, "info": 1}

        screened = 0
        for partner_name, tier_num, db_poca, _tml, _cat in candidate_list:
            partner_is_ha = bool(is_high_alert(partner_name))
            # Fast zero-fatigue pre-gate: skip low-POCA non-high-alert Tier-2 pairs (< 0.05ms path)
            if tier_num == 2 and not ordered_is_ha and not partner_is_ha and db_poca < 0.68:
                continue

            pred = ml_engine.predict_pair(drug_a=core_name, drug_b=partner_name)
            screened += 1

            indicator = _classify_cds_indicator(
                pred=pred,
                tier_num=tier_num,
                db_poca=db_poca,
                ordered_is_ha=ordered_is_ha,
            )
            if indicator is not None:
                if best_match is None or severity_rank[indicator] > severity_rank[best_match[0]]:
                    best_match = (indicator, pred, tier_num)
                if indicator == "critical":
                    break

            if screened >= 2:
                break

        if best_match is not None:
            ind, pred_res, t_num = best_match
            cards.append(
                _build_cds_card(
                    hook=hook_name,
                    order=order,
                    pred=pred_res,
                    indicator=ind,
                    tier_num=t_num,
                )
            )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return CDSHookResponse(cards=cards), elapsed_ms


# --- FastAPI Endpoints ---


@router.get("/cds-services", response_model=CDSDiscoveryResponse)
async def get_cds_services_discovery() -> CDSDiscoveryResponse:
    """CDS Hooks 2.0 Discovery Endpoint for Epic on FHIR & CDS Hooks Sandbox."""
    return CDSDiscoveryResponse(
        services=[
            CDSHookServiceDescriptor(
                id="safedose-lasa-check",
                hook="order-select",
                title="Safe-Dose LASA Medication Safety Check",
                description=CDS_SERVICE_DESCRIPTION,
                prefetch=dict(CDS_PREFETCH_TEMPLATE),
            ),
            CDSHookServiceDescriptor(
                id="safedose-lasa-sign",
                hook="order-sign",
                title="Safe-Dose LASA Medication Safety Check",
                description=CDS_SERVICE_DESCRIPTION,
                prefetch=dict(CDS_PREFETCH_TEMPLATE),
            ),
        ]
    )


@router.post(
    "/cds-services/safedose-lasa-check",
    response_model=CDSHookResponse,
    response_model_exclude_none=True,
)
@router.post(
    "/cds-services/safedose-lasa-sign",
    response_model=CDSHookResponse,
    response_model_exclude_none=True,
)
async def post_safedose_lasa_cds_hook(
    payload: CDSHookRequest,
    request: Request,
    response: Response,
) -> CDSHookResponse:
    """Evaluate order-select and order-sign FHIR R4 MedicationRequest bundles in < 5ms."""
    db_path = Path(getattr(request.app.state, "db_path", None) or DB_PATH)
    ml_engine: SafeDoseMLEngine = getattr(request.app.state, "ml_v34", None) or get_ml_engine()
    cds_resp, elapsed_ms = _evaluate_cds_lasa_request(
        payload=payload,
        db_path=db_path,
        ml_engine=ml_engine,
    )
    response.headers["X-SafeDose-Inference-Ms"] = f"{elapsed_ms:.3f}"
    return cds_resp
