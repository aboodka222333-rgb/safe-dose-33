"""
Hybrid Saudi FDA (SFDA) + 15,000-Pair Catalog + V3.4 ML LASA Matcher
--------------------------------------------------------------------
Given a scanned SFDA drug (resolved via GS1 GTIN-14 or SFDA registration number),
identifies Look-Alike Sound-Alike (LASA) collisions across BOTH:
  1. The 15,000-pair LASA Master Catalog (`_LASA_CACHE`), preserving strict
     isolation between Tier-1 ISMP/FDA confirmed pairs and Tier-2 FDA POCA
     screening pairs (zero evaluation mixing).
  2. Registered Saudi-market SFDA bilingual (EN/AR) formulary candidates from
     `SFDAFormularyStore`.

Scores candidates in one vectorized C++ LightGBM batch via the `SafeDoseMLEngine`
V3.4 singleton (< 5ms warm median latency), attaching calibrated risk probabilities,
native C++ TreeSHAP bilingual attributions, Tall-Man diffs, contextual metadata
checks (`same_dosage_form`, `same_route`, `same_strength`), and Neurosymbolic
Tier-4 Hard-Stop clinical guardrails.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from rapidfuzz import fuzz

_ML_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _ML_DIR.parent

if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import DB_PATH  # noqa: E402
from app.db.sfda_store import SFDAFormularyStore, get_sfda_store  # noqa: E402
from app.routes.cds_hooks import _LASA_CACHE  # noqa: E402
from ml.features import (  # noqa: E402
    compute_tfidf_cosines,
    extract_pair_features,
    generate_tall_man_pair,
    is_high_alert,
)
from ml.ml_engine import (  # noqa: E402
    SafeDoseMLEngine,
    _classify_poca_tier,
    _resolve_clinical_action,
    get_ml_engine,
)
from scripts.ingest_sfda_formulary import normalize_english  # noqa: E402

RISK_TIER_PRIORITY: Dict[str, int] = {
    "TIER_4_HARD_STOP": 0,
    "TIER_1_CONFIRMED": 1,
    "ML_HIGH_RISK": 2,
    "TIER_2_SCREENING": 3,
    "LOW_RISK": 4,
}

# Published ISMP / Saudi FDA (SFDA) Medication Safety Bulletin confirmed brand/generic LASA pairs
_SFDA_CONFIRMED_LASA_PAIRS_LIST: Tuple[Tuple[str, str], ...] = (
    ("losec", "lasix"),
    ("amaryl", "reminyl"),
    ("lamisil", "lamictal"),
    ("celebrex", "celexa"),
    ("plavix", "pradaxa"),
    ("humalog", "humulin"),
    ("vinblastine", "vincristine"),
    ("hydralazine", "hydroxyzine"),
    ("glipizide", "glyburide"),
    ("ciprobay", "cipralex"),
    ("concor", "coversyl"),
    ("voltaren", "valsartan"),
    ("augmentin", "amoxil"),
    ("panadol", "pantoloc"),
    ("glucophage", "glucovance"),
    ("lipitor", "liptruzet"),
    ("nexium", "norvasc"),
    ("euthyrox", "eucarbon"),
    ("lantus", "luvox"),
    ("coumadin", "kemadrin"),
    ("morphine", "hydromorphone"),
    ("zyrtec", "zantac"),
)

_SFDA_CONFIRMED_LASA_PAIRS: frozenset[Tuple[str, str]] = frozenset(
    tuple(sorted((a, b)))  # type: ignore[misc]
    for a, b in _SFDA_CONFIRMED_LASA_PAIRS_LIST
)

_SFDA_CONFIRMED_PARTNERS_MAP: Dict[str, List[str]] = {}
for _a, _b in _SFDA_CONFIRMED_LASA_PAIRS_LIST:
    _SFDA_CONFIRMED_PARTNERS_MAP.setdefault(_a, []).append(_b)
    _SFDA_CONFIRMED_PARTNERS_MAP.setdefault(_b, []).append(_a)

_ROUTE_SYNONYMS: Dict[str, str] = {
    "po": "oral",
    "oral": "oral",
    "iv": "intravenous",
    "intravenous": "intravenous",
    "im": "intramuscular",
    "intramuscular": "intramuscular",
    "sc": "subcutaneous",
    "sq": "subcutaneous",
    "subcutaneous": "subcutaneous",
}

_SPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[\s/\-,()]+")
_STRENGTH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mcg|ug|mg|g|ml|%|iu|units)?")

# Exact 24-feature schema matching `backend/ml/train_v40_saudi_contextual_beast.py`
V40_FEATURE_NAMES: Tuple[str, ...] = (
    "v34_ml_prob",
    "v34_tier4_hard_stop",
    "v34_shap_pos_sum",
    "v34_shap_neg_sum",
    "has_sfda_both",
    "same_dosage_form",
    "same_route_group",
    "cross_route_incompatible",
    "same_strength",
    "strength_ratio",
    "same_atc_prefix3",
    "either_high_alert",
    "sci_fuzz_ratio",
    "sci_partial_ratio",
    "saudi_trade_ratio",
    "saudi_trade_partial",
    "saudi_arabic_ratio",
    "same_first_3_chars",
    "same_last_3_chars",
    "sci_len_diff",
    "trade_len_diff",
    "v34_cross_route_adjusted",
    "v34_context_boosted",
    "max_v34_or_saudi_trade",
)

_V40_ROUTE_GROUPS: Dict[str, str] = {
    "oral": "systemic_enteral",
    "po": "systemic_enteral",
    "sublingual": "systemic_enteral",
    "buccal": "systemic_enteral",
    "iv": "parenteral",
    "intravenous": "parenteral",
    "im": "parenteral",
    "intramuscular": "parenteral",
    "sc": "parenteral",
    "subcutaneous": "parenteral",
    "injection": "parenteral",
    "infusion": "parenteral",
    "topical": "topical_local",
    "dermal": "topical_local",
    "cutaneous": "topical_local",
    "ophthalmic": "ophthalmic_otic",
    "eye": "ophthalmic_otic",
    "otic": "ophthalmic_otic",
    "ear": "ophthalmic_otic",
    "nasal": "respiratory",
    "inhalation": "respiratory",
    "rectal": "rectal_vaginal",
    "vaginal": "rectal_vaginal",
}

_V40_HIGH_ALERT_TOKENS: Tuple[str, ...] = (
    "vinblastine", "vincristine", "methotrexate", "cisplatin", "doxorubicin", "paclitaxel",
    "insulin", "heparin", "enoxaparin", "warfarin", "rivaroxaban", "apixaban", "dabigatran",
    "morphine", "fentanyl", "oxycodone", "hydromorphone", "potassium chloride", "magnesium sulfate",
    "epinephrine", "norepinephrine", "amiodarone", "digoxin", "propofol", "midazolam",
    "glipizide", "glyburide", "glibenclamide", "glimepiride", "oxytocin",
)

_V40_MODEL_PATH = _BACKEND_DIR / "models" / "v40_saudi_contextual_lgbm.txt"
_V40_BOOSTER_LOCK = threading.Lock()
_V40_BOOSTER_LOADED = False
_V40_BOOSTER: Optional[lgb.Booster] = None


def _get_v40_contextual_booster(model_path: Optional[Path] = None) -> Optional[lgb.Booster]:
    """Thread-safe lightweight loader for V4.0 Stage-2 LightGBM Booster (graceful V3.4 fallback if missing)."""
    global _V40_BOOSTER_LOADED, _V40_BOOSTER
    if model_path is not None:
        resolved = Path(model_path)
        if not resolved.is_file():
            return None
        try:
            return lgb.Booster(model_file=str(resolved))
        except Exception:
            return None

    if _V40_BOOSTER_LOADED:
        return _V40_BOOSTER
    with _V40_BOOSTER_LOCK:
        if not _V40_BOOSTER_LOADED:
            if _V40_MODEL_PATH.is_file():
                try:
                    _V40_BOOSTER = lgb.Booster(model_file=str(_V40_MODEL_PATH))
                except Exception:
                    _V40_BOOSTER = None
            else:
                _V40_BOOSTER = None
            _V40_BOOSTER_LOADED = True
    return _V40_BOOSTER


def _v40_extract_route_group(route: Any, form: Any) -> str:
    blob = f"{route or ''} {form or ''}".lower()
    for key, grp in _V40_ROUTE_GROUPS.items():
        if key in blob:
            return grp
    return "unknown"


def _v40_extract_strength_mg(strength: Any) -> float:
    m = _STRENGTH_RE.search(str(strength or "").lower())
    if not m:
        return -1.0
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit in ("mcg", "ug"):
        return val / 1000.0
    if unit == "g":
        return val * 1000.0
    return val


def _build_v40_contextual_row(
    scanned_drug: Dict[str, Any],
    cand: Dict[str, Any],
    v34_prob: float,
    v34_tier4: bool,
    top_shap_drivers: List[Dict[str, Any]],
) -> np.ndarray:
    """Build exact 24-dim Stage-2 feature vector matching `FEATURE_NAMES` in `train_v40_saudi_contextual_beast.py`."""
    drug_a = str(scanned_drug.get("scientific_name") or scanned_drug.get("trade_name_en") or "")
    drug_b = str(cand.get("partner_scientific") or cand.get("partner_name_en") or "")

    shap_pos_sum = sum(max(0.0, float(d.get("shap_value", 0.0))) for d in top_shap_drivers)
    shap_neg_sum = sum(min(0.0, float(d.get("shap_value", 0.0))) for d in top_shap_drivers)

    sfda_b = cand.get("sfda_drug") if cand.get("has_sfda_record") else None

    trade_a = _canon_meta(scanned_drug.get("trade_name_en") or drug_a)
    trade_b = _canon_meta(cand.get("partner_name_en") or drug_b)
    ar_a = _canon_meta(scanned_drug.get("trade_name_ar") or "")
    ar_b = _canon_meta(cand.get("partner_name_ar") or "")

    form_a = _canon_meta(scanned_drug.get("dosage_form") or "")
    form_b = _canon_meta(cand.get("dosage_form") or "")
    route_a = _v40_extract_route_group(scanned_drug.get("route", ""), form_a)
    route_b = _v40_extract_route_group(cand.get("route", ""), form_b)

    str_a = _v40_extract_strength_mg(scanned_drug.get("strength", ""))
    str_b = _v40_extract_strength_mg(cand.get("strength", ""))
    atc_a = _canon_meta(scanned_drug.get("atc_code") or "")
    atc_b = _canon_meta((sfda_b.get("atc_code") if isinstance(sfda_b, dict) else None) or cand.get("atc_code") or "")

    has_sfda_both = 1.0 if bool(cand.get("has_sfda_record")) else 0.0
    same_form = 1.0 if (form_a and form_b and form_a == form_b) else 0.0
    same_route = 1.0 if (route_a != "unknown" and route_a == route_b) else 0.0
    cross_route_incompat = 1.0 if (
        route_a != "unknown"
        and route_b != "unknown"
        and route_a != route_b
        and {route_a, route_b} & {"topical_local", "ophthalmic_otic"}
        and {route_a, route_b} & {"systemic_enteral", "parenteral"}
    ) else 0.0

    if str_a > 0 and str_b > 0:
        strength_ratio = min(str_a, str_b) / max(str_a, str_b)
        same_strength = 1.0 if abs(str_a - str_b) < 1e-6 else 0.0
    else:
        strength_ratio = 0.5
        same_strength = 0.0

    same_atc3 = 1.0 if (len(atc_a) >= 3 and len(atc_b) >= 3 and atc_a[:3] == atc_b[:3]) else 0.0
    da_low = drug_a.lower()
    db_low = drug_b.lower()
    high_alert_a = 1.0 if (bool(scanned_drug.get("is_high_alert")) or any(k in da_low for k in _V40_HIGH_ALERT_TOKENS)) else 0.0
    high_alert_b = 1.0 if (bool(cand.get("is_high_alert")) or any(k in db_low for k in _V40_HIGH_ALERT_TOKENS)) else 0.0
    either_high_alert = max(high_alert_a, high_alert_b)

    da, db = _canon_meta(drug_a), _canon_meta(drug_b)
    sci_ratio = fuzz.ratio(da, db) / 100.0
    sci_partial = fuzz.partial_ratio(da, db) / 100.0
    trade_ratio = fuzz.ratio(trade_a, trade_b) / 100.0
    trade_partial = fuzz.partial_ratio(trade_a, trade_b) / 100.0
    ar_ratio = (fuzz.ratio(ar_a, ar_b) / 100.0) if (ar_a and ar_b) else 0.0

    same_first_3 = 1.0 if da[:3] == db[:3] else 0.0
    same_last_3 = 1.0 if da[-3:] == db[-3:] else 0.0
    len_diff = abs(len(da) - len(db)) / max(len(da), len(db), 1)
    trade_len_diff = abs(len(trade_a) - len(trade_b)) / max(len(trade_a), len(trade_b), 1)

    v34_t4 = 1.0 if v34_tier4 else 0.0
    return np.array(
        [
            v34_prob,
            v34_t4,
            shap_pos_sum,
            shap_neg_sum,
            has_sfda_both,
            same_form,
            same_route,
            cross_route_incompat,
            same_strength,
            strength_ratio,
            same_atc3,
            either_high_alert,
            sci_ratio,
            sci_partial,
            trade_ratio,
            trade_partial,
            ar_ratio,
            same_first_3,
            same_last_3,
            len_diff,
            trade_len_diff,
            v34_prob * (1.0 - 0.5 * cross_route_incompat),
            v34_prob * (1.0 + 0.25 * same_form + 0.25 * same_route),
            max(v34_prob, trade_ratio),
        ],
        dtype=np.float32,
    )


def _canon_meta(val: Any) -> str:
    return _SPACE_RE.sub(" ", str(val or "").strip().lower())


def _same_dosage_form(form_a: Any, form_b: Any) -> bool:
    a = _canon_meta(form_a)
    b = _canon_meta(form_b)
    if not a or not b:
        return False
    if a == b:
        return True
    for kw in ("tablet", "capsule", "injection", "infusion", "syrup", "suspension", "cream", "ointment"):
        if kw in a and kw in b:
            return True
    return False


def _same_route(route_a: Any, route_b: Any) -> bool:
    a = _ROUTE_SYNONYMS.get(_canon_meta(route_a), _canon_meta(route_a))
    b = _ROUTE_SYNONYMS.get(_canon_meta(route_b), _canon_meta(route_b))
    return bool(a and b and a == b)


def _same_strength(str_a: Any, str_b: Any) -> bool:
    a = _canon_meta(str_a).replace(" ", "")
    b = _canon_meta(str_b).replace(" ", "")
    return bool(a and b and a == b)


def _primary_token(text: str) -> str:
    toks = [t for t in _TOKEN_RE.split(normalize_english(text)) if t]
    return toks[0] if toks else ""


class HybridSFDALasaMatcher:
    """Hybrid LASA matcher uniting SFDA SQLite store, 15K LASA index, and V3.4 LightGBM."""

    def __init__(
        self,
        sfda_store: Optional[SFDAFormularyStore] = None,
        ml_engine: Optional[SafeDoseMLEngine] = None,
        lasa_db_path: Optional[Path] = None,
    ) -> None:
        self.sfda_store = sfda_store or get_sfda_store()
        self.ml_engine = ml_engine or get_ml_engine()
        self.default_lasa_db_path = Path(lasa_db_path).resolve() if lasa_db_path is not None else DB_PATH
        self.v40_booster = _get_v40_contextual_booster()

    def evaluate_scanned_drug(
        self,
        scanned_drug: Dict[str, Any],
        top_k: int = 5,
        lasa_db_path: Optional[Path] = None,
        sfda_store: Optional[SFDAFormularyStore] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a scanned SFDA drug against both the 15,000-pair LASA catalog and
        Saudi SFDA formulary candidates with vectorized V3.4 ML + C++ TreeSHAP.
        """
        t0 = time.perf_counter()
        safe_top_k = max(1, min(int(top_k), 20))
        store = sfda_store or self.sfda_store
        ml = self.ml_engine
        v40_booster = self.v40_booster if self.v40_booster is not None else _get_v40_contextual_booster()
        v40_model_active = v40_booster is not None
        resolved_15k_db = Path(lasa_db_path).resolve() if lasa_db_path is not None else self.default_lasa_db_path

        scan_trade_en = str(scanned_drug.get("trade_name_en") or "").strip()
        scan_trade_ar = str(scanned_drug.get("trade_name_ar") or "").strip()
        scan_sci = str(scanned_drug.get("scientific_name") or "").strip()
        scan_trade_norm = normalize_english(scan_trade_en)
        scan_sci_norm = normalize_english(scan_sci)
        scan_sci_tok = _primary_token(scan_sci_norm)
        scan_ha = bool(
            scanned_drug.get("is_high_alert")
            or is_high_alert(scan_sci)
            or is_high_alert(scan_trade_en)
        )

        # 1. Gather Saudi SFDA formulary candidates (pre-ranked by C++ RapidFuzz + guaranteed confirmed SFDA/ISMP partners)
        sfda_cands = list(store.get_lasa_candidates(scanned_drug, max_candidates=24)[:16])
        seen_sfda_codes = {c.get("sfda_code") for c in sfda_cands if c.get("sfda_code")}
        confirmed_queries: List[str] = []
        for tok in (scan_trade_norm, _primary_token(scan_trade_norm), scan_sci_norm, scan_sci_tok):
            if tok and tok in _SFDA_CONFIRMED_PARTNERS_MAP:
                for p in _SFDA_CONFIRMED_PARTNERS_MAP[tok]:
                    if p not in confirmed_queries:
                        confirmed_queries.append(p)
        for cq in confirmed_queries:
            for hit in store.search(cq, limit=5):
                h_code = hit.get("sfda_code")
                if h_code and h_code != scanned_drug.get("sfda_code") and h_code not in seen_sfda_codes:
                    sfda_cands.append(hit)
                    seen_sfda_codes.add(h_code)

        # 2. Gather 15,000-pair LASA index candidates for BOTH scientific & trade names (+ primary tokens for salt/form variants)
        lasa_15k_hits: List[Tuple[str, int, float, bool, str, str]] = []
        queried_15k: set[str] = set()
        if scan_sci:
            queried_15k.add(scan_sci_norm)
            _, sci_hits = _LASA_CACHE.lookup_candidates(resolved_15k_db, scan_sci)
            for partner, tier_num, poca, tml, cat in sci_hits:
                lasa_15k_hits.append((partner, tier_num, poca, tml, cat, "scientific"))
        if scan_sci_tok and scan_sci_tok not in queried_15k:
            queried_15k.add(scan_sci_tok)
            _, sci_tok_hits = _LASA_CACHE.lookup_candidates(resolved_15k_db, scan_sci_tok)
            for partner, tier_num, poca, tml, cat in sci_tok_hits:
                lasa_15k_hits.append((partner, tier_num, poca, tml, cat, "scientific"))
        if scan_trade_en and scan_trade_norm not in queried_15k:
            queried_15k.add(scan_trade_norm)
            _, trade_hits = _LASA_CACHE.lookup_candidates(resolved_15k_db, scan_trade_en)
            for partner, tier_num, poca, tml, cat in trade_hits:
                lasa_15k_hits.append((partner, tier_num, poca, tml, cat, "trade"))
        scan_trade_tok = _primary_token(scan_trade_norm)
        if scan_trade_tok and scan_trade_tok not in queried_15k:
            queried_15k.add(scan_trade_tok)
            _, trade_tok_hits = _LASA_CACHE.lookup_candidates(resolved_15k_db, scan_trade_tok)
            for partner, tier_num, poca, tml, cat in trade_tok_hits:
                lasa_15k_hits.append((partner, tier_num, poca, tml, cat, "trade"))

        # Inject guaranteed SFDA/ISMP confirmed Tier-1 partners if absent from both SFDA search & 15K lookup
        for cq in confirmed_queries:
            lasa_15k_hits.append((cq.capitalize(), 1, 0.85, True, "SFDA_ISMP_CONFIRMED", "trade"))

        # 3. Merge candidates while strictly isolating Tier-1 & Real SFDA EN/AR from Tier-2 POCA
        merged_by_key: Dict[str, Dict[str, Any]] = {}
        sci_tok_to_key: Dict[str, str] = {}

        def _is_confirmed_sfda_pair(c_tr: str, c_sc: str) -> bool:
            s_tokens = {t for t in (scan_trade_norm, scan_trade_tok, scan_sci_norm, scan_sci_tok) if t}
            c_tokens = {t for t in (c_tr, _primary_token(c_tr), c_sc, _primary_token(c_sc)) if t}
            for st in s_tokens:
                for ct in c_tokens:
                    if st != ct and tuple(sorted((st, ct))) in _SFDA_CONFIRMED_LASA_PAIRS:
                        return True
            return False

        for sc in sfda_cands:
            c_tr_norm = sc.get("trade_en_norm") or normalize_english(sc.get("trade_name_en", ""))
            c_sc_norm = sc.get("scientific_norm") or normalize_english(sc.get("scientific_name", ""))
            c_tr_tok = _primary_token(c_tr_norm)
            c_sci_tok = _primary_token(c_sc_norm)
            if c_tr_norm == scan_trade_norm and c_sc_norm == scan_sci_norm:
                continue
            # Also exclude same-ingredient / same-brand strength or pack-size variants in 979-row SFDA DB
            if scan_sci_norm and c_sc_norm and c_sc_norm == scan_sci_norm:
                continue
            if scan_trade_tok and c_tr_tok and c_tr_tok == scan_trade_tok and len(scan_trade_tok) >= 4:
                continue
            is_sfda_confirmed = _is_confirmed_sfda_pair(c_tr_norm, c_sc_norm)
            key = f"sfda:{c_tr_norm}"
            merged_by_key[key] = {
                "has_sfda_record": True,
                "sfda_drug": sc,
                "partner_name_en": sc["trade_name_en"],
                "partner_name_ar": sc["trade_name_ar"],
                "partner_scientific": sc["scientific_name"],
                "strength": sc["strength"],
                "dosage_form": sc["dosage_form"],
                "route": sc["route"],
                "sfda_code": sc["sfda_code"],
                "gtin": sc["gtin"],
                "is_high_alert": bool(sc["is_high_alert"]),
                "high_alert_class": sc["high_alert_class"],
                "is_tier1_confirmed": is_sfda_confirmed,
                "is_tier2_poca": False,
                "catalog_poca_score": 0.0,
                "tall_man_listed": is_sfda_confirmed,
                "catalog_category": "SFDA_ISMP_CONFIRMED" if is_sfda_confirmed else "",
                "matched_on": "trade",
            }
            for alias_tok in (c_tr_norm, c_tr_tok, c_sc_norm, c_sci_tok):
                if alias_tok:
                    sci_tok_to_key[alias_tok] = key

        for partner, tier_num, poca, tml, cat, matched_on in lasa_15k_hits:
            p_norm = normalize_english(partner)
            p_tok = _primary_token(p_norm)
            if not p_norm or p_norm in (scan_trade_norm, scan_sci_norm) or (p_tok and p_tok == scan_sci_tok):
                continue

            existing_key = sci_tok_to_key.get(p_norm) or (sci_tok_to_key.get(p_tok) if p_tok else None)
            if existing_key and existing_key in merged_by_key:
                entry = merged_by_key[existing_key]
                # Only upgrade a real SFDA EN/AR pair if confirmed Tier-1; NEVER mix Tier-2 POCA into real SFDA cohort!
                if tier_num == 1:
                    entry["is_tier1_confirmed"] = True
                    entry["tall_man_listed"] = bool(entry["tall_man_listed"] or tml)
                    entry["catalog_poca_score"] = max(float(entry["catalog_poca_score"]), float(poca))
                    entry["catalog_category"] = cat or entry["catalog_category"]
                continue

            cat_key = f"15k:{p_norm}"
            prev = merged_by_key.get(cat_key)
            if prev is not None:
                if tier_num == 1 and not prev["is_tier1_confirmed"]:
                    prev["is_tier1_confirmed"] = True
                    prev["is_tier2_poca"] = False
                prev["catalog_poca_score"] = max(float(prev["catalog_poca_score"]), float(poca))
                continue

            merged_by_key[cat_key] = {
                "has_sfda_record": False,
                "sfda_drug": None,
                "partner_name_en": partner,
                "partner_name_ar": "",
                "partner_scientific": partner,
                "strength": "",
                "dosage_form": "",
                "route": "",
                "sfda_code": None,
                "gtin": None,
                "is_high_alert": bool(is_high_alert(partner)),
                "high_alert_class": "ISMP_HIGH_ALERT" if is_high_alert(partner) else "",
                "is_tier1_confirmed": bool(tier_num == 1),
                "is_tier2_poca": bool(tier_num != 1),
                "catalog_poca_score": float(poca),
                "tall_man_listed": bool(tml),
                "catalog_category": cat,
                "matched_on": matched_on,
            }

        candidates = list(merged_by_key.values())
        n_cands = len(candidates)

        lasa_matches: List[Dict[str, Any]] = []
        if n_cands > 0:
            eval_names: List[Tuple[str, str, str, str]] = []
            for cand in candidates:
                c_en = cand["partner_name_en"]
                c_ar = cand["partner_name_ar"]
                if cand["has_sfda_record"]:
                    # Compare Saudi trade pair unless scientific pair is dramatically closer
                    sim_tr = fuzz.ratio(scan_trade_norm, normalize_english(c_en))
                    sim_sc = fuzz.ratio(scan_sci_norm, normalize_english(cand["partner_scientific"]))
                    if sim_sc > sim_tr + 22.0 and scan_sci and cand["partner_scientific"]:
                        eval_names.append((scan_sci, cand["partner_scientific"], scan_trade_ar, c_ar))
                    else:
                        eval_names.append((scan_trade_en or scan_sci, c_en, scan_trade_ar, c_ar))
                else:
                    if cand["matched_on"] == "scientific" and scan_sci:
                        sim_tr = fuzz.ratio(scan_trade_norm, normalize_english(c_en))
                        sim_sc = fuzz.ratio(scan_sci_norm, normalize_english(c_en))
                        q_en = scan_sci if sim_sc >= sim_tr else (scan_trade_en or scan_sci)
                    else:
                        q_en = scan_trade_en or scan_sci
                    eval_names.append((q_en, c_en, "", ""))

            raw_pairs = [(item[0], item[1]) for item in eval_names]
            cosines = compute_tfidf_cosines(ml.vectorizer, raw_pairs)

            X_batch = np.zeros((n_cands, len(ml.feature_names)), dtype=np.float32)
            for idx, (q_en, c_en, q_ar, c_ar) in enumerate(eval_names):
                X_batch[idx] = extract_pair_features(
                    q_en,
                    c_en,
                    tfidf_cosine=float(cosines[idx]),
                    drug_a_ar=q_ar or None,
                    drug_b_ar=c_ar or None,
                )

            raw_margins = np.asarray(ml.booster.predict(X_batch, raw_score=True)).ravel()
            probs = ml._calibrate_raw_margins(raw_margins)

            prelim_rows: List[Dict[str, Any]] = []
            for idx, cand in enumerate(candidates):
                prob = float(probs[idx])
                x_row = X_batch[idx]
                ml_either_ha = int(round(float(x_row[ml._idx_either_ha])))
                either_ha = 1 if (ml_either_ha == 1 or scan_ha or cand["is_high_alert"]) else 0
                both_ha = bool(scan_ha and cand["is_high_alert"])
                poca_ortho = float(x_row[ml._idx_poca_ortho])
                poca_phon = float(x_row[ml._idx_poca_phonetic])
                poca_comb = max(float(x_row[ml._idx_poca_combined]), float(cand["catalog_poca_score"]))

                action, guardrail, guid_en, guid_ar = _resolve_clinical_action(
                    prob=prob,
                    either_high_alert=either_ha,
                    poca_combined_proxy=poca_comb,
                    optimal_threshold=ml.optimal_threshold,
                )
                poca_tier = _classify_poca_tier(prob)

                # Tier-4 Hard-Stop triggers when:
                # - Scanned drug itself is High-Alert and has LASA risk (prob>=0.35, POCA>=0.55, or Tier-1), OR
                # - Partner drug is High-Alert AND similarity is genuinely confusable (prob>=0.55, POCA>=0.68, or Tier-1)
                if scan_ha:
                    match_hard_stop = bool(
                        guardrail or prob >= 0.35 or poca_comb >= 0.55 or cand["is_tier1_confirmed"]
                    )
                elif either_ha == 1:
                    match_hard_stop = bool(
                        prob >= 0.55 or poca_comb >= 0.68 or cand["is_tier1_confirmed"]
                    )
                else:
                    match_hard_stop = False
                if match_hard_stop and not guardrail:
                    action = "CRITICAL_HARD_STOP"
                    guid_en = (
                        "Tier 4 Hard Stop: High-alert LASA risk requires independent dual-pharmacist "
                        "verification and GS1 scan."
                    )
                    guid_ar = "إيقاف حتمي (المستوى 4): دواء عالي الخطورة يتطلب مراجعة صيدلانية مزدوجة ومسح باركود GS1."

                if match_hard_stop:
                    risk_tier = "TIER_4_HARD_STOP"
                elif cand["is_tier1_confirmed"]:
                    risk_tier = "TIER_1_CONFIRMED"
                elif prob >= 0.70 or (prob >= ml.optimal_threshold and poca_tier == "HIGH"):
                    risk_tier = "ML_HIGH_RISK"
                elif cand["is_tier2_poca"] or prob >= ml.optimal_threshold or poca_comb >= 0.55:
                    risk_tier = "TIER_2_SCREENING"
                else:
                    risk_tier = "LOW_RISK"

                # Strict cohort isolation: Tier-1 confirmed & real Saudi EN/AR pairs never mix with Tier-2 POCA
                if cand["is_tier1_confirmed"]:
                    evidence_cohort = "TIER_1_CONFIRMED"
                    source_origin = (
                        "HYBRID_SFDA_AND_15K_TIER1" if cand["has_sfda_record"] else "LASA_15K_TIER1"
                    )
                elif cand["has_sfda_record"]:
                    evidence_cohort = "SFDA_SAUDI_EN_AR"
                    source_origin = "SFDA_FORMULARY"
                else:
                    evidence_cohort = "TIER_2_POCA_SCREENING"
                    source_origin = "LASA_15K_TIER2"

                prelim_rows.append(
                    {
                        "batch_idx": idx,
                        "cand": cand,
                        "eval_pair": eval_names[idx],
                        "prob": prob,
                        "poca_tier": poca_tier,
                        "poca_ortho": poca_ortho,
                        "poca_phon": poca_phon,
                        "poca_comb": poca_comb,
                        "tfidf_cos": float(cosines[idx]),
                        "risk_tier": risk_tier,
                        "tier4_hard_stop": match_hard_stop,
                        "clinical_action": action,
                        "either_high_alert": bool(either_ha == 1),
                        "both_high_alert": both_ha,
                        "guidance_en": guid_en,
                        "guidance_ar": guid_ar,
                        "evidence_cohort": evidence_cohort,
                        "source_origin": source_origin,
                    }
                )

            prelim_rows.sort(
                key=lambda r: (
                    RISK_TIER_PRIORITY.get(r["risk_tier"], 9),
                    0 if r["cand"]["is_tier1_confirmed"] else 1,
                    0 if r["both_high_alert"] else (1 if r["either_high_alert"] else 2),
                    1 if r["evidence_cohort"] == "TIER_2_POCA_SCREENING" else 0,
                    -r["prob"],
                )
            )

            selected = prelim_rows[:safe_top_k]
            n_sel = len(selected)
            top_batch_indices = [r["batch_idx"] for r in selected]
            X_top = X_batch[top_batch_indices]
            # Single vectorized C++ TreeSHAP call across selected top-K collisions
            contribs_top = np.atleast_2d(np.asarray(ml.booster.predict(X_top, pred_contrib=True)))

            shap_drivers_per_rank: List[List[Dict[str, Any]]] = []
            shap_bases_per_rank: List[float] = []
            for idx_sel, row_info in enumerate(selected):
                b_idx = row_info["batch_idx"]
                contrib_vec = contribs_top[idx_sel]
                shap_vals = contrib_vec[:-1]
                shap_bases_per_rank.append(float(contrib_vec[-1]))
                shap_drivers_per_rank.append(ml._format_top_shap(shap_vals, X_batch[b_idx], top_k=5))

            # Stage-2 V4.0 Saudi Contextual Booster: single vectorized LightGBM call (< 1 ms), graceful V3.4 fallback
            if v40_booster is not None and n_sel > 0:
                X_v40 = np.zeros((n_sel, len(V40_FEATURE_NAMES)), dtype=np.float32)
                for idx_sel, row_info in enumerate(selected):
                    X_v40[idx_sel] = _build_v40_contextual_row(
                        scanned_drug=scanned_drug,
                        cand=row_info["cand"],
                        v34_prob=row_info["prob"],
                        v34_tier4=bool(row_info["tier4_hard_stop"]),
                        top_shap_drivers=shap_drivers_per_rank[idx_sel],
                    )
                v40_preds = np.clip(np.asarray(v40_booster.predict(X_v40)).ravel(), 0.0, 1.0)
                v40_scores = [float(s) for s in v40_preds]
            else:
                v40_scores = [float(r["prob"]) for r in selected]

            for rank, row_info in enumerate(selected, start=1):
                cand = row_info["cand"]
                q_en, c_en, q_ar, c_ar = row_info["eval_pair"]

                shap_base = shap_bases_per_rank[rank - 1]
                top_shap_drivers = shap_drivers_per_rank[rank - 1]
                v40_score = round(v40_scores[rank - 1], 6)

                tall_man = generate_tall_man_pair(q_en, c_en)
                if q_ar and c_ar:
                    ar_tml = generate_tall_man_pair(q_ar, c_ar)
                    tall_man["drug_a_ar_tml"] = ar_tml["drug_a_tml"]
                    tall_man["drug_b_ar_tml"] = ar_tml["drug_b_tml"]

                same_form = _same_dosage_form(scanned_drug.get("dosage_form"), cand["dosage_form"])
                same_rt = _same_route(scanned_drug.get("route"), cand["route"])
                same_str = _same_strength(scanned_drug.get("strength"), cand["strength"])
                v50_info = ml.explain_v50_pair(q_en, c_en, q_ar, c_ar)

                match_item: Dict[str, Any] = {
                    "rank": rank,
                    "confusable_drug_en": cand["partner_name_en"],
                    "confusable_drug_ar": cand["partner_name_ar"],
                    "scientific_name": cand["partner_scientific"],
                    "sfda_code": cand["sfda_code"],
                    "gtin": cand["gtin"],
                    "strength": cand["strength"],
                    "dosage_form": cand["dosage_form"],
                    "route": cand["route"],
                    "is_high_alert": cand["is_high_alert"],
                    "high_alert_class": cand["high_alert_class"],
                    "calibrated_probability": round(row_info["prob"], 6),
                    "calibrated_probability_pct": round(row_info["prob"] * 100.0, 2),
                    "v40_contextual_score": v40_score,
                    "v40_model_active": v40_model_active,
                    "risk_tier": row_info["risk_tier"],
                    "poca_tier": row_info["poca_tier"],
                    "evidence_cohort": row_info["evidence_cohort"],
                    "source_origin": row_info["source_origin"],
                    "tier4_hard_stop": row_info["tier4_hard_stop"],
                    "clinical_action": row_info["clinical_action"],
                    "either_high_alert": row_info["either_high_alert"],
                    "both_high_alert": row_info["both_high_alert"],
                    "same_dosage_form": same_form,
                    "same_route": same_rt,
                    "same_strength": same_str,
                    "context_comparison": {
                        "same_dosage_form": same_form,
                        "same_route": same_rt,
                        "same_strength": same_str,
                        "shared_attributes_count": int(same_form) + int(same_rt) + int(same_str),
                    },
                    "poca_scores": {
                        "orthographic": round(row_info["poca_ortho"], 4),
                        "phonetic": round(row_info["poca_phon"], 4),
                        "combined": round(row_info["poca_comb"], 4),
                        "tfidf_char_cosine": round(row_info["tfidf_cos"], 4),
                    },
                    "tall_man_pair": tall_man,
                    "shap_base_value": round(shap_base, 4),
                    "top_shap_drivers": top_shap_drivers,
                    "guidance_en": row_info["guidance_en"],
                    "guidance_ar": row_info["guidance_ar"],
                }
                if v50_info is not None:
                    match_item["model_version"] = v50_info["model_version"]
                    match_item["shap_groups"] = v50_info["shap_groups"]
                    match_item["arabic_translit_a"] = v50_info["arabic_translit_a"]
                    match_item["arabic_translit_b"] = v50_info["arabic_translit_b"]
                lasa_matches.append(match_item)

        any_match_hard_stop = any(m["tier4_hard_stop"] for m in lasa_matches)
        overall_hard_stop = bool(scan_ha or any_match_hard_stop)

        if overall_hard_stop:
            highest_risk_tier = "TIER_4_HARD_STOP"
            top_partner = lasa_matches[0]["confusable_drug_en"] if lasa_matches else "confusable LASA partner"
            ha_cls = scanned_drug.get("high_alert_class") or "ISMP_HIGH_ALERT"
            clinical_alert_en = (
                f"TIER 4 HARD STOP: {scan_trade_en} ({scan_sci}) is a High-Alert Medication [{ha_cls}] "
                f"with LASA risk against {top_partner}. Mandatory dual-pharmacist verification & GS1 barcode confirmation required."
            )
            clinical_alert_ar = (
                f"إيقاف حتمي (المستوى 4): {scan_trade_ar or scan_trade_en} دواء عالي الخطورة مع خطر تشابه LASA "
                f"مع ({top_partner}). يلزم تحقق صيدلاني مزدوج مستقل وتأكيد باركود GS1 قبل الصرف."
            )
        elif lasa_matches:
            best_tier = min(
                (m["risk_tier"] for m in lasa_matches),
                key=lambda t: RISK_TIER_PRIORITY.get(t, 9),
            )
            highest_risk_tier = best_tier
            clinical_alert_en = lasa_matches[0]["guidance_en"]
            clinical_alert_ar = lasa_matches[0]["guidance_ar"]
        else:
            highest_risk_tier = "LOW_RISK"
            clinical_alert_en = "No high-risk LASA collisions detected; proceed with standard barcode verification."
            clinical_alert_ar = "لم يتم رصد تشابه دوائي عالي الخطورة؛ استكمل إجراءات الصرف المعتادة."

        tier1_and_sfda_count = sum(
            1 for m in lasa_matches if m["evidence_cohort"] in ("TIER_1_CONFIRMED", "SFDA_SAUDI_EN_AR")
        )
        tier2_poca_count = sum(1 for m in lasa_matches if m["evidence_cohort"] == "TIER_2_POCA_SCREENING")
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        top_v40_contextual_score = (
            float(lasa_matches[0]["v40_contextual_score"]) if lasa_matches else 0.0
        )

        return {
            "scanned_drug": {
                "sfda_code": scanned_drug["sfda_code"],
                "gtin": scanned_drug["gtin"],
                "trade_name_en": scan_trade_en,
                "trade_name_ar": scan_trade_ar,
                "scientific_name": scan_sci,
                "strength": scanned_drug.get("strength", ""),
                "dosage_form": scanned_drug.get("dosage_form", ""),
                "route": scanned_drug.get("route", ""),
                "is_high_alert": scan_ha,
                "high_alert_class": scanned_drug.get("high_alert_class", ""),
            },
            "tier4_hard_stop": overall_hard_stop,
            "highest_risk_tier": highest_risk_tier,
            "model_version": ml.model_version,
            "v40_model_active": v40_model_active,
            "v40_contextual_score": top_v40_contextual_score,
            "clinical_alert_en": clinical_alert_en,
            "clinical_alert_ar": clinical_alert_ar,
            "lasa_matches": lasa_matches,
            "evidence_separation": {
                "tier1_confirmed_and_sfda_real_count": tier1_and_sfda_count,
                "tier2_poca_screening_count": tier2_poca_count,
                "tier1_vs_tier2_evaluation_mixing": False,
            },
            "inference_ms": inference_ms,
        }


_MATCHER_SINGLETON: Optional[HybridSFDALasaMatcher] = None


def get_sfda_lasa_matcher() -> HybridSFDALasaMatcher:
    """Return process-wide HybridSFDALasaMatcher singleton."""
    global _MATCHER_SINGLETON
    if _MATCHER_SINGLETON is None:
        _MATCHER_SINGLETON = HybridSFDALasaMatcher()
    return _MATCHER_SINGLETON
