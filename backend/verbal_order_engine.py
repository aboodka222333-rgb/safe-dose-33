"""
Safe-Dose 5.0 — Verbal Order Voice LASA Shield (CBAHI Standard MM.5)
====================================================================
Bilingual Arabic-English phonetic verbal-order screener built on top of the
existing V5.0 `SafeDoseMLEngine` (56-feature Bilingual LightGBM Student +
Isotonic Calibration + native C++ 3-group TreeSHAP) and Saudi FDA (SFDA)
formulary index.

Capabilities:
  1. Script detection (`"arabic"` vs `"latin"`) with strict Zero-PII enforcement.
  2. Arabic articulatory phonetic folding (`arabic_articulatory_fold`) and
     5-char clinical Soundex (`arabic_soundex`), directly on spoken Arabic or
     via `en_to_ar_phonetic` cross-script transliteration on English utterances.
  3. Two-stage phonetic + V5.0 LightGBM screening across the SFDA formulary and
     Tier-1 ISMP/FDA/WHO LASA medication vocabulary.
  4. CBAHI MM.5 High-Alert Verbal Order Ban detection (`high_alert_verbal_ban`).
  5. Structured bilingual (`en` & `ar`) 3-step CBAHI MM.5 Read-Back & Tall-Man
     Spell-Back verification checklist.

Zero-PII: accepts only medication speech transcripts, rejects patient identifiers,
and persists nothing to disk or logs.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from rapidfuzz import fuzz

from ml.bilingual_features_v50 import (
    HIGH_ALERT_TOKENS,
    arabic_articulatory_fold,
    arabic_consonant_skeleton,
    arabic_soundex,
    build_v50_feature_vector_and_texts,
    clean_drug_base,
    compute_v50_shap_groups,
    en_consonant_skeleton,
    en_to_ar_phonetic,
    get_arabic_name,
    jaro_winkler,
    norm_arabic,
    norm_str,
    pick_sfda_record,
)
from ml.features import (
    _metaphone_lite,
    arabic_to_latin_phonetic,
    generate_tall_man_pair,
)
from scripts.ingest_sfda_formulary import get_seed_sfda_records

_BACKEND_DIR = Path(__file__).resolve().parent
_LASA_REGISTRY_PATH = _BACKEND_DIR / "app" / "data" / "lasa_registry.json"

_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_EMAIL_PII_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_LONG_ID_PII_RE = re.compile(r"\b\d{8,}\b")
_PII_KEYWORD_RE = re.compile(
    r"\b(mrn|iqama|national\s*id|patient\s*name|ssn|dob)\b|رقم\s*(الهوية|الملف|الإقامة)",
    re.IGNORECASE,
)

_AR_STOP_UNITS_RE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)?|ملغ|ملجم|مجم|جم|غرام|مل|لتر|ميكروغرام|وحدة|وحدات|"
    r"قرص|أقراص|اقراص|حبة|كبسولة|كبسولات|أمبول|امبول|فيال|حقن|حقنة|شراب|"
    r"وريدي|عضلي|فموي|تحت\s+الجلد|يوميا|يومياً|مرتين)\b"
)

_EN_STOP_TAIL_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|gm|ml|l|iu|units?|%|meq)(?:/ml)?|"
    r"f\.?c\.?|tablets?|tabs?|caplets?|capsules?|caps?|solution|suspension|susp|"
    r"injection|inj|infusion|powder|sachets?|sachet|syrup|ophthalmic|opthalmic|"
    r"cream|ointment|gel|drops|pre-filled|syringe|oral|iv|im|sc|po)\b.*$",
    re.IGNORECASE,
)

# CBAHI MM.5 High-Alert Verbal-Ban stems (encompassing ISMP / SFDA High-Alert medications)
_CBAHI_MM5_HIGH_ALERT_EXTRA: Tuple[str, ...] = (
    "vinorelbine",
    "carboplatin",
    "oxaliplatin",
    "coumadin",
    "clexane",
    "lovenox",
    "xarelto",
    "eliquis",
    "pradaxa",
    "novomix",
    "levemir",
    "tresiba",
    "pethidine",
    "sufentanil",
    "remifentanil",
    "adrenaline",
    "noradrenaline",
    "nitroprusside",
    "rocuronium",
    "vecuronium",
    "succinylcholine",
    "hypertonic saline",
)

_ALL_HIGH_ALERT_TOKENS: Tuple[str, ...] = tuple(
    dict.fromkeys((*HIGH_ALERT_TOKENS, *_CBAHI_MM5_HIGH_ALERT_EXTRA))
)

# Curated bilingual clinical vocabulary ensuring authentic Arabic nomenclature & forms
# for high-frequency CBAHI MM.5 / ISMP Tier-1 LASA medications.
_CURATED_BILINGUAL_DRUGS: Tuple[Tuple[str, str, str, bool], ...] = (
    # (drug_name, arabic_name, dosage_form, high_alert)
    ("Hydralazine", "هيدرالازين", "Tablet / Injection", True),
    ("Hydroxyzine", "هيدروكسيزين", "Tablet", False),
    ("Hydromorphone", "هيدرومورفون", "Solution for Injection", True),
    ("Hydrochlorothiazide", "هيدروكلوروثيازيد", "Tablet", False),
    ("Hydrocortisone", "هيدروكورتيزون", "Powder for Injection", False),
    ("Celebrex", "سيليبريكس", "Capsule", False),
    ("Celexa", "سيليكسا", "Tablet", False),
    ("Celecoxib", "سيليكوكسيب", "Capsule", False),
    ("Cerebyx", "سيريبيكس", "Solution for Injection", False),
    ("Citalopram", "سيتالوبرام", "Tablet", False),
    ("Cipralex", "سيبرالكس", "Tablet", False),
    ("Ciprobay", "سيبروباي", "Tablet", False),
    ("Cefalexin", "سيفالكسين", "Capsule", False),
    ("Cefazolin", "سيفازولين", "Powder for Injection", False),
    ("Cefotaxime", "سيفوتاكسيم", "Powder for Injection", False),
    ("Ceftriaxone", "سيفترياكسون", "Powder for Injection", False),
    ("Vincristine", "فينكريستين", "Solution for Injection", True),
    ("Vinblastine", "فينبلاستين", "Solution for Injection", True),
    ("Vinorelbine", "فينوريلبين", "Solution for Injection", True),
    ("Methotrexate", "ميثوتريكسات", "Tablet / Injection", True),
    ("Metolazone", "ميتولازون", "Tablet", False),
    ("Metformin", "ميتفورمين", "Tablet", False),
    ("Metronidazole", "ميترونيدازول", "Tablet / Infusion", False),
    ("Insulin Regular", "إنسولين منتظم", "Solution for Injection", True),
    ("Humalog", "هيومالوج", "Solution for Injection", True),
    ("Humulin", "هيومولين", "Solution for Injection", True),
    ("Lantus", "لانتوس", "Solution for Injection", True),
    ("Luvox", "لوفوكس", "Tablet", False),
    ("Novorapid", "نوفورابيد", "Solution for Injection", True),
    ("Novolin", "نوفولين", "Solution for Injection", True),
    ("Heparin", "هيبارين", "Solution for Injection", True),
    ("Hespan", "هيسبان", "Solution for Infusion", False),
    ("Enoxaparin", "إينوكسابارين", "Pre-filled Syringe", True),
    ("Warfarin", "وارفارين", "Tablet", True),
    ("Coumadin", "كومادين", "Tablet", True),
    ("Kemadrin", "كيمادرين", "Tablet", False),
    ("Morphine", "مورفين", "Solution for Injection", True),
    ("Fentanyl", "فنتانيل", "Solution for Injection", True),
    ("Sufentanil", "سوفنتانيل", "Solution for Injection", True),
    ("Potassium Chloride", "كلوريد البوتاسيوم", "Concentrate for Infusion", True),
    ("Magnesium Sulfate", "كبريتات المغنيسيوم", "Solution for Injection", True),
    ("Dopamine", "دوبامين", "Concentrate for Infusion", True),
    ("Dobutamine", "دوبيوتامين", "Concentrate for Infusion", True),
    ("Epinephrine", "إيبينيفرين", "Solution for Injection", True),
    ("Ephedrine", "إيفيدرين", "Solution for Injection", False),
    ("Norepinephrine", "نورإيبينيفرين", "Concentrate for Infusion", True),
    ("Prednisone", "بريدنيزون", "Tablet", False),
    ("Prednisolone", "بريدنيزولون", "Tablet / Syrup", False),
    ("Losec", "لوسيك", "Capsule", False),
    ("Lasix", "لازيكس", "Tablet / Injection", False),
    ("Lamisil", "لاميزيل", "Tablet", False),
    ("Lamictal", "لاميكتال", "Tablet", False),
    ("Glipizide", "غليبيزيد", "Tablet", True),
    ("Glyburide", "غليبوريد", "Tablet", True),
    ("Glimepiride", "غليميبيريد", "Tablet", True),
    ("Amaryl", "أماريل", "Tablet", True),
    ("Reminyl", "ريمينيل", "Capsule", False),
    ("Zyrtec", "زيرتك", "Tablet", False),
    ("Zantac", "زانتاك", "Tablet", False),
    ("Zyprexa", "زيبريكسا", "Tablet", False),
    ("Clonidine", "كلونيدين", "Tablet", False),
    ("Klonopin", "كلونوبين", "Tablet", False),
    ("Clonazepam", "كلونازيبام", "Tablet", False),
    ("Tramadol", "ترامادول", "Capsule / Injection", True),
    ("Trazodone", "ترازودون", "Tablet", False),
    ("Amiodarone", "أميودارون", "Tablet / Injection", True),
    ("Amlodipine", "أملوديبين", "Tablet", False),
    ("Digoxin", "ديجوكسين", "Tablet / Injection", True),
    ("Doxorubicin", "دوكسوروبيسين", "Solution for Injection", True),
    ("Cisplatin", "سيسبلاتين", "Concentrate for Infusion", True),
    ("Carboplatin", "كاربوبلاتين", "Concentrate for Infusion", True),
    ("Propofol", "بروبوفول", "Emulsion for Injection", True),
    ("Midazolam", "ميدازولام", "Solution for Injection", True),
    ("Plavix", "بلافيكس", "Tablet", False),
    ("Pradaxa", "براداكسا", "Capsule", True),
    ("Voltaren", "فولتارين", "Tablet", False),
    ("Valsartan", "فالسارتان", "Tablet", False),
    ("Losartan", "لوسارتان", "Tablet", False),
    ("Concor", "كونكور", "Tablet", False),
    ("Coversyl", "كوفيرسيل", "Tablet", False),
    ("Nexium", "نيكسيوم", "Tablet", False),
    ("Norvasc", "نورفاسك", "Tablet", False),
    ("Panadol", "بنادول", "Tablet", False),
    ("Pantoloc", "بانتولوك", "Tablet", False),
)

# Confirmed ISMP / FDA / SFDA Tier-1 phonetic confusion pairs
_CONFIRMED_LASA_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("hydralazine", "hydroxyzine"),
    ("hydralazine", "hydromorphone"),
    ("celebrex", "celexa"),
    ("celebrex", "cerebyx"),
    ("celebrex", "celecoxib"),
    ("celexa", "zyprexa"),
    ("celexa", "cipralex"),
    ("vincristine", "vinblastine"),
    ("vinorelbine", "vinblastine"),
    ("methotrexate", "metolazone"),
    ("dopamine", "dobutamine"),
    ("epinephrine", "ephedrine"),
    ("prednisone", "prednisolone"),
    ("losec", "lasix"),
    ("humalog", "humulin"),
    ("novorapid", "novolin"),
    ("lantus", "luvox"),
    ("heparin", "hespan"),
    ("coumadin", "kemadrin"),
    ("morphine", "hydromorphone"),
    ("fentanyl", "sufentanil"),
    ("glipizide", "glyburide"),
    ("amaryl", "reminyl"),
    ("lamisil", "lamictal"),
    ("zyrtec", "zantac"),
    ("clonidine", "klonopin"),
    ("clonidine", "clonazepam"),
    ("tramadol", "trazodone"),
    ("amiodarone", "amlodipine"),
    ("cisplatin", "carboplatin"),
    ("metformin", "metronidazole"),
    ("cefazolin", "cefotaxime"),
    ("cefazolin", "ceftriaxone"),
    ("ciprobay", "cipralex"),
    ("concor", "coversyl"),
    ("voltaren", "valsartan"),
    ("losartan", "valsartan"),
    ("plavix", "pradaxa"),
    ("nexium", "norvasc"),
    ("panadol", "pantoloc"),
)

# Canonical FDA / ISMP Tall-Man labels for confirmed LASA pairs
_OFFICIAL_TALL_MAN: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("hydralazine", "hydroxyzine"): ("hydrALAZINE", "hydrOXYzine"),
    ("celebrex", "celexa"): ("CeleBREX", "CeLEXa"),
    ("celebrex", "cerebyx"): ("CeleBREX", "CereBYX"),
    ("vincristine", "vinblastine"): ("vinCRISTine", "vinBLASTine"),
    ("dopamine", "dobutamine"): ("DOPamine", "DOBUTamine"),
    ("prednisone", "prednisolone"): ("predniSONE", "prednisoLONE"),
    ("humalog", "humulin"): ("HumaLOG", "HumuLIN"),
    ("morphine", "hydromorphone"): ("MORPhine", "HYDROmorphone"),
    ("glipizide", "glyburide"): ("glipiZIDE", "glyBURIDE"),
    ("lamisil", "lamictal"): ("LamiSIL", "LamICTAL"),
    ("losec", "lasix"): ("LOSEC", "LASIX"),
    ("epinephrine", "ephedrine"): ("EPINEPHrine", "ePHEDrine"),
    ("fentanyl", "sufentanil"): ("FENTanyl", "SUFentanil"),
    ("tramadol", "trazodone"): ("traMADol", "traZODone"),
    ("amiodarone", "amlodipine"): ("amIODArone", "amLODIPine"),
    ("cisplatin", "carboplatin"): ("CISplatin", "CARBOplatin"),
    ("clonidine", "klonopin"): ("cloniDINE", "KlonoPIN"),
}


@dataclass
class _VocabDrug:
    drug_name: str
    en_key: str
    en_clean: str
    en_skel: str
    en_meta: str
    arabic_name: str
    has_official_ar: bool
    ar_fold: str
    ar_skel: str
    ar_soundex: str
    dosage_form: str
    high_alert: bool
    partners: Set[str] = field(default_factory=set)


@dataclass
class _VerbalVocabIndex:
    entries: List[_VocabDrug]
    by_en_key: Dict[str, _VocabDrug]
    by_ar_fold: Dict[str, List[_VocabDrug]]


_VOCAB_LOCK = threading.Lock()
_VOCAB_CACHE: Dict[int, _VerbalVocabIndex] = {}


def _is_cbahi_high_alert(drug_name: str, explicit_flag: bool = False) -> bool:
    if explicit_flag:
        return True
    low = norm_str(drug_name)
    return any(tok in low for tok in _ALL_HIGH_ALERT_TOKENS)


def _clean_sfda_display_name(raw_name: str) -> str:
    txt = str(raw_name or "").strip().rstrip("*").strip()
    if not txt:
        return ""
    # Strip trailing parenthesized pack counts or dosage specs
    txt = re.sub(r"\s*\([^)]*\)\s*$", "", txt)
    txt = _EN_STOP_TAIL_RE.sub("", txt).strip(" -/,.")
    if "," in txt:
        # Multi-ingredient string — skip noisy compound blobs
        return ""
    words = txt.split()
    if not words:
        return ""
    kept = words[:2]
    joined = " ".join(kept)
    if len(re.sub(r"[^A-Za-z]", "", joined)) < 4:
        return ""
    return joined.title() if joined.isupper() else joined


def _infer_dosage_form(raw_form: str, raw_name: str = "") -> str:
    f = str(raw_form or "").strip()
    if f:
        return f
    blob = str(raw_name or "").lower()
    if any(w in blob for w in ("inj", "infusion", "vial", "ampoule", "syringe", "iv")):
        return "Solution for Injection"
    if any(w in blob for w in ("cap", "capsule")):
        return "Capsule"
    if any(w in blob for w in ("syr", "susp", "oral solution", "drops")):
        return "Oral Suspension"
    if any(w in blob for w in ("ophth", "opthalmic", "eye")):
        return "Ophthalmic Solution"
    if any(w in blob for w in ("cream", "oint", "gel")):
        return "Topical"
    return "Tablet"


def _build_tall_man(target_drug: str, reference_drug: str) -> str:
    a_key = clean_drug_base(target_drug)
    b_key = clean_drug_base(reference_drug)
    if (a_key, b_key) in _OFFICIAL_TALL_MAN:
        return _OFFICIAL_TALL_MAN[(a_key, b_key)][0]
    if (b_key, a_key) in _OFFICIAL_TALL_MAN:
        return _OFFICIAL_TALL_MAN[(b_key, a_key)][1]

    pair = generate_tall_man_pair(target_drug, reference_drug)
    tml = str(pair.get("drug_a_tml") or target_drug)
    if tml and target_drug and target_drug[0].isupper() and tml[0].islower():
        # Preserve leading capital when the middle segment starts after index 0
        if len(tml) > 1 and tml[1].islower():
            tml = tml[0].upper() + tml[1:]
    return tml


def _build_vocab_index(ml_engine: Any) -> _VerbalVocabIndex:
    sfda_index: Dict[str, List[Dict[str, Any]]] = getattr(ml_engine, "sfda_index", None) or {}
    by_key: Dict[str, _VocabDrug] = {}
    partner_links: Dict[str, Set[str]] = defaultdict(set)

    def upsert(
        drug_name: str,
        arabic_name: str = "",
        dosage_form: str = "",
        high_alert: bool = False,
        official_ar: bool = False,
    ) -> Optional[str]:
        disp = str(drug_name or "").strip()
        en_base = clean_drug_base(disp)
        en_clean = re.sub(r"[^a-z]", "", en_base)
        if len(en_clean) < 3:
            return None
        key = en_base

        ar_clean = norm_arabic(arabic_name)
        has_off_ar = bool(official_ar and len(ar_clean) >= 2)
        if not ar_clean:
            rec = pick_sfda_record(disp, sfda_index)
            ar_from_sfda, sfda_flag = get_arabic_name(disp, rec)
            ar_clean = ar_from_sfda or en_to_ar_phonetic(disp)
            has_off_ar = sfda_flag > 0.5
            if not dosage_form:
                dosage_form = str(rec.get("dosage_form") or "")
            if str(rec.get("is_high_alert") or "") in ("1", "true", "True"):
                high_alert = True

        ar_fold = arabic_articulatory_fold(ar_clean)
        if not ar_fold:
            ar_clean = en_to_ar_phonetic(disp)
            ar_fold = arabic_articulatory_fold(ar_clean)

        ha = _is_cbahi_high_alert(disp, explicit_flag=high_alert)
        form = _infer_dosage_form(dosage_form, disp)

        existing = by_key.get(key)
        if existing is not None:
            if has_off_ar and not existing.has_official_ar:
                existing.arabic_name = ar_clean
                existing.has_official_ar = True
                existing.ar_fold = ar_fold
                existing.ar_skel = arabic_consonant_skeleton(ar_fold)
                existing.ar_soundex = arabic_soundex(ar_fold)
            if ha:
                existing.high_alert = True
            if dosage_form and existing.dosage_form == "Tablet":
                existing.dosage_form = form
            return key

        by_key[key] = _VocabDrug(
            drug_name=disp,
            en_key=key,
            en_clean=en_clean,
            en_skel=en_consonant_skeleton(en_clean),
            en_meta=_metaphone_lite(en_clean),
            arabic_name=ar_clean,
            has_official_ar=has_off_ar,
            ar_fold=ar_fold,
            ar_skel=arabic_consonant_skeleton(ar_fold),
            ar_soundex=arabic_soundex(ar_fold),
            dosage_form=form,
            high_alert=ha,
        )
        return key

    # 1. Curated bilingual CBAHI MM.5 & ISMP Tier-1 clinical vocabulary
    for d_name, ar_name, d_form, is_ha in _CURATED_BILINGUAL_DRUGS:
        upsert(d_name, arabic_name=ar_name, dosage_form=d_form, high_alert=is_ha, official_ar=True)

    # 2. 46 Saudi-market SFDA bilingual seed records
    for rec in get_seed_sfda_records():
        upsert(
            str(rec.get("trade_name_en") or ""),
            arabic_name=str(rec.get("trade_name_ar") or ""),
            dosage_form=str(rec.get("dosage_form") or ""),
            high_alert=False,
            official_ar=True,
        )
        sci = _clean_sfda_display_name(str(rec.get("scientific_name") or ""))
        if sci:
            upsert(
                sci,
                arabic_name="",
                dosage_form=str(rec.get("dosage_form") or ""),
                high_alert=False,
                official_ar=False,
            )

    # 3. Tier-1 LASA pairs from `backend/app/data/lasa_registry.json`
    if _LASA_REGISTRY_PATH.is_file():
        try:
            with _LASA_REGISTRY_PATH.open("r", encoding="utf-8") as fh:
                reg_data = json.load(fh)
            for pair in reg_data.get("pairs") or []:
                da = str(pair.get("drug_a") or "").strip()
                db = str(pair.get("drug_b") or "").strip()
                routes_a = ", ".join(pair.get("routes_a") or [])
                routes_b = ", ".join(pair.get("routes_b") or [])
                ka = upsert(da, dosage_form=routes_a, high_alert=False)
                kb = upsert(db, dosage_form=routes_b, high_alert=False)
                if ka and kb and ka != kb:
                    partner_links[ka].add(kb)
                    partner_links[kb].add(ka)
        except Exception:
            pass

    # 4. Confirmed ISMP / SFDA phonetic pairs
    for pa, pb in _CONFIRMED_LASA_PAIRS:
        ka = clean_drug_base(pa)
        kb = clean_drug_base(pb)
        if ka not in by_key:
            upsert(pa.title())
        if kb not in by_key:
            upsert(pb.title())
        if ka in by_key and kb in by_key and ka != kb:
            partner_links[ka].add(kb)
            partner_links[kb].add(ka)

    # 5. Registered Saudi FDA formulary index (`ml_engine.sfda_index`)
    seen_sfda_rows: Set[int] = set()
    for rows in sfda_index.values():
        for row in rows:
            rid = id(row)
            if rid in seen_sfda_rows:
                continue
            seen_sfda_rows.add(rid)
            ha_row = str(row.get("is_high_alert") or "") in ("1", "true", "True")
            raw_form = str(row.get("dosage_form") or "")
            raw_tr = str(row.get("trade_name_en") or row.get("trade_name") or "")
            raw_ar = str(row.get("trade_name_ar") or "")
            clean_tr = _clean_sfda_display_name(raw_tr)
            if clean_tr:
                upsert(
                    clean_tr,
                    arabic_name=raw_ar,
                    dosage_form=_infer_dosage_form(raw_form, raw_tr),
                    high_alert=ha_row,
                    official_ar=bool(raw_ar.strip()),
                )
            clean_sci = _clean_sfda_display_name(str(row.get("scientific_name") or ""))
            if clean_sci:
                upsert(
                    clean_sci,
                    arabic_name="",
                    dosage_form=_infer_dosage_form(raw_form, raw_tr),
                    high_alert=ha_row,
                    official_ar=False,
                )

    for k, pset in partner_links.items():
        if k in by_key:
            by_key[k].partners.update(pset)

    entries = sorted(by_key.values(), key=lambda e: e.en_key)
    by_ar_fold: Dict[str, List[_VocabDrug]] = defaultdict(list)
    for entry in entries:
        if entry.ar_fold:
            by_ar_fold[entry.ar_fold].append(entry)

    return _VerbalVocabIndex(entries=entries, by_en_key=by_key, by_ar_fold=dict(by_ar_fold))


def _get_vocab_index(ml_engine: Any) -> _VerbalVocabIndex:
    sfda_obj = getattr(ml_engine, "sfda_index", None)
    cache_key = id(sfda_obj) if sfda_obj is not None else 0
    cached = _VOCAB_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with _VOCAB_LOCK:
        cached = _VOCAB_CACHE.get(cache_key)
        if cached is not None:
            return cached
        built = _build_vocab_index(ml_engine)
        _VOCAB_CACHE[cache_key] = built
        return built


def _validate_zero_pii_utterance(spoken_text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(spoken_text or "")).strip()
    if not cleaned:
        raise ValueError("spoken_text must be a non-empty medication utterance.")
    if len(cleaned) > 160:
        raise ValueError("spoken_text exceeds 160-character verbal order limit.")
    if (
        _EMAIL_PII_RE.search(cleaned)
        or _LONG_ID_PII_RE.search(cleaned)
        or _PII_KEYWORD_RE.search(cleaned)
    ):
        raise ValueError(
            "Zero-PII policy violation: spoken_text must contain only medication terms, never patient identifiers."
        )
    return cleaned


def _extract_spoken_arabic_core(spoken_text: str) -> str:
    raw_ar = norm_arabic(spoken_text)
    stripped = _AR_STOP_UNITS_RE.sub(" ", raw_ar)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return stripped if len(stripped) >= 2 else raw_ar


def _arabic_phonetic_similarity(
    fold_a: str,
    skel_a: str,
    sdx_a: str,
    fold_b: str,
    skel_b: str,
    sdx_b: str,
) -> float:
    if not fold_a or not fold_b:
        return 0.0
    if fold_a == fold_b:
        return 1.0
    r_fold = fuzz.ratio(fold_a, fold_b) / 100.0
    r_jw = jaro_winkler(fold_a, fold_b)
    r_skel = fuzz.ratio(skel_a, skel_b) / 100.0
    r_sdx = fuzz.ratio(sdx_a, sdx_b) / 100.0
    return float(
        np.clip(0.46 * r_fold + 0.24 * r_jw + 0.18 * r_skel + 0.12 * r_sdx, 0.0, 1.0)
    )


def _english_phonetic_similarity(
    en_clean_a: str,
    en_skel_a: str,
    en_meta_a: str,
    cand: _VocabDrug,
) -> float:
    if not en_clean_a or not cand.en_clean:
        return 0.0
    if en_clean_a == cand.en_clean:
        return 1.0
    r_en = fuzz.ratio(en_clean_a, cand.en_clean) / 100.0
    r_jw = jaro_winkler(en_clean_a, cand.en_clean)
    r_skel = fuzz.ratio(en_skel_a, cand.en_skel) / 100.0 if (en_skel_a and cand.en_skel) else r_en
    r_meta = fuzz.ratio(en_meta_a, cand.en_meta) / 100.0 if (en_meta_a and cand.en_meta) else r_skel
    return float(
        np.clip(0.38 * r_en + 0.24 * r_jw + 0.20 * r_skel + 0.18 * r_meta, 0.0, 1.0)
    )


def _batch_score_v50(
    query_drug_en: str,
    candidates: List[_VocabDrug],
    ml_engine: Any,
) -> Dict[str, Tuple[float, Dict[str, float]]]:
    """
    Score `(query_drug_en, cand.drug_name)` for all distinct candidates in a single
    vectorized V5.0 Bilingual LightGBM + native `pred_contrib=True` TreeSHAP call.
    """
    out: Dict[str, Tuple[float, Dict[str, float]]] = {}
    if not candidates:
        return out

    sfda_index: Dict[str, List[Dict[str, Any]]] = getattr(ml_engine, "sfda_index", None) or {}
    v50_active = (
        bool(getattr(ml_engine, "v50_active", False))
        and getattr(ml_engine, "v50_booster", None) is not None
    )

    if v50_active:
        n_cands = len(candidates)
        X_batch = np.empty((n_cands, 56), dtype=np.float32)
        for idx, cand in enumerate(candidates):
            vec, _ = build_v50_feature_vector_and_texts(query_drug_en, cand.drug_name, sfda_index)
            X_batch[idx] = vec

        raw_preds = np.clip(
            np.asarray(ml_engine.v50_booster.predict(X_batch), dtype=np.float64).ravel(),
            0.0,
            1.0,
        )
        v50_cal = getattr(ml_engine, "v50_calibrator", None)
        if v50_cal is not None:
            probs = np.clip(
                np.asarray(v50_cal.predict(raw_preds), dtype=np.float64).ravel(),
                0.0,
                1.0,
            )
        else:
            probs = raw_preds

        contribs = np.asarray(
            ml_engine.v50_booster.predict(X_batch, pred_contrib=True),
            dtype=np.float64,
        ).reshape(n_cands, -1)

        for idx, cand in enumerate(candidates):
            shap_groups = compute_v50_shap_groups(contribs[idx, :-1])
            out[cand.en_key] = (float(probs[idx]), shap_groups)
        return out

    # Graceful V3.4 fallback when V5.0 booster is unavailable
    for cand in candidates:
        res = ml_engine.predict_pair(query_drug_en, cand.drug_name)
        prob = float(res.get("calibrated_probability", 0.0))
        groups = res.get("shap_groups") or {
            "arabic_phonetic": 33.33,
            "english_lexical": 33.34,
            "saudi_sfda_context": 33.33,
        }
        out[cand.en_key] = (prob, groups)
    return out


def _build_cbahi_mm5_readback(
    top_matches: List[Dict[str, Any]],
    high_alert_ban: bool,
) -> Dict[str, Any]:
    if len(top_matches) >= 2:
        t1 = top_matches[0]["tall_man_label"]
        t2 = top_matches[1]["tall_man_label"]
        a1 = top_matches[0]["arabic_name"]
        a2 = top_matches[1]["arabic_name"]
        spell_en = f"{t1} vs {t2}"
        spell_ar = f"{t1} [{a1}] مقابل {t2} [{a2}]"
    elif len(top_matches) == 1:
        t1 = top_matches[0]["tall_man_label"]
        a1 = top_matches[0]["arabic_name"]
        spell_en = t1
        spell_ar = f"{t1} [{a1}]"
    else:
        spell_en = "Tall-Man drug spelling"
        spell_ar = "التهجئة الحرفية الفارقة"

    policy_en = (
        "CBAHI MM.5 HIGH-ALERT VERBAL BAN: Verbal/telephone orders for High-Alert medications are strictly PROHIBITED except during immediate life-threatening emergencies/codes; require electronic CPOE order entry."
        if high_alert_ban
        else "CBAHI MM.5 MANDATORY READ-BACK: Complete all 3 read-back & Tall-Man spell-back verifications with the prescriber before accepting a verbal order."
    )
    policy_ar = (
        "حظر سباهي (CBAHI MM.5) للأدوية عالية الخطورة: يُمنع قبول الأوامر الشفهية أو الهاتفية للأدوية عالية الخطورة إلا في حالات الإنعاش والطوارئ المهددة للحياة فوراً، ويلزم إدخال أمر إلكتروني."
        if high_alert_ban
        else "التحقق الإلزامي (سباهي CBAHI MM.5): استكمل خطوات إعادة القراءة والتهجئة الثلاث مع الطبيب الواصف قبل اعتماد الأمر الشفهي."
    )

    step1_en = (
        f"1. Tall-Man Phonetic Spell-Back: Read back and spell the medication letter-by-letter ({spell_en}) to eliminate sound-alike LASA confusion."
    )
    step2_en = (
        "2. Confirm Therapeutic Indication: Verify the active clinical diagnosis and therapeutic indication to ensure the intended drug class matches."
    )
    step3_en = (
        "3. Confirm Exact Numeric Dose & Route: Read back each digit of the exact strength, dosage form, frequency, and administration route (zero error-prone abbreviations)."
    )

    step1_ar = (
        f"1. إعادة التهجئة بالأحرف الفارقة (Tall-Man): أعد نطق وتهجئة اسم الدواء حرفاً بحرف ({spell_ar}) لاستبعاد الالتباس الصوتي."
    )
    step2_ar = (
        "2. تأكيد الاستطباب العلاجي: تحقق من التشخيص والغرض العلاجي مع الطبيب الواصف لمطابقة الفئة الدوائية المقصودة."
    )
    step3_ar = (
        "3. تأكيد الجرعة الرقمية ومسار الإعطاء: أعد قراءة التركيز الرقمي الدقيق والشكل الصيدلاني والتكرار ومسار الإعطاء كاملاً بدون اختصارات."
    )

    return {
        "standard": "CBAHI MM.5",
        "high_alert_restricted": high_alert_ban,
        "policy_en": policy_en,
        "policy_ar": policy_ar,
        "en": [step1_en, step2_en, step3_en],
        "ar": [step1_ar, step2_ar, step3_ar],
        "items": [
            {
                "id": "tall_man_spellback",
                "step": 1,
                "en": step1_en,
                "ar": step1_ar,
            },
            {
                "id": "therapeutic_indication",
                "step": 2,
                "en": step2_en,
                "ar": step2_ar,
            },
            {
                "id": "numeric_dose_route",
                "step": 3,
                "en": step3_en,
                "ar": step3_ar,
            },
        ],
    }


def screen_verbal_order(
    spoken_text: str,
    language: str,
    ml_engine: Any,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Screen a spoken Arabic or English medication utterance for phonetic LASA
    confusions using V5.0 Bilingual LightGBM + 3-group TreeSHAP and CBAHI MM.5 rules.
    """
    t0 = time.perf_counter()
    cleaned_spoken = _validate_zero_pii_utterance(spoken_text)
    safe_top_k = max(1, min(int(top_k or 5), 15))
    _ = str(language or "ar-SA").strip()

    vocab = _get_vocab_index(ml_engine)
    detected_script = "arabic" if _AR_CHAR_RE.search(cleaned_spoken) else "latin"

    anchor: Optional[_VocabDrug] = None
    if detected_script == "arabic":
        ar_core = _extract_spoken_arabic_core(cleaned_spoken)
        ar_fold = arabic_articulatory_fold(ar_core)
        if not ar_fold:
            raise ValueError("Unable to extract Arabic phonetic tokens from spoken_text.")
        ar_skel = arabic_consonant_skeleton(ar_fold)
        ar_sdx = arabic_soundex(ar_fold)

        # Resolve exact or near-exact Arabic vocabulary anchor if present
        exact_ar_hits = vocab.by_ar_fold.get(ar_fold) or []
        if exact_ar_hits:
            anchor = exact_ar_hits[0]
        else:
            best_ar_sim = 0.0
            for entry in vocab.entries:
                sim = _arabic_phonetic_similarity(
                    ar_fold, ar_skel, ar_sdx, entry.ar_fold, entry.ar_skel, entry.ar_soundex
                )
                if sim > best_ar_sim:
                    best_ar_sim = sim
                    if sim >= 0.88:
                        anchor = entry

        en_probe = anchor.en_clean if anchor is not None else re.sub(
            r"[^a-z]", "", arabic_to_latin_phonetic(ar_core)
        )
    else:
        en_base = clean_drug_base(cleaned_spoken) or norm_str(cleaned_spoken)
        en_probe = re.sub(r"[^a-z]", "", en_base)
        if not en_probe:
            raise ValueError("Unable to extract Latin medication tokens from spoken_text.")
        ar_translit = en_to_ar_phonetic(en_base)
        ar_fold = arabic_articulatory_fold(ar_translit)
        ar_skel = arabic_consonant_skeleton(ar_fold)
        ar_sdx = arabic_soundex(ar_fold)

        if en_base in vocab.by_en_key:
            anchor = vocab.by_en_key[en_base]
        else:
            first_tok = en_base.split()[0] if en_base else ""
            if first_tok in vocab.by_en_key:
                anchor = vocab.by_en_key[first_tok]
            else:
                best_en_ratio = 0.0
                for entry in vocab.entries:
                    r = fuzz.ratio(en_probe, entry.en_clean) / 100.0
                    if r > best_en_ratio:
                        best_en_ratio = r
                        if r >= 0.90:
                            anchor = entry

    en_skel_probe = en_consonant_skeleton(en_probe)
    en_meta_probe = _metaphone_lite(en_probe)
    anchor_partners: Set[str] = set(anchor.partners) if anchor is not None else set()

    # Stage 1: Bilingual phonetic retrieval across SFDA + Tier-1 LASA vocabulary
    stage1_scored: List[Tuple[float, float, float, _VocabDrug]] = []
    for entry in vocab.entries:
        ar_sim = _arabic_phonetic_similarity(
            ar_fold, ar_skel, ar_sdx, entry.ar_fold, entry.ar_skel, entry.ar_soundex
        )
        en_sim = _english_phonetic_similarity(en_probe, en_skel_probe, en_meta_probe, entry)
        sdx_bonus = 0.06 if (ar_sdx and ar_sdx == entry.ar_soundex) else 0.0
        partner_bonus = 0.28 if entry.en_key in anchor_partners else 0.0
        anchor_bonus = 0.35 if (anchor is not None and entry.en_key == anchor.en_key) else 0.0

        if detected_script == "arabic":
            retrieval_score = 0.62 * ar_sim + 0.38 * en_sim + sdx_bonus + partner_bonus + anchor_bonus
        else:
            retrieval_score = 0.42 * ar_sim + 0.58 * en_sim + sdx_bonus + partner_bonus + anchor_bonus

        stage1_scored.append((retrieval_score, ar_sim, en_sim, entry))

    stage1_scored.sort(key=lambda item: -item[0])
    shortlist = stage1_scored[:24]

    # Stage 2: Exact V5.0 Bilingual LightGBM + 3-Group TreeSHAP batch scoring
    query_drug_name = (
        anchor.drug_name
        if anchor is not None
        else (cleaned_spoken if detected_script == "latin" else en_probe)
    )
    query_en_key = anchor.en_key if anchor is not None else clean_drug_base(query_drug_name)

    distinct_cands = [item[3] for item in shortlist if item[3].en_key != query_en_key]
    v50_scores = _batch_score_v50(query_drug_name, distinct_cands, ml_engine)

    # Identify the highest-risk distinct confusion partner for Tall-Man & anchor pairing
    best_partner: Optional[_VocabDrug] = None
    best_partner_rank = -1.0
    for _ret_s, ar_s, en_s, cand in shortlist:
        if cand.en_key == query_en_key:
            continue
        prob, _groups = v50_scores.get(
            cand.en_key,
            (0.0, {"arabic_phonetic": 33.33, "english_lexical": 33.34, "saudi_sfda_context": 33.33}),
        )
        p_rank = prob + (0.20 if cand.en_key in anchor_partners else 0.0) + 0.15 * max(ar_s, en_s)
        if p_rank > best_partner_rank:
            best_partner_rank = p_rank
            best_partner = cand

    ranked_confusions: List[Tuple[float, Dict[str, Any]]] = []
    for _ret_s, ar_sim, en_sim, cand in shortlist:
        is_exact_anchor = cand.en_key == query_en_key
        if is_exact_anchor:
            if best_partner is not None and best_partner.en_key in v50_scores:
                v50_prob, shap_groups = v50_scores[best_partner.en_key]
                tml = _build_tall_man(cand.drug_name, best_partner.drug_name)
            else:
                v50_prob = max(ar_sim, en_sim)
                shap_groups = {
                    "arabic_phonetic": 33.33,
                    "english_lexical": 33.34,
                    "saudi_sfda_context": 33.33,
                }
                tml = cand.drug_name
            sort_priority = 2.0 + v50_prob
        else:
            v50_prob, shap_groups = v50_scores[cand.en_key]
            tml = _build_tall_man(cand.drug_name, query_drug_name)
            is_known_partner = cand.en_key in anchor_partners
            phon_blend = 0.55 * ar_sim + 0.45 * en_sim if detected_script == "arabic" else 0.45 * ar_sim + 0.55 * en_sim
            sort_priority = (
                0.62 * v50_prob
                + 0.38 * phon_blend
                + (0.22 if is_known_partner else 0.0)
            )

        ranked_confusions.append(
            (
                sort_priority,
                {
                    "drug_name": cand.drug_name,
                    "arabic_name": cand.arabic_name,
                    "tall_man_label": tml,
                    "v50_risk_score": round(float(v50_prob), 4),
                    "v50_risk_pct": round(float(v50_prob) * 100.0, 2),
                    "arabic_phonetic_sim": round(float(ar_sim), 4),
                    "high_alert": bool(cand.high_alert),
                    "dosage_form": cand.dosage_form,
                    "shap_groups": shap_groups,
                },
            )
        )

    ranked_confusions.sort(key=lambda item: -item[0])
    top_phonetic_confusions = [item[1] for item in ranked_confusions[:safe_top_k]]

    high_alert_verbal_ban = bool(
        any(m["high_alert"] for m in top_phonetic_confusions)
        or _is_cbahi_high_alert(cleaned_spoken)
        or (anchor is not None and anchor.high_alert)
    )

    cbahi_mm5_readback = _build_cbahi_mm5_readback(
        top_phonetic_confusions, high_alert_verbal_ban
    )
    model_version = str(getattr(ml_engine, "model_version", "v5.0-deep-bilingual-arabic-sfda"))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "spoken_text": cleaned_spoken,
        "detected_script": detected_script,
        "arabic_phonetic_fold": ar_fold,
        "arabic_soundex_code": ar_sdx,
        "high_alert_verbal_ban": high_alert_verbal_ban,
        "top_phonetic_confusions": top_phonetic_confusions,
        "cbahi_mm5_readback": cbahi_mm5_readback,
        "model_version": model_version,
        "latency_ms": latency_ms,
        "zero_pii_verified": True,
    }
