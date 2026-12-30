"""
SFDA Human Drug List Ingestion & Normalization Pipeline (Priority 2 — V4.0)
---------------------------------------------------------------------------
Ingests official Saudi FDA (SFDA) Human Drug List files (.csv via stdlib `csv`,
and optional `.xlsx` via `openpyxl` if installed) into a lightweight SQLite WAL
database (`backend/data/sfda_formulary.db`).

Features:
- GS1 GTIN-14 barcode normalization (`zfill(14)` with non-digit stripping).
- Bilingual normalization: Arabic (strips harakat/tatweel, unifies أإآٱ->ا, ة->ه, ى->ي)
  and English (lowercase, whitespace-collapsed).
- Automatic ISMP / SFDA High-Alert Medication flagging (vinca alkaloids, insulins,
  anticoagulants, concentrated electrolytes, opioids, sulfonylureas).
- Built-in `ensure_sfda_db_seeded()` with 46 realistic Saudi-market SFDA registered
  medications (23 Saudi LASA & High-Alert pairs with `0628...` GS1 GTIN-14 codes)
  for zero-downtime Render startup, replaceable anytime via `--input <sfda.csv>`.
"""
from __future__ import annotations

import argparse
import csv
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SFDA_DB_PATH = BACKEND_DIR / "data" / "sfda_formulary.db"

# Arabic diacritics (harakat, Quranic marks) + tatweel
_AR_DIACRITICS_RE = re.compile(
    r"[\u0610-\u061A\u0640\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]"
)
_AR_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ة": "ه",
        "ى": "ي",
    }
)
_WHITESPACE_RE = re.compile(r"\s+")
_NON_DIGIT_RE = re.compile(r"\D+")
_TRAILING_FLOAT_ZERO_RE = re.compile(r"\.0+$")


def normalize_arabic(text: Any) -> str:
    """Normalize Arabic drug text: strip diacritics/tatweel and unify alef, teh marbuta, alef maksura."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = _AR_DIACRITICS_RE.sub("", raw).translate(_AR_CHAR_MAP)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_english(text: Any) -> str:
    """Normalize English drug text: lowercase and collapse internal whitespace."""
    raw = str(text or "").strip().lower()
    if not raw:
        return ""
    return _WHITESPACE_RE.sub(" ", raw).strip()


def normalize_gtin(raw_gtin: Any) -> str:
    """Normalize GS1 GTIN-8/12/13/14 barcode string to canonical 14-digit GTIN-14."""
    if raw_gtin is None:
        return ""
    s = _TRAILING_FLOAT_ZERO_RE.sub("", str(raw_gtin).strip())
    digits = _NON_DIGIT_RE.sub("", s)
    if not digits:
        return ""
    if len(digits) > 14:
        digits = digits[-14:]
    return digits.zfill(14)


def _first_alpha_en(norm_en: str) -> str:
    for ch in norm_en:
        if "a" <= ch <= "z":
            return ch
    return norm_en[:1] if norm_en else ""


def _first_alpha_ar(norm_ar: str) -> str:
    for ch in norm_ar:
        if "\u0600" <= ch <= "\u06FF":
            return ch
    return norm_ar[:1] if norm_ar else ""


def compute_gs1_gtin14(prefix_13: str) -> str:
    """Compute a GS1 Mod-10 valid 14-digit GTIN-14 from a 13-digit numeric stem (e.g. '0628108600010')."""
    digits = _NON_DIGIT_RE.sub("", prefix_13)
    if len(digits) == 12:
        digits = "0" + digits
    if len(digits) != 13:
        raise ValueError(f"Expected 12 or 13 stem digits for GTIN-14 check digit, got {prefix_13!r}")
    total = 0
    for idx, ch in enumerate(digits):
        weight = 3 if (idx % 2 == 0) else 1
        total += int(ch) * weight
    check_digit = (10 - (total % 10)) % 10
    return f"{digits}{check_digit}"


# ISMP / SFDA High-Alert Medication Class Detectors (EN + normalized AR)
_HIGH_ALERT_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    (
        "VINCA_ALKALOID",
        (
            "vinblastine",
            "vincristine",
            "vinorelbine",
            "vindesine",
            "فينبلاستين",
            "فينكريستين",
            "فينوريلبين",
        ),
    ),
    (
        "INSULIN",
        (
            "insulin",
            "humalog",
            "humulin",
            "novorapid",
            "novolin",
            "novomix",
            "lantus",
            "levemir",
            "tresiba",
            "apidra",
            "toujeo",
            "ryzodeg",
            "انسولين",
            "هيومالوج",
            "هيومولين",
            "لانتوس",
            "نوفورابيد",
            "تريسيبا",
        ),
    ),
    (
        "ANTICOAGULANT",
        (
            "warfarin",
            "coumadin",
            "heparin",
            "enoxaparin",
            "clexane",
            "dabigatran",
            "pradaxa",
            "rivaroxaban",
            "xarelto",
            "apixaban",
            "eliquis",
            "edoxaban",
            "fondaparinux",
            "argatroban",
            "bivalirudin",
            "وارفارين",
            "كومادين",
            "هيبارين",
            "انوكسابارين",
            "كليكسان",
            "دابيجاتران",
            "براداكسا",
            "ريفاروكسابان",
            "زاريلتو",
            "ابيكسابان",
            "اليكويس",
        ),
    ),
    (
        "CONCENTRATED_ELECTROLYTE",
        (
            "potassium chloride",
            "potassium phosphate",
            "hypertonic saline",
            "sodium chloride 3%",
            "sodium chloride 23.4%",
            "magnesium sulfate injection",
            "concentrate for infusion",
            "كلوريد البوتاسيوم المركز",
            "فوسفات البوتاسيوم",
            "كلوريد الصوديوم مفرط التوتر",
        ),
    ),
    (
        "OPIOID",
        (
            "morphine",
            "hydromorphone",
            "fentanyl",
            "remifentanil",
            "sufentanil",
            "alfentanil",
            "oxycodone",
            "methadone",
            "pethidine",
            "meperidine",
            "buprenorphine",
            "مورفين",
            "هيدرومورفون",
            "فنتانيل",
            "اوكسيكودون",
            "ميثادون",
            "بيثيدين",
        ),
    ),
    (
        "SULFONYLUREA",
        (
            "glimepiride",
            "amaryl",
            "glipizide",
            "glyburide",
            "glibenclamide",
            "daonil",
            "gliclazide",
            "diamicron",
            "chlorpropamide",
            "tolbutamide",
            "اماريل",
            "غليميبيريد",
            "جليميبيريد",
            "غليبيزيد",
            "جليبيزيد",
            "غليبوريد",
            "جليبوريد",
            "غليبنكلاميد",
            "جليبنكلاميد",
        ),
    ),
]

_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "y", "high", "high_alert", "high-alert"})


def detect_high_alert(
    scientific_name: str,
    trade_name_en: str = "",
    trade_name_ar: str = "",
    dosage_form: str = "",
    explicit_flag: Any = None,
) -> Tuple[bool, str]:
    """Determine `(is_high_alert, high_alert_class)` from ISMP/SFDA rules + explicit flag."""
    haystack_en = " | ".join(
        part
        for part in (
            normalize_english(scientific_name),
            normalize_english(trade_name_en),
            normalize_english(dosage_form),
        )
        if part
    )
    haystack_ar = " | ".join(
        part
        for part in (
            normalize_arabic(trade_name_ar),
            normalize_arabic(scientific_name),
        )
        if part
    )

    for ha_class, keywords in _HIGH_ALERT_RULES:
        for kw in keywords:
            if kw in haystack_en or (haystack_ar and kw in haystack_ar):
                # Guard potassium chloride oral tablets vs IV concentrate if needed:
                if ha_class == "CONCENTRATED_ELECTROLYTE" and kw == "potassium chloride":
                    if "tablet" in haystack_en or "capsule" in haystack_en:
                        continue
                return True, ha_class

    if explicit_flag is not None:
        if isinstance(explicit_flag, bool) and explicit_flag:
            return True, "EXPLICIT_HIGH_ALERT"
        if isinstance(explicit_flag, (int, float)) and int(explicit_flag) == 1:
            return True, "EXPLICIT_HIGH_ALERT"
        if normalize_english(explicit_flag) in _TRUTHY_STRINGS:
            return True, "EXPLICIT_HIGH_ALERT"

    return False, ""


# Flexible header aliases for official SFDA Human Drug List exports
_HEADER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "sfda_code": (
        "sfdacode",
        "registernumber",
        "registrationnumber",
        "regno",
        "registrationno",
        "sfdaregno",
        "drugcode",
        "code",
        "رقمالتسجيل",
    ),
    "gtin": (
        "gtin",
        "gtin14",
        "gtin13",
        "barcode",
        "gs1barcode",
        "packagegtin",
        "ean",
        "ean13",
        "باركود",
        "الباركود",
    ),
    "trade_name_en": (
        "tradenameen",
        "tradename",
        "brandname",
        "englishname",
        "productname",
        "commercialname",
        "drugname",
    ),
    "trade_name_ar": (
        "tradenamear",
        "arabictradename",
        "arabicname",
        "drugnamear",
        "الاسمالتجاري",
        "الاسماالتجاري",
    ),
    "scientific_name": (
        "scientificname",
        "genericname",
        "activeingredient",
        "inn",
        "substance",
        "الاسمالعلمي",
        "المادهالفعاله",
    ),
    "strength": (
        "strength",
        "strengthvalue",
        "concentration",
        "dose",
        "التركيز",
    ),
    "strength_unit": (
        "strengthunit",
        "unitofstrength",
        "unit",
        "وحدهالتركيز",
    ),
    "dosage_form": (
        "dosageform",
        "pharmaceuticalform",
        "form",
        "packageform",
        "الشكلالصيدلاني",
    ),
    "route": (
        "route",
        "administrationroute",
        "routeofadministration",
        "طريقهالاعطاء",
    ),
    "is_high_alert": (
        "ishighalert",
        "highalert",
        "ismphighalert",
        "highrisk",
    ),
}


def _clean_header_key(header: Any) -> str:
    raw = normalize_arabic(str(header or "")).lower()
    return re.sub(r"[^a-z0-9\u0600-\u06FF]+", "", raw)


def _resolve_header_map(headers: Iterable[Any]) -> Dict[str, str]:
    """Map canonical field names to actual CSV/XLSX column names."""
    cleaned_to_actual: Dict[str, str] = {}
    for h in headers:
        if h is None:
            continue
        actual = str(h)
        cleaned = _clean_header_key(actual)
        if cleaned and cleaned not in cleaned_to_actual:
            cleaned_to_actual[cleaned] = actual

    resolved: Dict[str, str] = {}
    for canonical, aliases in _HEADER_ALIASES.items():
        for alias in aliases:
            if alias in cleaned_to_actual:
                resolved[canonical] = cleaned_to_actual[alias]
                break
    return resolved


def init_sfda_schema(conn: sqlite3.Connection) -> str:
    """Initialize SQLite WAL schema and O(1) lookup/blocking indexes for `sfda_drugs`."""
    mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
    journal_mode = str(mode_row[0]).lower() if mode_row else "wal"
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sfda_drugs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sfda_code TEXT NOT NULL UNIQUE,
            gtin TEXT NOT NULL,
            trade_name_en TEXT NOT NULL,
            trade_name_ar TEXT NOT NULL DEFAULT '',
            trade_en_norm TEXT NOT NULL,
            trade_ar_norm TEXT NOT NULL DEFAULT '',
            trade_en_first_char TEXT NOT NULL DEFAULT '',
            trade_ar_first_char TEXT NOT NULL DEFAULT '',
            scientific_name TEXT NOT NULL,
            scientific_norm TEXT NOT NULL,
            strength TEXT NOT NULL DEFAULT '',
            dosage_form TEXT NOT NULL DEFAULT '',
            route TEXT NOT NULL DEFAULT '',
            is_high_alert INTEGER NOT NULL DEFAULT 0,
            high_alert_class TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT 'sfda_seed'
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sfda_gtin ON sfda_drugs(gtin);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sfda_code ON sfda_drugs(sfda_code);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sfda_scientific_norm ON sfda_drugs(scientific_norm);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sfda_trade_en_first_char ON sfda_drugs(trade_en_first_char);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sfda_trade_ar_first_char ON sfda_drugs(trade_ar_first_char);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sfda_trade_en_norm ON sfda_drugs(trade_en_norm);")
    conn.commit()
    return journal_mode


def _prepare_record(raw: Dict[str, Any], row_index: int, source: str) -> Optional[Tuple[Any, ...]]:
    trade_en = str(raw.get("trade_name_en") or "").strip()
    trade_ar = str(raw.get("trade_name_ar") or "").strip()
    scientific = str(raw.get("scientific_name") or "").strip()

    if not trade_en and not scientific and not trade_ar:
        return None
    if not trade_en:
        trade_en = scientific or trade_ar
    if not scientific:
        scientific = trade_en

    sfda_code = str(raw.get("sfda_code") or "").strip()
    gtin = normalize_gtin(raw.get("gtin"))
    if not sfda_code:
        sfda_code = f"SFDA-AUTO-{gtin[-8:] if gtin else row_index:06d}" if not gtin else f"SFDA-{gtin[-8:]}"

    strength = str(raw.get("strength") or "").strip()
    strength_unit = str(raw.get("strength_unit") or "").strip()
    if strength_unit and strength and strength_unit.lower() not in strength.lower():
        strength = f"{strength} {strength_unit}".strip()

    dosage_form = str(raw.get("dosage_form") or "").strip()
    route = str(raw.get("route") or "").strip()

    trade_en_norm = normalize_english(trade_en)
    trade_ar_norm = normalize_arabic(trade_ar)
    scientific_norm = normalize_english(scientific)

    ha_flag, ha_class = detect_high_alert(
        scientific_name=scientific,
        trade_name_en=trade_en,
        trade_name_ar=trade_ar,
        dosage_form=dosage_form,
        explicit_flag=raw.get("is_high_alert"),
    )

    return (
        sfda_code,
        gtin,
        trade_en,
        trade_ar,
        trade_en_norm,
        trade_ar_norm,
        _first_alpha_en(trade_en_norm),
        _first_alpha_ar(trade_ar_norm),
        scientific,
        scientific_norm,
        strength,
        dosage_form,
        route,
        1 if ha_flag else 0,
        ha_class,
        source,
    )


def _upsert_records(
    conn: sqlite3.Connection,
    records: Iterable[Dict[str, Any]],
    source: str,
    replace_all: bool = False,
) -> int:
    if replace_all:
        conn.execute("DELETE FROM sfda_drugs;")

    prepared: List[Tuple[Any, ...]] = []
    for idx, rec in enumerate(records, start=1):
        row = _prepare_record(rec, idx, source=source)
        if row is not None:
            prepared.append(row)

    conn.executemany(
        """
        INSERT INTO sfda_drugs (
            sfda_code, gtin, trade_name_en, trade_name_ar,
            trade_en_norm, trade_ar_norm, trade_en_first_char, trade_ar_first_char,
            scientific_name, scientific_norm, strength, dosage_form, route,
            is_high_alert, high_alert_class, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(sfda_code) DO UPDATE SET
            gtin = excluded.gtin,
            trade_name_en = excluded.trade_name_en,
            trade_name_ar = excluded.trade_name_ar,
            trade_en_norm = excluded.trade_en_norm,
            trade_ar_norm = excluded.trade_ar_norm,
            trade_en_first_char = excluded.trade_en_first_char,
            trade_ar_first_char = excluded.trade_ar_first_char,
            scientific_name = excluded.scientific_name,
            scientific_norm = excluded.scientific_norm,
            strength = excluded.strength,
            dosage_form = excluded.dosage_form,
            route = excluded.route,
            is_high_alert = excluded.is_high_alert,
            high_alert_class = excluded.high_alert_class,
            source = excluded.source;
        """,
        prepared,
    )
    conn.commit()
    return len(prepared)


def _iter_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    last_exc: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
        try:
            with open(csv_path, "r", encoding=enc, newline="") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    return []
                hmap = _resolve_header_map(reader.fieldnames)
                mapped_rows: List[Dict[str, Any]] = []
                for raw_row in reader:
                    item: Dict[str, Any] = {}
                    for canonical, col_name in hmap.items():
                        item[canonical] = raw_row.get(col_name, "")
                    mapped_rows.append(item)
                return mapped_rows
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    return []


def _iter_xlsx_rows(xlsx_path: Path) -> List[Dict[str, Any]]:
    try:
        import openpyxl  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Reading .xlsx SFDA files requires optional `openpyxl`. Convert to .csv or install openpyxl."
        ) from exc

    wb = openpyxl.load_workbook(filename=str(xlsx_path), read_only=True, data_only=True)
    try:
        ws = wb.active
        row_iter = ws.iter_rows(values_only=True)
        headers = next(row_iter, None)
        if not headers:
            return []
        header_list = [str(h) if h is not None else "" for h in headers]
        hmap = _resolve_header_map(header_list)
        col_indices = {canonical: header_list.index(col_name) for canonical, col_name in hmap.items()}
        mapped_rows: List[Dict[str, Any]] = []
        for values in row_iter:
            if not values:
                continue
            item: Dict[str, Any] = {}
            for canonical, idx in col_indices.items():
                val = values[idx] if idx < len(values) else ""
                item[canonical] = "" if val is None else str(val)
            mapped_rows.append(item)
        return mapped_rows
    finally:
        wb.close()


def ingest_sfda_file(
    input_path: Path | str,
    db_path: Optional[Path | str] = None,
    replace: bool = True,
) -> Dict[str, Any]:
    """Ingest an official SFDA CSV or XLSX file into the SQLite WAL formulary store."""
    src = Path(input_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"SFDA input file not found: {src}")

    target_db = Path(db_path).resolve() if db_path is not None else DEFAULT_SFDA_DB_PATH.resolve()
    target_db.parent.mkdir(parents=True, exist_ok=True)

    suffix = src.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        rows = _iter_xlsx_rows(src)
    else:
        rows = _iter_csv_rows(src)

    conn = sqlite3.connect(str(target_db))
    try:
        journal_mode = init_sfda_schema(conn)
        ingested = _upsert_records(conn, rows, source=f"sfda_file:{src.name}", replace_all=replace)
        total_rows = int(conn.execute("SELECT COUNT(*) FROM sfda_drugs;").fetchone()[0])
        high_alert_count = int(
            conn.execute("SELECT COUNT(*) FROM sfda_drugs WHERE is_high_alert = 1;").fetchone()[0]
        )
    finally:
        conn.close()

    return {
        "db_path": str(target_db),
        "journal_mode": journal_mode,
        "input_file": str(src),
        "ingested_rows": ingested,
        "total_rows": total_rows,
        "high_alert_rows": high_alert_count,
    }


# 46 Realistic Saudi-Market SFDA Registered Medications (23 LASA & High-Alert Pairs)
# GS1 Saudi Arabia prefix: 628 -> GTIN-14 starts with 0628 + valid Mod-10 check digit.
_SAUDI_SFDA_SEED_SPECS: List[Tuple[str, str, str, str, str, str, str, str]] = [
    # (sfda_code, gtin13_stem_with_leading_0, trade_en, trade_ar, scientific_name, strength, dosage_form, route)
    ("1-210-01", "0628108600001", "Losec", "لوسيك", "Omeprazole", "20 mg", "Capsule", "Oral"),
    ("1-210-02", "0628108600002", "Lasix", "لازيكس", "Furosemide", "40 mg", "Tablet", "Oral"),
    ("2-315-03", "0628108600003", "Amaryl", "أماريل", "Glimepiride", "2 mg", "Tablet", "Oral"),
    ("2-315-04", "0628108600004", "Reminyl", "ريمينيل", "Galantamine", "8 mg", "Capsule", "Oral"),
    ("3-118-05", "0628108600005", "Lamisil", "لاميزيل", "Terbinafine", "250 mg", "Tablet", "Oral"),
    ("3-118-06", "0628108600006", "Lamictal", "لاميكتال", "Lamotrigine", "100 mg", "Tablet", "Oral"),
    ("4-402-07", "0628108600007", "Celebrex", "سيليبريكس", "Celecoxib", "200 mg", "Capsule", "Oral"),
    ("4-402-08", "0628108600008", "Celexa", "سيليكسا", "Citalopram", "20 mg", "Tablet", "Oral"),
    ("5-512-09", "0628108600009", "Plavix", "بلافيكس", "Clopidogrel", "75 mg", "Tablet", "Oral"),
    ("5-512-10", "0628108600010", "Pradaxa", "براداكسا", "Dabigatran Etexilate", "150 mg", "Capsule", "Oral"),
    ("6-601-11", "0628108600011", "Humalog", "هيومالوج", "Insulin Lispro", "100 IU/mL", "Solution for Injection", "Subcutaneous"),
    ("6-601-12", "0628108600012", "Humulin", "هيومولين", "Insulin Human Regular", "100 IU/mL", "Solution for Injection", "Subcutaneous"),
    ("7-709-13", "0628108600013", "Vinblastine", "فينبلاستين", "Vinblastine Sulfate", "1 mg/mL", "Solution for Injection", "Intravenous"),
    ("7-709-14", "0628108600014", "Vincristine", "فينكريستين", "Vincristine Sulfate", "1 mg/mL", "Solution for Injection", "Intravenous"),
    ("8-224-15", "0628108600015", "Hydralazine", "هيدرالازين", "Hydralazine Hydrochloride", "25 mg", "Tablet", "Oral"),
    ("8-224-16", "0628108600016", "Hydroxyzine", "هيدروكسيزين", "Hydroxyzine Hydrochloride", "25 mg", "Tablet", "Oral"),
    ("9-330-17", "0628108600017", "Glipizide", "غليبيزيد", "Glipizide", "5 mg", "Tablet", "Oral"),
    ("9-330-18", "0628108600018", "Glyburide", "غليبوريد", "Glibenclamide", "5 mg", "Tablet", "Oral"),
    ("10-411-19", "0628108600019", "Ciprobay", "سيبروباي", "Ciprofloxacin", "500 mg", "Tablet", "Oral"),
    ("10-411-20", "0628108600020", "Cipralex", "سيبرالكس", "Escitalopram", "10 mg", "Tablet", "Oral"),
    ("11-508-21", "0628108600021", "Concor", "كونكور", "Bisoprolol Fumarate", "5 mg", "Tablet", "Oral"),
    ("11-508-22", "0628108600022", "Coversyl", "كوفيرسيل", "Perindopril Arginine", "5 mg", "Tablet", "Oral"),
    ("12-615-23", "0628108600023", "Voltaren", "فولتارين", "Diclofenac Sodium", "50 mg", "Tablet", "Oral"),
    ("12-615-24", "0628108600024", "Valsartan", "فالسارتان", "Valsartan", "80 mg", "Tablet", "Oral"),
    ("13-104-25", "0628108600025", "Augmentin", "أوجمنتين", "Amoxicillin / Clavulanic Acid", "1000 mg", "Tablet", "Oral"),
    ("13-104-26", "0628108600026", "Amoxil", "أموكسيل", "Amoxicillin", "500 mg", "Capsule", "Oral"),
    ("14-205-27", "0628108600027", "Panadol", "بنادول", "Paracetamol", "500 mg", "Tablet", "Oral"),
    ("14-205-28", "0628108600028", "Pantoloc", "بانتولوك", "Pantoprazole", "40 mg", "Tablet", "Oral"),
    ("15-319-29", "0628108600029", "Glucophage", "جلوكوفاج", "Metformin Hydrochloride", "500 mg", "Tablet", "Oral"),
    ("15-319-30", "0628108600030", "Glucovance", "جلوكوفانس", "Metformin / Glibenclamide", "500/5 mg", "Tablet", "Oral"),
    ("16-422-31", "0628108600031", "Lipitor", "ليبيتور", "Atorvastatin", "20 mg", "Tablet", "Oral"),
    ("16-422-32", "0628108600032", "Liptruzet", "ليبتروزيت", "Ezetimibe / Atorvastatin", "10/20 mg", "Tablet", "Oral"),
    ("17-530-33", "0628108600033", "Nexium", "نيكسيوم", "Esomeprazole", "40 mg", "Tablet", "Oral"),
    ("17-530-34", "0628108600034", "Norvasc", "نورفاسك", "Amlodipine Besylate", "5 mg", "Tablet", "Oral"),
    ("18-640-35", "0628108600035", "Euthyrox", "إيوثيروكس", "Levothyroxine Sodium", "100 mcg", "Tablet", "Oral"),
    ("18-640-36", "0628108600036", "Eucarbon", "إيوكاربون", "Senna / Rhubarb / Charcoal", "105 mg", "Tablet", "Oral"),
    ("19-710-37", "0628108600037", "Lantus", "لانتوس", "Insulin Glargine", "100 IU/mL", "Solution for Injection", "Subcutaneous"),
    ("19-710-38", "0628108600038", "Luvox", "لوفوكس", "Fluvoxamine Maleate", "100 mg", "Tablet", "Oral"),
    ("20-812-39", "0628108600039", "Coumadin", "كومادين", "Warfarin Sodium", "5 mg", "Tablet", "Oral"),
    ("20-812-40", "0628108600040", "Kemadrin", "كيمادرين", "Procyclidine Hydrochloride", "5 mg", "Tablet", "Oral"),
    ("21-901-41", "0628108600041", "Morphine", "مورفين", "Morphine Sulfate", "10 mg/mL", "Solution for Injection", "Intravenous"),
    ("21-901-42", "0628108600042", "Hydromorphone", "هيدرومورفون", "Hydromorphone Hydrochloride", "2 mg/mL", "Solution for Injection", "Intravenous"),
    ("22-115-43", "0628108600043", "Zyrtec", "زيرتك", "Cetirizine Hydrochloride", "10 mg", "Tablet", "Oral"),
    ("22-115-44", "0628108600044", "Zantac", "زانتاك", "Ranitidine", "150 mg", "Tablet", "Oral"),
    ("23-990-45", "0628108600045", "Potassium Chloride Concentrate", "كلوريد البوتاسيوم المركز", "Potassium Chloride", "2 mEq/mL", "Concentrate for Infusion", "Intravenous"),
    ("23-990-46", "0628108600046", "Sodium Chloride Hypertonic", "كلوريد الصوديوم مفرط التوتر", "Sodium Chloride 3%", "30 mg/mL", "Concentrate for Infusion", "Intravenous"),
]


def get_seed_sfda_records() -> List[Dict[str, Any]]:
    """Return the built-in 46 Saudi SFDA seed records with Mod-10 valid GS1 `0628...` GTIN-14s."""
    records: List[Dict[str, Any]] = []
    for code, stem13, tr_en, tr_ar, sci, strength, form, route in _SAUDI_SFDA_SEED_SPECS:
        records.append(
            {
                "sfda_code": code,
                "gtin": compute_gs1_gtin14(stem13),
                "trade_name_en": tr_en,
                "trade_name_ar": tr_ar,
                "scientific_name": sci,
                "strength": strength,
                "dosage_form": form,
                "route": route,
            }
        )
    return records


def ensure_sfda_db_seeded(
    db_path: Optional[Path | str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Ensure `backend/data/sfda_formulary.db` exists in WAL mode and contains at least
    the 46 Saudi-market SFDA registered medications if empty or missing.
    """
    target_db = Path(db_path).resolve() if db_path is not None else DEFAULT_SFDA_DB_PATH.resolve()
    target_db.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target_db))
    try:
        journal_mode = init_sfda_schema(conn)
        existing_count = int(conn.execute("SELECT COUNT(*) FROM sfda_drugs;").fetchone()[0])
        seeded_now = False
        if force or existing_count == 0:
            seed_records = get_seed_sfda_records()
            _upsert_records(conn, seed_records, source="sfda_builtin_saudi_seed", replace_all=force)
            existing_count = int(conn.execute("SELECT COUNT(*) FROM sfda_drugs;").fetchone()[0])
            seeded_now = True
        high_alert_count = int(
            conn.execute("SELECT COUNT(*) FROM sfda_drugs WHERE is_high_alert = 1;").fetchone()[0]
        )
    finally:
        conn.close()

    return {
        "db_path": str(target_db),
        "journal_mode": journal_mode,
        "seeded_now": seeded_now,
        "row_count": existing_count,
        "high_alert_rows": high_alert_count,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Saudi FDA (SFDA) Human Drug List CSV/XLSX into SQLite WAL store."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to official SFDA Human Drug List .csv (or .xlsx). Omit to seed built-in Saudi formulary.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(DEFAULT_SFDA_DB_PATH),
        help="Target SQLite database path (default: backend/data/sfda_formulary.db).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append/upsert into existing rows instead of replacing when --input is provided.",
    )
    parser.add_argument(
        "--force-seed",
        action="store_true",
        help="Reset DB to built-in 46 Saudi SFDA seed drugs when --input is omitted.",
    )
    args = parser.parse_args()

    if args.input:
        info = ingest_sfda_file(args.input, db_path=args.db, replace=not args.append)
    else:
        info = ensure_sfda_db_seeded(db_path=args.db, force=args.force_seed)
    print(info)


if __name__ == "__main__":
    _main()
