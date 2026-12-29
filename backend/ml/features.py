"""
Safe-Dose V3.4 Bilingual Neurosymbolic LASA Feature Engine
----------------------------------------------------------
Shared identically between offline heavy training (RTX 4060 Teacher-Student
Distillation) and Render Free Tier (512 MB RAM) FastAPI inference.
Zero heavy dependencies: uses only standard library, numpy, scipy, rapidfuzz.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler, Levenshtein

# Curated ISMP / SFDA High-Alert medication root stems (lowercase)
HIGH_ALERT_STEMS = frozenset({
    "insulin", "heparin", "enoxaparin", "warfarin", "apixaban", "rivaroxaban",
    "dabigatran", "fondaparinux", "alteplase", "tenecteplase", "streptokinase",
    "vinblastine", "vincristine", "vinorelbine", "cisplatin", "carboplatin",
    "oxaliplatin", "doxorubicin", "daunorubicin", "epirubicin", "idarubicin",
    "paclitaxel", "docetaxel", "methotrexate", "fluorouracil", "cyclophosphamide",
    "ifosfamide", "cytarabine", "gemcitabine", "capecitabine", "imatinib",
    "morphine", "hydromorphone", "fentanyl", "oxycodone", "methadone",
    "tramadol", "meperidine", "pethidine", "sufentanil", "remifentanil",
    "potassium", "magnesium", "sodium chloride", "calcium", "dextrose",
    "epinephrine", "adrenaline", "norepinephrine", "noradrenaline", "dopamine",
    "dobutamine", "vasopressin", "phenylephrine", "isoproterenol", "milrinone",
    "lidocaine", "bupivacaine", "ropivacaine", "propofol", "midazolam",
    "ketamine", "rocuronium", "vecuronium", "succinylcholine", "suxamethonium",
    "cisatracurium", "atracurium", "pancuronium", "digoxin", "amiodarone",
    "nitroglycerin", "nitroprusside", "esmolol", "labetalol", "metoprolol",
    "glipizide", "glyburide", "glibenclamide", "glimepiride", "metformin",
    "oxytocin", "colchicine", "amphotericin", "vancomycin", "gentamicin",
    "amikacin", "tobramycin", "phenytoin", "fosphenytoin", "carbamazepine",
    "valproate", "lithium", "tacrolimus", "cyclosporine", "sirolimus",
    # Common Arabic high-alert stems
    "انسولين", "هيبارين", "وارفارين", "فنبلاستين", "فينكريستين", "مورفين",
    "فنتانيل", "بوتاسيوم", "ادرينالين", "ايبينيفرين", "دوبامين", "دوبيوتامين",
    "ديجوكسين", "امودارون", "بروبوفول", "ميدازولام", "ميثوتريكسات", "سيسبلاتين",
    "كاربوبلاتين", "دوكسوروبيسين", "جليبزيد", "جليبوريد", "ليدوكائين", "بوبيفاكائين",
})

# Arabic diacritics and tatweel
_AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")
_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\u0600-\u06FF\s]+")
_STRENGTH_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|ug|g|gm|ml|l|iu|units|%)\b", re.I)

# Dosage form buckets
_FORM_PATTERNS = {
    "injection": re.compile(r"\b(inj|injection|iv|im|sc|amp|ampoule|vial|infusion|prefilled|حقن|امبول)\b", re.I),
    "tablet": re.compile(r"\b(tab|tablet|caplet|film|coated|قرص|اقراص|حبة)\b", re.I),
    "capsule": re.compile(r"\b(cap|capsule|كبسول|كبسولة)\b", re.I),
    "syrup": re.compile(r"\b(syr|syrup|susp|suspension|oral solution|elixir|drops|شراب|معلق|نقط)\b", re.I),
    "topical": re.compile(r"\b(cream|oint|ointment|gel|lotion|patch|كريم|مرهم|جل)\b", re.I),
    "inhaler": re.compile(r"\b(inhaler|neb|nebulizer|spray|aerosol|بخاخ|استنشاق)\b", re.I),
    "eye_ear": re.compile(r"\b(ophth|ophthalmic|otic|eye|ear|قطرة)\b", re.I),
}

# Arabic to Latin phonetic transliteration bridge
_AR_TO_LATIN = {
    "ا": "a", "أ": "a", "إ": "i", "آ": "a", "ب": "b", "ت": "t", "ث": "s",
    "ج": "j", "ح": "h", "خ": "kh", "د": "d", "ذ": "z", "ر": "r", "ز": "z",
    "س": "s", "ش": "sh", "ص": "s", "ض": "d", "ط": "t", "ظ": "z", "ع": "a",
    "غ": "gh", "ف": "f", "ق": "k", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "ة": "a", "و": "o", "ي": "i", "ى": "a", "ئ": "i", "ؤ": "o",
    "ء": "", "پ": "p", "ڤ": "v", "چ": "ch", "گ": "g",
}

# Ordered list of all 34 features (strict contract between train & serve)
FEATURE_NAMES: List[str] = [
    "rf_ratio",
    "rf_partial_ratio",
    "rf_token_sort_ratio",
    "rf_wratio",
    "rf_qratio",
    "levenshtein_sim",
    "damerau_levenshtein_sim",
    "jaro_winkler_sim",
    "prefix_match_ratio",
    "suffix_match_ratio",
    "first3_match",
    "first4_match",
    "last3_match",
    "length_ratio",
    "abs_length_diff",
    "char_jaccard",
    "bigram_jaccard",
    "trigram_jaccard",
    "consonant_skeleton_sim",
    "vowel_pattern_sim",
    "soundex_sim",
    "metaphone_sim",
    "nysiis_sim",
    "arabic_ortho_sim",
    "arabic_phonetic_sim",
    "bilingual_bridge_sim",
    "poca_ortho_proxy",
    "poca_phonetic_proxy",
    "poca_combined_proxy",
    "tfidf_char_cosine",
    "either_high_alert",
    "both_high_alert",
    "same_dosage_form",
    "same_strength_pattern",
]

FEATURE_LABELS_EN: Dict[str, str] = {
    "rf_ratio": "Overall Spelling Similarity",
    "rf_partial_ratio": "Substring Spelling Overlap",
    "rf_token_sort_ratio": "Token-Sorted Name Similarity",
    "rf_wratio": "Weighted Fuzzy Name Similarity",
    "rf_qratio": "Quick Normalized Spelling Match",
    "levenshtein_sim": "Levenshtein Edit Similarity",
    "damerau_levenshtein_sim": "Transposition-Aware Edit Similarity",
    "jaro_winkler_sim": "Jaro-Winkler Prefix-Weighted Match",
    "prefix_match_ratio": "Shared Starting Prefix Ratio",
    "suffix_match_ratio": "Shared Ending Suffix Ratio",
    "first3_match": "Identical First 3 Characters",
    "first4_match": "Identical First 4 Characters",
    "last3_match": "Identical Last 3 Characters",
    "length_ratio": "Name Length Proportion",
    "abs_length_diff": "Character Length Difference",
    "char_jaccard": "Shared Character Set Overlap",
    "bigram_jaccard": "2-Character Substring Overlap",
    "trigram_jaccard": "3-Character Substring Overlap",
    "consonant_skeleton_sim": "Consonant Skeleton Similarity",
    "vowel_pattern_sim": "Vowel Rhythm Similarity",
    "soundex_sim": "Soundex Phonetic Similarity",
    "metaphone_sim": "Metaphone Pronunciation Match",
    "nysiis_sim": "NYSIIS Phonetic Code Match",
    "arabic_ortho_sim": "Arabic Script Visual Similarity",
    "arabic_phonetic_sim": "Arabic Confusable-Sound Similarity",
    "bilingual_bridge_sim": "Cross-Lingual AR/EN Phonetic Bridge",
    "poca_ortho_proxy": "FDA POCA Orthographic Proxy",
    "poca_phonetic_proxy": "FDA POCA Phonetic Proxy",
    "poca_combined_proxy": "FDA POCA Combined Score",
    "tfidf_char_cosine": "Character N-Gram TF-IDF Similarity",
    "either_high_alert": "ISMP/SFDA High-Alert Medication Flag",
    "both_high_alert": "Dual High-Alert Collision Flag",
    "same_dosage_form": "Matching Dosage Form",
    "same_strength_pattern": "Matching Strength/Concentration",
}

FEATURE_LABELS_AR: Dict[str, str] = {
    "rf_ratio": "التشابه الإملائي الكلي للاسمين",
    "rf_partial_ratio": "تطابق المقاطع الجزئية في الاسم",
    "rf_token_sort_ratio": "تشابه الكلمات بعد إعادة الترتيب",
    "rf_wratio": "التشابه الإملائي الموزون",
    "rf_qratio": "التطابق الإملائي السريع",
    "levenshtein_sim": "تشابه مسافة التعديل (Levenshtein)",
    "damerau_levenshtein_sim": "تشابه تبديل الحروف المتجاورة",
    "jaro_winkler_sim": "تطابق البداية والوزن الموضعي (Jaro-Winkler)",
    "prefix_match_ratio": "نسبة تطابق بداية الاسم (البادئة)",
    "suffix_match_ratio": "نسبة تطابق نهاية الاسم (اللاحقة)",
    "first3_match": "تطابق أول 3 حروف بالضبط",
    "first4_match": "تطابق أول 4 حروف بالضبط",
    "last3_match": "تطابق آخر 3 حروف بالضبط",
    "length_ratio": "تقارب طول الاسمين",
    "abs_length_diff": "الفرق في عدد الحروف",
    "char_jaccard": "نسبة الحروف المشتركة (Jaccard)",
    "bigram_jaccard": "تطابق المقاطع الثنائية للحروف",
    "trigram_jaccard": "تطابق المقاطع الثلاثية للحروف",
    "consonant_skeleton_sim": "تشابه هيكل الحروف الساكنة",
    "vowel_pattern_sim": "تشابه إيقاع حروف العلة",
    "soundex_sim": "التشابه الصوتي (Soundex)",
    "metaphone_sim": "تشابه النطق الصوتي (Metaphone)",
    "nysiis_sim": "التشابه الصوتي الطبي (NYSIIS)",
    "arabic_ortho_sim": "التشابه البصري بالرسم العربي",
    "arabic_phonetic_sim": "تشابه مخارج الحروف العربية المتقاربة",
    "bilingual_bridge_sim": "جسر النطق ثنائي اللغة (عربي/إنجليزي)",
    "poca_ortho_proxy": "مؤشر FDA POCA للتشابه البصري",
    "poca_phonetic_proxy": "مؤشر FDA POCA للتشابه الصوتي",
    "poca_combined_proxy": "الدرجة المجمعة لمؤشر FDA POCA",
    "tfidf_char_cosine": "تشابه بصمة المقاطع (Char TF-IDF)",
    "either_high_alert": "أحد الدواءين من الأدوية عالية الخطورة",
    "both_high_alert": "كلا الدواءين من الأدوية عالية الخطورة",
    "same_dosage_form": "تطابق الشكل الصيدلاني (حقن/أقراص)",
    "same_strength_pattern": "تطابق التركيز أو الجرعة",
}


def has_arabic(text: str) -> bool:
    return bool(_AR_CHAR_RE.search(text or ""))


def normalize_text(text: str) -> str:
    if not text:
        return ""
    s = _AR_DIACRITICS_RE.sub("", str(text).strip().lower())
    s = _NON_ALNUM_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_arabic_visual(text: str) -> str:
    s = normalize_text(text)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    s = s.replace("ة", "ه").replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
    return s


def normalize_arabic_phonetic(text: str) -> str:
    s = normalize_arabic_visual(text)
    # Collapse commonly confused Arabic phonemes in clinical speech
    trans = str.maketrans({
        "ذ": "ز", "ظ": "ز",
        "ث": "س", "ص": "س",
        "ض": "د",
        "ط": "ت",
        "ق": "ك",
        "ح": "ه",
    })
    return s.translate(trans)


def arabic_to_latin_phonetic(text: str) -> str:
    s = normalize_text(text)
    if not has_arabic(s):
        return s
    out = []
    for ch in s:
        out.append(_AR_TO_LATIN.get(ch, ch))
    return re.sub(r"\s+", " ", "".join(out)).strip()


def strip_strength_and_form(text: str) -> str:
    s = normalize_text(text)
    s = _STRENGTH_RE.sub("", s)
    for pat in _FORM_PATTERNS.values():
        s = pat.sub("", s)
    return re.sub(r"\s+", " ", s).strip() or normalize_text(text)


def extract_strengths(text: str) -> set:
    return {(m.group(1), m.group(2).lower()) for m in _STRENGTH_RE.finditer(text or "")}


def extract_dosage_form(text: str) -> Optional[str]:
    for form, pat in _FORM_PATTERNS.items():
        if pat.search(text or ""):
            return form
    return None


def is_high_alert(name: str, explicit_flag: Optional[bool] = None) -> int:
    if explicit_flag:
        return 1
    norm = normalize_arabic_visual(name)
    latin = arabic_to_latin_phonetic(name)
    for stem in HIGH_ALERT_STEMS:
        if stem in norm or stem in latin:
            return 1
    return 0


def _soundex(word: str) -> str:
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return ""
    mapping = {
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6",
    }
    first = w[0].upper()
    codes = [mapping.get(ch, "0") for ch in w[1:]]
    dedup = []
    prev = mapping.get(w[0], "0")
    for c in codes:
        if c != prev and c != "0":
            dedup.append(c)
        prev = c
    return (first + "".join(dedup) + "0000")[:6]


def _metaphone_lite(word: str) -> str:
    """Lightweight pharmacy-tuned Metaphone encoder (pure Python, fast)."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return ""
    # Common pharmaceutical phonetic equivalences
    replacements = [
        ("ph", "f"), ("ch", "x"), ("sh", "x"), ("th", "0"), ("ck", "k"),
        ("qu", "kw"), ("dg", "j"), ("gh", ""), ("kn", "n"), ("wr", "r"),
        ("ps", "s"), ("pt", "t"), ("rh", "r"), ("ce", "se"), ("ci", "si"),
        ("cy", "sy"), ("ge", "je"), ("gi", "ji"), ("gy", "jy"), ("c", "k"),
        ("q", "k"), ("v", "f"), ("z", "s"), ("x", "ks"),
    ]
    for src, dst in replacements:
        w = w.replace(src, dst)
    # Collapse consecutive duplicates
    out = [w[0]]
    for ch in w[1:]:
        if ch != out[-1]:
            out.append(ch)
    s = "".join(out)
    # Keep first char + strip non-leading vowels
    return s[0] + re.sub(r"[aeiouyh]", "", s[1:])


def _nysiis(word: str) -> str:
    """Pure-Python NYSIIS phonetic encoder tailored for medication names."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return ""
    for prefix, repl in [("mac", "mcc"), ("kn", "nn"), ("k", "c"), ("ph", "ff"), ("pf", "ff"), ("sch", "sss")]:
        if w.startswith(prefix):
            w = repl + w[len(prefix):]
            break
    for suffix, repl in [("ee", "y"), ("ie", "y"), ("dt", "d"), ("rt", "d"), ("rd", "d"), ("nt", "d"), ("nd", "d")]:
        if w.endswith(suffix):
            w = w[:-len(suffix)] + repl
            break
    first = w[0]
    body = re.sub(r"[aeiou]+", "a", w[1:])
    body = body.replace("q", "g").replace("z", "s").replace("m", "n").replace("k", "c")
    res = [first]
    for ch in body:
        if ch != res[-1]:
            res.append(ch)
    out = "".join(res)
    if len(out) > 1 and out.endswith("s"):
        out = out[:-1]
    if len(out) > 1 and out.endswith("a"):
        out = out[:-1]
    return out[:10]


def _ngram_jaccard(a: str, b: str, n: int) -> float:
    if not a or not b:
        return 0.0
    if len(a) < n or len(b) < n:
        return 1.0 if a == b else 0.0
    sa = {a[i:i + n] for i in range(len(a) - n + 1)}
    sb = {b[i:i + n] for i in range(len(b) - n + 1)}
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _common_suffix_len(a: str, b: str) -> int:
    return _common_prefix_len(a[::-1], b[::-1])


def _consonant_skeleton(s: str) -> str:
    return re.sub(r"[aeiouy\s]", "", s)


def _vowel_pattern(s: str) -> str:
    return re.sub(r"[^aeiouy]", "", s)


def extract_pair_features(
    drug_a: str,
    drug_b: str,
    tfidf_cosine: float = 0.0,
    high_alert_a: Optional[bool] = None,
    high_alert_b: Optional[bool] = None,
    drug_a_ar: Optional[str] = None,
    drug_b_ar: Optional[str] = None,
) -> np.ndarray:
    """Compute the exact 34-element float32 feature vector for a medication pair."""
    raw_a, raw_b = str(drug_a or ""), str(drug_b or "")
    core_a = strip_strength_and_form(raw_a)
    core_b = strip_strength_and_form(raw_b)

    # Bilingual Latin bridge for unified orthographic + phonetic computation
    lat_a = arabic_to_latin_phonetic(core_a)
    lat_b = arabic_to_latin_phonetic(core_b)

    if not lat_a or not lat_b:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    rf_ratio = fuzz.ratio(lat_a, lat_b) / 100.0
    rf_partial = fuzz.partial_ratio(lat_a, lat_b) / 100.0
    rf_token_sort = fuzz.token_sort_ratio(lat_a, lat_b) / 100.0
    rf_wratio = fuzz.WRatio(lat_a, lat_b) / 100.0
    rf_qratio = fuzz.QRatio(lat_a, lat_b) / 100.0

    lev_sim = Levenshtein.normalized_similarity(lat_a, lat_b)
    dlev_sim = DamerauLevenshtein.normalized_similarity(lat_a, lat_b)
    jw_sim = JaroWinkler.normalized_similarity(lat_a, lat_b, prefix_weight=0.1)

    max_len = max(len(lat_a), len(lat_b), 1)
    min_len = min(len(lat_a), len(lat_b))
    pref_len = _common_prefix_len(lat_a, lat_b)
    suff_len = _common_suffix_len(lat_a, lat_b)

    prefix_ratio = pref_len / max_len
    suffix_ratio = suff_len / max_len
    first3 = 1.0 if len(lat_a) >= 3 and len(lat_b) >= 3 and lat_a[:3] == lat_b[:3] else 0.0
    first4 = 1.0 if len(lat_a) >= 4 and len(lat_b) >= 4 and lat_a[:4] == lat_b[:4] else 0.0
    last3 = 1.0 if len(lat_a) >= 3 and len(lat_b) >= 3 and lat_a[-3:] == lat_b[-3:] else 0.0

    len_ratio = min_len / max_len
    abs_len_diff = float(abs(len(lat_a) - len(lat_b)))

    set_a, set_b = set(lat_a), set(lat_b)
    char_jaccard = len(set_a & set_b) / max(len(set_a | set_b), 1)
    bigram_jaccard = _ngram_jaccard(lat_a, lat_b, 2)
    trigram_jaccard = _ngram_jaccard(lat_a, lat_b, 3)

    cons_a, cons_b = _consonant_skeleton(lat_a), _consonant_skeleton(lat_b)
    cons_sim = fuzz.ratio(cons_a, cons_b) / 100.0 if cons_a and cons_b else 0.0
    vow_a, vow_b = _vowel_pattern(lat_a), _vowel_pattern(lat_b)
    vow_sim = fuzz.ratio(vow_a, vow_b) / 100.0 if vow_a and vow_b else 0.0

    # Phonetic suite (token-wise first word for clean drug root comparison)
    tok_a = lat_a.split()[0]
    tok_b = lat_b.split()[0]
    sdx_sim = fuzz.ratio(_soundex(tok_a), _soundex(tok_b)) / 100.0
    meta_sim = fuzz.ratio(_metaphone_lite(tok_a), _metaphone_lite(tok_b)) / 100.0
    nys_sim = fuzz.ratio(_nysiis(tok_a), _nysiis(tok_b)) / 100.0

    # Arabic & Bilingual G2P suite
    ar_a_src = drug_a_ar if drug_a_ar else (raw_a if has_arabic(raw_a) else "")
    ar_b_src = drug_b_ar if drug_b_ar else (raw_b if has_arabic(raw_b) else "")
    if ar_a_src and ar_b_src:
        ar_vis_a, ar_vis_b = normalize_arabic_visual(ar_a_src), normalize_arabic_visual(ar_b_src)
        ar_ph_a, ar_ph_b = normalize_arabic_phonetic(ar_a_src), normalize_arabic_phonetic(ar_b_src)
        arabic_ortho_sim = fuzz.ratio(ar_vis_a, ar_vis_b) / 100.0
        arabic_phonetic_sim = fuzz.ratio(ar_ph_a, ar_ph_b) / 100.0
    else:
        arabic_ortho_sim = lev_sim
        arabic_phonetic_sim = meta_sim

    bilingual_bridge_sim = 0.5 * jw_sim + 0.5 * meta_sim

    # FDA POCA-aligned proxies
    poca_ortho = 0.45 * lev_sim + 0.35 * jw_sim + 0.20 * bigram_jaccard
    poca_phonetic = 0.50 * meta_sim + 0.30 * nys_sim + 0.20 * sdx_sim
    poca_combined = 0.50 * poca_ortho + 0.50 * poca_phonetic

    # Clinical symbolic features
    ha_a = is_high_alert(raw_a, high_alert_a) or (is_high_alert(drug_a_ar or "") if drug_a_ar else 0)
    ha_b = is_high_alert(raw_b, high_alert_b) or (is_high_alert(drug_b_ar or "") if drug_b_ar else 0)
    either_ha = float(1 if (ha_a or ha_b) else 0)
    both_ha = float(1 if (ha_a and ha_b) else 0)

    form_a, form_b = extract_dosage_form(raw_a), extract_dosage_form(raw_b)
    same_form = 1.0 if (form_a and form_b and form_a == form_b) else 0.0

    str_a, str_b = extract_strengths(raw_a), extract_strengths(raw_b)
    same_strength = 1.0 if (str_a and str_b and bool(str_a & str_b)) else 0.0

    return np.array([
        rf_ratio, rf_partial, rf_token_sort, rf_wratio, rf_qratio,
        lev_sim, dlev_sim, jw_sim,
        prefix_ratio, suffix_ratio, first3, first4, last3,
        len_ratio, abs_len_diff,
        char_jaccard, bigram_jaccard, trigram_jaccard,
        cons_sim, vow_sim,
        sdx_sim, meta_sim, nys_sim,
        arabic_ortho_sim, arabic_phonetic_sim, bilingual_bridge_sim,
        poca_ortho, poca_phonetic, poca_combined,
        float(tfidf_cosine),
        either_ha, both_ha, same_form, same_strength,
    ], dtype=np.float32)


def compute_tfidf_cosines(vectorizer: Any, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
    """Vectorized batch char n-gram TF-IDF cosine similarity for pairs."""
    if not pairs:
        return np.zeros(0, dtype=np.float32)
    a_texts = [arabic_to_latin_phonetic(strip_strength_and_form(a)) for a, _ in pairs]
    b_texts = [arabic_to_latin_phonetic(strip_strength_and_form(b)) for _, b in pairs]
    mat_a = vectorizer.transform(a_texts)
    mat_b = vectorizer.transform(b_texts)
    # Since TfidfVectorizer outputs L2-normalized rows, row-wise dot product == cosine similarity
    cosines = np.asarray(mat_a.multiply(mat_b).sum(axis=1)).ravel()
    return np.clip(cosines, 0.0, 1.0).astype(np.float32)


def generate_tall_man_pair(drug_a: str, drug_b: str) -> Dict[str, str]:
    """Generate ISMP-style Tall Man Lettering highlighting diverging substrings."""
    a, b = str(drug_a or "").strip(), str(drug_b or "").strip()
    if not a or not b:
        return {"drug_a_tml": a, "drug_b_tml": b}
    if has_arabic(a) or has_arabic(b):
        # Arabic has no uppercase; wrap diverging segment with brackets for visual cue
        la, lb = a, b
        p = _common_prefix_len(la, lb)
        s = _common_suffix_len(la[p:], lb[p:])
        a_mid = la[p:len(la) - s] if s else la[p:]
        b_mid = lb[p:len(lb) - s] if s else lb[p:]
        a_suf = la[len(la) - s:] if s else ""
        b_suf = lb[len(lb) - s:] if s else ""
        return {
            "drug_a_tml": f"{la[:p]}【{a_mid}】{a_suf}" if a_mid else a,
            "drug_b_tml": f"{lb[:p]}【{b_mid}】{b_suf}" if b_mid else b,
        }
    la, lb = a.lower(), b.lower()
    p = _common_prefix_len(la, lb)
    s = _common_suffix_len(la[p:], lb[p:])
    a_mid = la[p:len(la) - s] if s else la[p:]
    b_mid = lb[p:len(lb) - s] if s else lb[p:]
    a_suf = la[len(la) - s:] if s else ""
    b_suf = lb[len(lb) - s:] if s else ""
    return {
        "drug_a_tml": f"{la[:p]}{a_mid.upper()}{a_suf}",
        "drug_b_tml": f"{lb[:p]}{b_mid.upper()}{b_suf}",
    }