"""
Safe-Dose V5.0 — Lightweight Production 56-Feature Bilingual Extractor
======================================================================
1:1 inference-only extraction of `STUDENT_FEATURE_NAMES` (56 features) and
`build_v50_feature_vector_and_texts` from `backend/ml/train_v50_rtx4060_deep_beast.py`
with ZERO train/serve skew and ZERO heavy training dependencies (NO PyTorch,
NO Optuna, NO CatBoost, NO XGBoost, NO scikit-learn).

Feature Groups (56 total):
  - Group A (`english_lexical`, indices 0..19, 20 features):
    English Orthographic, Phonetic, LCS, N-Gram & Tall-Man Divergence
  - Group B (`arabic_phonetic`, indices 20..37, 18 features):
    Arabic Phonetic, Articulatory, Soundex, Root-Skeleton & Syllable Engine
  - Group C (`saudi_sfda_context`, indices 38..55, 18 features):
    Saudi SFDA Clinical Context & Non-Linear Cross-Lingual Interactions
"""

from __future__ import annotations

import csv
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Domain Constants & Clinical Normalization (1:1 with train_v50)
# ---------------------------------------------------------------------------

ROUTE_GROUPS: dict[str, str] = {
    "oral": "systemic_enteral",
    "po": "systemic_enteral",
    "tablet": "systemic_enteral",
    "capsule": "systemic_enteral",
    "syrup": "systemic_enteral",
    "sublingual": "systemic_enteral",
    "iv": "parenteral",
    "intravenous": "parenteral",
    "im": "parenteral",
    "intramuscular": "parenteral",
    "sc": "parenteral",
    "subcutaneous": "parenteral",
    "injection": "parenteral",
    "infusion": "parenteral",
    "vial": "parenteral",
    "ampoule": "parenteral",
    "topical": "topical_local",
    "cream": "topical_local",
    "ointment": "topical_local",
    "gel": "topical_local",
    "ophthalmic": "ophthalmic_otic",
    "eye": "ophthalmic_otic",
    "otic": "ophthalmic_otic",
    "ear": "ophthalmic_otic",
    "nasal": "respiratory",
    "inhalation": "respiratory",
    "inhaler": "respiratory",
    "rectal": "rectal_vaginal",
    "vaginal": "rectal_vaginal",
}

HIGH_ALERT_TOKENS: tuple[str, ...] = (
    "vinblastine", "vincristine", "methotrexate", "cisplatin", "doxorubicin", "paclitaxel",
    "insulin", "humalog", "humulin", "novorapid", "novolog", "lantus",
    "heparin", "enoxaparin", "warfarin", "rivaroxaban", "apixaban", "dabigatran",
    "morphine", "fentanyl", "oxycodone", "hydromorphone", "tramadol", "meperidine",
    "potassium chloride", "magnesium sulfate", "epinephrine", "norepinephrine",
    "dopamine", "dobutamine", "amiodarone", "digoxin", "propofol", "midazolam",
    "glipizide", "glyburide", "glibenclamide", "glimepiride", "oxytocin", "hydralazine",
)

AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_AR_RE = re.compile(r"[^\u0621-\u064A\s]")

AR_ARTICULATORY_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ع": "ا", "ء": "ا",
    "ب": "ب", "پ": "ب",
    "ف": "ف", "ڤ": "ف",
    "ت": "ت", "ط": "ت", "ة": "ت",
    "د": "د", "ض": "د", "ذ": "د", "ظ": "د",
    "س": "س", "ص": "س", "ث": "س", "ز": "س",
    "ش": "ش",
    "ق": "ك", "ك": "ك", "ج": "ك", "غ": "ك", "گ": "ك",
    "ه": "ه", "ح": "ه", "خ": "ه",
    "ي": "ي", "ى": "ي", "ئ": "ي",
    "و": "و", "ؤ": "و",
    "ل": "ل", "م": "م", "ن": "ن", "ر": "ر",
})

AR_SOUNDEX_MAP: dict[str, str] = {
    "ب": "1", "ف": "1", "م": "1",
    "ت": "2", "د": "2", "ل": "2", "ن": "2", "ر": "2",
    "س": "3", "ش": "3",
    "ك": "4",
    "ه": "5",
}

EN_TO_AR_DIGRAPHS: list[tuple[str, str]] = [
    ("ph", "ف"), ("sh", "ش"), ("ch", "ش"), ("th", "ث"), ("kh", "خ"),
    ("gh", "غ"), ("ck", "ك"), ("qu", "كو"), ("tion", "شن"), ("sion", "جن"),
    ("cyn", "سين"), ("cin", "سين"), ("zin", "زين"), ("zol", "زول"),
    ("pril", "بريل"), ("olol", "ولول"), ("statin", "ستاتين"),
    ("mycin", "مايسين"), ("cillin", "سيلين"), ("pam", "بام"),
    ("dine", "دين"), ("pine", "بين"), ("xine", "كسين"), ("tine", "تين"),
]

EN_TO_AR_CHARS: dict[str, str] = {
    "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "ي", "f": "ف", "g": "ج",
    "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل", "m": "م", "n": "ن",
    "o": "و", "p": "ب", "q": "ق", "r": "ر", "s": "س", "t": "ت", "u": "و",
    "v": "ف", "w": "و", "x": "كس", "y": "ي", "z": "ز",
}

STUDENT_FEATURE_NAMES: list[str] = [
    # Group A: English Orthographic, Phonetic & Edit-Op (20)
    "en_ratio",
    "en_partial_ratio",
    "en_token_sort",
    "en_bi_sim",
    "en_soft_bigram",
    "en_prefix_match",
    "en_suffix_match",
    "en_len_ratio",
    "en_first_char_match",
    "en_last_char_match",
    "en_consonant_skeleton_sim",
    "en_vowel_pattern_sim",
    "en_jaro_winkler",
    "en_lcs_ratio",
    "en_bigram_jaccard",
    "en_trigram_jaccard",
    "en_4gram_jaccard",
    "en_prefix_3_sim",
    "en_suffix_3_sim",
    "en_middle_diff_score",
    # Group B: Arabic Phonetic, Articulatory & Syllable Engine (18)
    "ar_raw_ratio",
    "ar_phonetic_ratio",
    "ar_articulatory_skeleton_sim",
    "ar_soundex_match",
    "ar_bi_sim",
    "ar_soft_bigram",
    "ar_prefix_3_sim",
    "ar_suffix_3_sim",
    "ar_syllable_diff",
    "ar_first_phoneme_match",
    "ar_last_phoneme_match",
    "ar_has_official_sfda_name",
    "ar_jaro_winkler",
    "ar_lcs_ratio",
    "ar_trigram_jaccard",
    "ar_cons_bigram_sim",
    "ar_middle_diff_score",
    "ar_vowel_len_ratio",
    # Group C: Saudi SFDA Clinical Context & Non-Linear Interactions (18)
    "same_route_group",
    "same_dosage_form",
    "strength_log_ratio",
    "strength_exact_match",
    "any_high_alert",
    "both_high_alert",
    "both_in_sfda",
    "same_manufacturer",
    "en_ar_phonetic_max",
    "en_ar_phonetic_harmonic",
    "tallman_edge_vs_mid_ratio",
    "high_alert_x_phonetic_interaction",
    "en_ar_phonetic_min",
    "en_ar_phonetic_abs_diff",
    "en_ar_bisim_product",
    "edge_sim_mean",
    "pref_x_suff_trap",
    "len_diff_abs_norm",
]

# Exact index slices for 3-group TreeSHAP aggregation
GROUP_EN_LEXICAL_SLICE = slice(0, 20)
GROUP_AR_PHONETIC_SLICE = slice(20, 38)
GROUP_SAUDI_SFDA_SLICE = slice(38, 56)

V50_FEATURE_LABELS_EN: dict[str, str] = {
    # Group A (20)
    "en_ratio": "English Spelling Similarity",
    "en_partial_ratio": "English Substring Overlap",
    "en_token_sort": "Token-Sorted English Match",
    "en_bi_sim": "English BI-SIM Alignment",
    "en_soft_bigram": "English Soft-Bigram Similarity",
    "en_prefix_match": "English Shared Prefix Ratio",
    "en_suffix_match": "English Shared Suffix Ratio",
    "en_len_ratio": "English Name Length Ratio",
    "en_first_char_match": "Identical Leading Letter (EN)",
    "en_last_char_match": "Identical Trailing Letter (EN)",
    "en_consonant_skeleton_sim": "English Consonant Skeleton Match",
    "en_vowel_pattern_sim": "English Vowel Cadence Match",
    "en_jaro_winkler": "English Jaro-Winkler Similarity",
    "en_lcs_ratio": "English Longest Common Subsequence",
    "en_bigram_jaccard": "English 2-Gram Jaccard Overlap",
    "en_trigram_jaccard": "English 3-Gram Jaccard Overlap",
    "en_4gram_jaccard": "English 4-Gram Jaccard Overlap",
    "en_prefix_3_sim": "English First-3-Char Similarity",
    "en_suffix_3_sim": "English Last-3-Char Similarity",
    "en_middle_diff_score": "Tall-Man Core Divergence (EN)",
    # Group B (18)
    "ar_raw_ratio": "Arabic Script Visual Similarity",
    "ar_phonetic_ratio": "Arabic Articulatory Phonetic Match",
    "ar_articulatory_skeleton_sim": "Arabic Root-Consonant Skeleton",
    "ar_soundex_match": "Arabic Clinical Soundex Match",
    "ar_bi_sim": "Arabic Phonetic BI-SIM Alignment",
    "ar_soft_bigram": "Arabic Soft-Bigram Phonetic Match",
    "ar_prefix_3_sim": "Arabic Opening 3-Phoneme Match",
    "ar_suffix_3_sim": "Arabic Ending 3-Phoneme Match",
    "ar_syllable_diff": "Arabic Syllable Length Delta",
    "ar_first_phoneme_match": "Identical Arabic Opening Phoneme",
    "ar_last_phoneme_match": "Identical Arabic Closing Phoneme",
    "ar_has_official_sfda_name": "Official SFDA Arabic Registry Name",
    "ar_jaro_winkler": "Arabic Phonetic Jaro-Winkler",
    "ar_lcs_ratio": "Arabic Phonetic LCS Alignment",
    "ar_trigram_jaccard": "Arabic 3-Phoneme Jaccard Overlap",
    "ar_cons_bigram_sim": "Arabic Consonant-Root Bigram Match",
    "ar_middle_diff_score": "Arabic Medial Phoneme Divergence",
    "ar_vowel_len_ratio": "Arabic Long-Vowel Rhythm Ratio",
    # Group C (18)
    "same_route_group": "Shared SFDA Administration Route",
    "same_dosage_form": "Matching SFDA Dosage Form",
    "strength_log_ratio": "SFDA Strength Proximity Ratio",
    "strength_exact_match": "Identical SFDA Unit Strength",
    "any_high_alert": "ISMP / SFDA High-Alert Medication",
    "both_high_alert": "Dual High-Alert Medication Pair",
    "both_in_sfda": "Dual Registered SFDA Formulary Pair",
    "same_manufacturer": "Shared SFDA Marketing Holder",
    "en_ar_phonetic_max": "Peak Bilingual EN/AR Phonetic Risk",
    "en_ar_phonetic_harmonic": "Bilingual EN/AR Harmonic Resonance",
    "tallman_edge_vs_mid_ratio": "Edge-vs-Core Look-Alike Trap",
    "high_alert_x_phonetic_interaction": "High-Alert × Bilingual Phonetic Risk",
    "en_ar_phonetic_min": "Joint Bilingual EN/AR Floor Score",
    "en_ar_phonetic_abs_diff": "Cross-Script EN/AR Asymmetry",
    "en_ar_bisim_product": "Bilingual BI-SIM Joint Product",
    "edge_sim_mean": "Bilingual Prefix/Suffix Edge Mean",
    "pref_x_suff_trap": "Simultaneous Prefix × Suffix Trap",
    "len_diff_abs_norm": "Normalized Character Length Delta",
}

V50_FEATURE_LABELS_AR: dict[str, str] = {
    # Group A (20)
    "en_ratio": "التشابه الإملائي الإنجليزي الكلي",
    "en_partial_ratio": "تطابق المقاطع الجزئية بالإنجليزية",
    "en_token_sort": "تشابه مفردات الاسم الإنجليزي",
    "en_bi_sim": "محاذاة المقاطع الثنائية الإنجليزية (BI-SIM)",
    "en_soft_bigram": "التقارب الثنائي المرن للحروف الإنجليزية",
    "en_prefix_match": "نسبة تطابق بادئة الاسم الإنجليزي",
    "en_suffix_match": "نسبة تطابق لاحقة الاسم الإنجليزي",
    "en_len_ratio": "تقارب طول الاسمين بالإنجليزية",
    "en_first_char_match": "تطابق الحرف الاستهلالي الإنجليزي",
    "en_last_char_match": "تطابق الحرف الختامي الإنجليزي",
    "en_consonant_skeleton_sim": "تشابه هيكل الصوامت الإنجليزية",
    "en_vowel_pattern_sim": "تشابه إيقاع حروف العلة الإنجليزية",
    "en_jaro_winkler": "تطابق جاورو-وينكلر الإنجليزي (Jaro-Winkler)",
    "en_lcs_ratio": "أطول تسلسل حروف مشترك بالإنجليزية",
    "en_bigram_jaccard": "تقاطع الثنائيات الحرفية الإنجليزية",
    "en_trigram_jaccard": "تقاطع الثلاثيات الحرفية الإنجليزية",
    "en_4gram_jaccard": "تقاطع الرباعيات الحرفية الإنجليزية",
    "en_prefix_3_sim": "تشابه أول 3 حروف إنجليزية",
    "en_suffix_3_sim": "تشابه آخر 3 حروف إنجليزية",
    "en_middle_diff_score": "تباين القلب الفارق (Tall-Man)",
    # Group B (18)
    "ar_raw_ratio": "التشابه البصري بالرسم العربي",
    "ar_phonetic_ratio": "تطابق مخارج الحروف العربية المتقاربة",
    "ar_articulatory_skeleton_sim": "تشابه الجذر الصامتي للنطق العربي",
    "ar_soundex_match": "تطابق البصمة الصوتية العربية (Soundex)",
    "ar_bi_sim": "محاذاة المقاطع الصوتية العربية (BI-SIM)",
    "ar_soft_bigram": "التقارب الصوتي الثنائي المرن بالعربية",
    "ar_prefix_3_sim": "تطابق أول 3 وحدات صوتية عربية",
    "ar_suffix_3_sim": "تطابق آخر 3 وحدات صوتية عربية",
    "ar_syllable_diff": "فرق عدد المقاطع الصوتية العربية",
    "ar_first_phoneme_match": "تطابق المخرج الصوتي الاستهلالي بالعربية",
    "ar_last_phoneme_match": "تطابق المخرج الصوتي الختامي بالعربية",
    "ar_has_official_sfda_name": "توفر اسم تجاري عربي رسمي في SFDA",
    "ar_jaro_winkler": "التشابه الصوتي العربي (Jaro-Winkler)",
    "ar_lcs_ratio": "أطول تسلسل صوتي عربي مشترك",
    "ar_trigram_jaccard": "تقاطع الثلاثيات الصوتية العربية",
    "ar_cons_bigram_sim": "تطابق ثنائيات الجذر الصامتي العربي",
    "ar_middle_diff_score": "تباين المقاطع الوسطى في النطق العربي",
    "ar_vowel_len_ratio": "تقارب إيقاع حروف المد العربية",
    # Group C (18)
    "same_route_group": "تطابق مسار الإعطاء في سجل SFDA",
    "same_dosage_form": "تطابق الشكل الصيدلاني في سجل SFDA",
    "strength_log_ratio": "تقارب التركيز الدوائي في SFDA",
    "strength_exact_match": "تطابق التركيز والجرعة القياسية",
    "any_high_alert": "أحد الدواءين عالي الخطورة (ISMP / SFDA)",
    "both_high_alert": "كلا الدواءين عالي الخطورة (High-Alert)",
    "both_in_sfda": "كلا الدواءين مسجلان في دليل SFDA",
    "same_manufacturer": "تطابق الشركة الصانعة المسجلة",
    "en_ar_phonetic_max": "ذروة الخطر الصوتي ثنائي اللغة (عربي/إنجليزي)",
    "en_ar_phonetic_harmonic": "التوافق التناغمي الصوتي (عربي × إنجليزي)",
    "tallman_edge_vs_mid_ratio": "مصيدة تطابق الأطراف وتشابه الوسط",
    "high_alert_x_phonetic_interaction": "تفاعل الخطورة العالية مع التشابه الصوتي",
    "en_ar_phonetic_min": "الحد الأدنى المشترك للتشابه ثنائي اللغة",
    "en_ar_phonetic_abs_diff": "التباين الصوتي عبر اللغتين",
    "en_ar_bisim_product": "حاصل ضرب المحاذاة الثنائية للغتين",
    "edge_sim_mean": "متوسط تشابه البدايات والنهايات باللغتين",
    "pref_x_suff_trap": "مصيدة تطابق البادئة واللاحقة معاً",
    "len_diff_abs_norm": "فرق الطول النسبي المعياري للاسمين",
}


# ---------------------------------------------------------------------------
# 2. Pure-Python Phonetic, Alignment & Similarity Primitives (1:1 with train_v50)
# ---------------------------------------------------------------------------

def norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def clean_drug_base(s: str) -> str:
    txt = norm_str(s)
    txt = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|l|iu|units|%|u/ml)\b", "", txt)
    txt = re.sub(r"[^a-z0-9\s\-]", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def norm_arabic(s: str) -> str:
    txt = AR_DIACRITICS_RE.sub("", str(s or ""))
    txt = NON_AR_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def en_to_ar_phonetic(en_name: str) -> str:
    s = re.sub(r"[^a-z]", "", clean_drug_base(en_name))
    if not s:
        return ""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        matched = False
        for dg, ar_val in EN_TO_AR_DIGRAPHS:
            if s.startswith(dg, i):
                out.append(ar_val)
                i += len(dg)
                matched = True
                break
        if matched:
            continue
        ch = s[i]
        if ch == "c" and i + 1 < n and s[i + 1] in ("e", "i", "y"):
            out.append("س")
        else:
            out.append(EN_TO_AR_CHARS.get(ch, ""))
        i += 1
    res = "".join(out)
    return re.sub(r"(.)\1+", r"\1", res)


def arabic_articulatory_fold(ar_text: str) -> str:
    cleaned = norm_arabic(ar_text).replace(" ", "")
    folded = cleaned.translate(AR_ARTICULATORY_MAP)
    return re.sub(r"(.)\1+", r"\1", folded)


def arabic_consonant_skeleton(ar_folded: str) -> str:
    skel = re.sub(r"[اوي]", "", ar_folded)
    return skel if skel else ar_folded


def arabic_soundex(ar_folded: str) -> str:
    if not ar_folded:
        return ""
    first = ar_folded[0]
    codes = [first]
    prev = AR_SOUNDEX_MAP.get(first, "")
    for ch in ar_folded[1:]:
        code = AR_SOUNDEX_MAP.get(ch, "")
        if code and code != prev:
            codes.append(code)
            prev = code
    return "".join(codes[:5]).ljust(5, "0")


def en_consonant_skeleton(s: str) -> str:
    base = re.sub(r"[^a-z]", "", s)
    base = base.replace("ph", "f").replace("z", "s").replace("q", "k")
    skel = re.sub(r"[aeiouy]", "", base)
    return re.sub(r"(.)\1+", r"\1", skel)


def en_vowel_pattern(s: str) -> str:
    return "".join(ch for ch in re.sub(r"[^a-z]", "", s) if ch in "aeiouy")


def jaro_winkler(a: str, b: str, p: float = 0.1) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    max_dist = max(la, lb) // 2 - 1
    if max_dist < 0:
        max_dist = 0
    a_match = [False] * la
    b_match = [False] * lb
    matches = 0
    for i in range(la):
        start = max(0, i - max_dist)
        end = min(i + max_dist + 1, lb)
        for j in range(start, end):
            if not b_match[j] and a[i] == b[j]:
                a_match[i] = True
                b_match[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    t = 0
    k = 0
    for i in range(la):
        if a_match[i]:
            while not b_match[k]:
                k += 1
            if a[i] != b[k]:
                t += 1
            k += 1
    jaro = (matches / la + matches / lb + (matches - t / 2.0) / matches) / 3.0
    prefix = 0
    for i in range(min(4, la, lb)):
        if a[i] == b[i]:
            prefix += 1
        else:
            break
    return jaro + prefix * p * (1.0 - jaro)


def lcs_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n] / max(m, n)


def ngram_jaccard(a: str, b: str, n: int) -> float:
    if not a or not b:
        return 0.0
    if len(a) < n or len(b) < n:
        return fuzz.ratio(a, b) / 100.0
    sa = {a[i : i + n] for i in range(len(a) - n + 1)}
    sb = {b[i : i + n] for i in range(len(b) - n + 1)}
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def bi_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la < 2 or lb < 2:
        return fuzz.ratio(a, b) / 100.0
    bg_a = [a[i : i + 2] for i in range(la - 1)]
    bg_b = [b[i : i + 2] for i in range(lb - 1)]
    m, n = len(bg_a), len(bg_b)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ga = bg_a[i - 1]
        for j in range(1, n + 1):
            gb = bg_b[j - 1]
            sim = 1.0 if ga == gb else (0.5 if (ga[0] == gb[0] or ga[1] == gb[1]) else 0.0)
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + sim)
    return dp[m][n] / max(m, n)


def soft_bigram_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return fuzz.ratio(a, b) / 100.0
    bg_a = [a[i : i + 2] for i in range(len(a) - 1)]
    bg_b = [b[i : i + 2] for i in range(len(b) - 1)]
    total = 0.0
    for ga in bg_a:
        best = 0.0
        for gb in bg_b:
            if ga == gb:
                best = 1.0
                break
            if ga[0] == gb[1] and ga[1] == gb[0]:
                best = max(best, 0.75)
            elif ga[0] == gb[0] or ga[1] == gb[1]:
                best = max(best, 0.5)
        total += best
    return total / max(len(bg_a), len(bg_b))


def common_prefix_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return k / max(len(a), len(b))


def common_suffix_ratio(a: str, b: str) -> float:
    return common_prefix_ratio(a[::-1], b[::-1])


def extract_route_group(route: str, form: str) -> str:
    blob = f"{route} {form}".lower()
    for key, grp in ROUTE_GROUPS.items():
        if key in blob:
            return grp
    return "unknown"


def extract_strength_mg(strength: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mcg|ug|mg|g|ml|%|iu|units)?", str(strength or "").lower())
    if not m:
        return -1.0
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit in ("mcg", "ug"):
        return val / 1000.0
    if unit == "g":
        return val * 1000.0
    return val


# ---------------------------------------------------------------------------
# 3. SFDA Formulary Loader & 56-Feature Bilingual Extractor (1:1 with train_v50)
# ---------------------------------------------------------------------------

def load_sfda_metadata(csv_path: Path) -> dict[str, list[dict[str, Any]]]:
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not csv_path.exists():
        logger.warning("%s not found — using transliteration fallback for Arabic names.", csv_path)
        return by_key
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for col in ("scientific_name", "trade_name", "trade_name_en", "generic_name"):
                val = norm_str(row.get(col, ""))
                if val:
                    by_key[val].append(row)
                    first_tok = val.split()[0]
                    if len(first_tok) >= 4:
                        by_key[first_tok].append(row)
    return by_key


def pick_sfda_record(drug_name: str, by_key: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    key = clean_drug_base(drug_name)
    if key in by_key:
        return by_key[key][0]
    first_tok = key.split()[0] if key else ""
    if first_tok in by_key:
        return by_key[first_tok][0]
    return {}


def get_arabic_name(drug_name: str, rec: dict[str, Any]) -> tuple[str, float]:
    for col in ("trade_name_ar", "trade_ar", "arabic_name", "scientific_name_ar"):
        val = norm_arabic(rec.get(col, ""))
        if len(val) >= 3:
            return val, 1.0
    return en_to_ar_phonetic(drug_name), 0.0


def build_v50_feature_vector_and_texts(
    drug_a: str,
    drug_b: str,
    sfda_index: dict[str, list[dict[str, Any]]],
) -> tuple[np.ndarray, dict[str, str]]:
    """
    Compute the exact 56-feature float32 vector matching `STUDENT_FEATURE_NAMES`
    in `train_v50_rtx4060_deep_beast.py` (100% zero train/serve skew).
    """
    a_clean = re.sub(r"\s+", "", clean_drug_base(drug_a))
    b_clean = re.sub(r"\s+", "", clean_drug_base(drug_b))
    a_tok = clean_drug_base(drug_a)
    b_tok = clean_drug_base(drug_b)

    # --- Group A: English Orthographic, Phonetic & Edit-Op (20) ---
    en_ratio = fuzz.ratio(a_clean, b_clean) / 100.0
    en_partial = fuzz.partial_ratio(a_clean, b_clean) / 100.0
    en_token_sort = fuzz.token_sort_ratio(a_tok, b_tok) / 100.0
    en_bisim = bi_sim(a_clean, b_clean)
    en_sbigram = soft_bigram_sim(a_clean, b_clean)
    en_pref = common_prefix_ratio(a_clean, b_clean)
    en_suff = common_suffix_ratio(a_clean, b_clean)
    en_len_ratio = min(len(a_clean), len(b_clean)) / max(len(a_clean), len(b_clean), 1)
    en_first = 1.0 if (a_clean and b_clean and a_clean[0] == b_clean[0]) else 0.0
    en_last = 1.0 if (a_clean and b_clean and a_clean[-1] == b_clean[-1]) else 0.0
    en_cons = fuzz.ratio(en_consonant_skeleton(a_clean), en_consonant_skeleton(b_clean)) / 100.0
    en_vow = fuzz.ratio(en_vowel_pattern(a_clean), en_vowel_pattern(b_clean)) / 100.0
    en_jw = jaro_winkler(a_clean, b_clean)
    en_lcs = lcs_ratio(a_clean, b_clean)
    en_bg_jac = ngram_jaccard(a_clean, b_clean, 2)
    en_tg_jac = ngram_jaccard(a_clean, b_clean, 3)
    en_4g_jac = ngram_jaccard(a_clean, b_clean, 4)
    en_pref3 = fuzz.ratio(a_clean[:3], b_clean[:3]) / 100.0
    en_suff3 = fuzz.ratio(a_clean[-3:], b_clean[-3:]) / 100.0
    mid_a = a_clean[2:-2] if len(a_clean) > 4 else a_clean
    mid_b = b_clean[2:-2] if len(b_clean) > 4 else b_clean
    en_mid_diff = 1.0 - (fuzz.ratio(mid_a, mid_b) / 100.0)

    # --- Group B: Arabic Phonetic, Articulatory & Syllable Engine (18) ---
    rec_a = pick_sfda_record(drug_a, sfda_index)
    rec_b = pick_sfda_record(drug_b, sfda_index)
    ar_a_raw, has_ar_a = get_arabic_name(drug_a, rec_a)
    ar_b_raw, has_ar_b = get_arabic_name(drug_b, rec_b)

    ar_a_fold = arabic_articulatory_fold(ar_a_raw)
    ar_b_fold = arabic_articulatory_fold(ar_b_raw)
    ar_a_skel = arabic_consonant_skeleton(ar_a_fold)
    ar_b_skel = arabic_consonant_skeleton(ar_b_fold)

    ar_raw_ratio = fuzz.ratio(ar_a_raw.replace(" ", ""), ar_b_raw.replace(" ", "")) / 100.0
    ar_phon_ratio = fuzz.ratio(ar_a_fold, ar_b_fold) / 100.0
    ar_skel_sim = fuzz.ratio(ar_a_skel, ar_b_skel) / 100.0
    ar_sdx = fuzz.ratio(arabic_soundex(ar_a_fold), arabic_soundex(ar_b_fold)) / 100.0
    ar_bisim = bi_sim(ar_a_fold, ar_b_fold)
    ar_sbigram = soft_bigram_sim(ar_a_fold, ar_b_fold)
    ar_pref3 = fuzz.ratio(ar_a_fold[:3], ar_b_fold[:3]) / 100.0
    ar_suff3 = fuzz.ratio(ar_a_fold[-3:], ar_b_fold[-3:]) / 100.0
    ar_syl_diff = abs(len(ar_a_fold) - len(ar_b_fold)) / max(len(ar_a_fold), len(ar_b_fold), 1)
    ar_first = 1.0 if (ar_a_fold and ar_b_fold and ar_a_fold[0] == ar_b_fold[0]) else 0.0
    ar_last = 1.0 if (ar_a_fold and ar_b_fold and ar_a_fold[-1] == ar_b_fold[-1]) else 0.0
    ar_has_official = 1.0 if (has_ar_a > 0.5 and has_ar_b > 0.5) else (0.5 if (has_ar_a + has_ar_b) > 0.5 else 0.0)
    ar_jw = jaro_winkler(ar_a_fold, ar_b_fold)
    ar_lcs = lcs_ratio(ar_a_fold, ar_b_fold)
    ar_tg_jac = ngram_jaccard(ar_a_fold, ar_b_fold, 3)
    ar_cons_bg = ngram_jaccard(ar_a_skel, ar_b_skel, 2)
    ar_mid_a = ar_a_fold[2:-2] if len(ar_a_fold) > 4 else ar_a_fold
    ar_mid_b = ar_b_fold[2:-2] if len(ar_b_fold) > 4 else ar_b_fold
    ar_mid_diff = 1.0 - (fuzz.ratio(ar_mid_a, ar_mid_b) / 100.0)
    ar_vow_a = sum(1 for c in ar_a_fold if c in "اوي")
    ar_vow_b = sum(1 for c in ar_b_fold if c in "اوي")
    ar_vow_len_ratio = min(ar_vow_a + 1, ar_vow_b + 1) / max(ar_vow_a + 1, ar_vow_b + 1)

    # --- Group C: Saudi SFDA Clinical Context & Non-Linear Interactions (18) ---
    route_a = extract_route_group(rec_a.get("route", ""), rec_a.get("dosage_form", ""))
    route_b = extract_route_group(rec_b.get("route", ""), rec_b.get("dosage_form", ""))
    same_route = 1.0 if (route_a != "unknown" and route_a == route_b) else 0.0

    form_a = norm_str(rec_a.get("dosage_form", ""))
    form_b = norm_str(rec_b.get("dosage_form", ""))
    same_form = 1.0 if (form_a and form_b and fuzz.ratio(form_a, form_b) >= 75.0) else 0.0

    str_a = extract_strength_mg(rec_a.get("strength", "") or drug_a)
    str_b = extract_strength_mg(rec_b.get("strength", "") or drug_b)
    if str_a > 0 and str_b > 0:
        strength_log_ratio = min(str_a, str_b) / max(str_a, str_b)
        strength_exact = 1.0 if abs(str_a - str_b) < 1e-6 else 0.0
    else:
        strength_log_ratio = 0.0
        strength_exact = 0.0

    ha_a = 1.0 if any(tok in a_tok for tok in HIGH_ALERT_TOKENS) else 0.0
    ha_b = 1.0 if any(tok in b_tok for tok in HIGH_ALERT_TOKENS) else 0.0
    any_ha = 1.0 if (ha_a or ha_b) else 0.0
    both_ha = 1.0 if (ha_a and ha_b) else 0.0
    both_sfda = 1.0 if (rec_a and rec_b) else 0.0

    mfg_a = norm_str(rec_a.get("manufacturer", ""))
    mfg_b = norm_str(rec_b.get("manufacturer", ""))
    same_mfg = 1.0 if (mfg_a and mfg_b and mfg_a == mfg_b) else 0.0

    en_ar_max = max(en_bisim, ar_bisim, ar_phon_ratio)
    en_ar_harm = (2.0 * en_bisim * ar_bisim) / max(en_bisim + ar_bisim, 1e-6)
    mid_sim = 1.0 - en_mid_diff
    edge_vs_mid = ((en_pref + en_suff) * 0.5) - (mid_sim * 0.5)
    ha_x_phon = any_ha * en_ar_max
    en_ar_min = min(en_bisim, ar_bisim)
    en_ar_abs_diff = abs(en_bisim - ar_bisim)
    en_ar_prod = en_bisim * ar_bisim
    edge_sim_mean = 0.25 * (en_pref3 + en_suff3 + ar_pref3 + ar_suff3)
    pref_x_suff = en_pref3 * en_suff3
    len_diff_abs_norm = abs(len(a_clean) - len(b_clean)) / max(len(a_clean), len(b_clean), 1)

    vec = np.array([
        # Group A (20)
        en_ratio, en_partial, en_token_sort, en_bisim, en_sbigram,
        en_pref, en_suff, en_len_ratio, en_first, en_last, en_cons, en_vow,
        en_jw, en_lcs, en_bg_jac, en_tg_jac, en_4g_jac, en_pref3, en_suff3, en_mid_diff,
        # Group B (18)
        ar_raw_ratio, ar_phon_ratio, ar_skel_sim, ar_sdx, ar_bisim, ar_sbigram,
        ar_pref3, ar_suff3, ar_syl_diff, ar_first, ar_last, ar_has_official,
        ar_jw, ar_lcs, ar_tg_jac, ar_cons_bg, ar_mid_diff, ar_vow_len_ratio,
        # Group C (18)
        same_route, same_form, strength_log_ratio, strength_exact,
        any_ha, both_ha, both_sfda, same_mfg,
        en_ar_max, en_ar_harm, edge_vs_mid, ha_x_phon,
        en_ar_min, en_ar_abs_diff, en_ar_prod, edge_sim_mean, pref_x_suff, len_diff_abs_norm,
    ], dtype=np.float32)

    texts = {
        "en_a": a_clean,
        "en_b": b_clean,
        "ar_a": ar_a_fold,
        "ar_b": ar_b_fold,
        "ar_skel_a": ar_a_skel,
        "ar_skel_b": ar_b_skel,
        "ar_raw_a": ar_a_raw,
        "ar_raw_b": ar_b_raw,
    }
    return vec, texts


def compute_v50_shap_groups(shap_vals: np.ndarray) -> dict[str, float]:
    """
    Aggregate 56-feature LightGBM native `pred_contrib=True` TreeSHAP values into
    3 normalized clinical attribution percentages summing strictly to 100.0%:
      - `arabic_phonetic`: Group B (indices 20..37, 18 features)
      - `english_lexical`: Group A (indices 0..19, 20 features)
      - `saudi_sfda_context`: Group C (indices 38..55, 18 features)
    """
    vals = np.asarray(shap_vals, dtype=np.float64).ravel()
    if vals.size < 56:
        return {
            "arabic_phonetic": 33.33,
            "english_lexical": 33.34,
            "saudi_sfda_context": 33.33,
        }

    abs_vals = np.abs(vals[:56])
    en_mag = float(np.sum(abs_vals[GROUP_EN_LEXICAL_SLICE]))
    ar_mag = float(np.sum(abs_vals[GROUP_AR_PHONETIC_SLICE]))
    sfda_mag = float(np.sum(abs_vals[GROUP_SAUDI_SFDA_SLICE]))
    total_mag = ar_mag + en_mag + sfda_mag

    if total_mag <= 1e-12:
        return {
            "arabic_phonetic": 33.33,
            "english_lexical": 33.34,
            "saudi_sfda_context": 33.33,
        }

    groups = {
        "arabic_phonetic": round((ar_mag / total_mag) * 100.0, 2),
        "english_lexical": round((en_mag / total_mag) * 100.0, 2),
        "saudi_sfda_context": round((sfda_mag / total_mag) * 100.0, 2),
    }
    residual = round(100.0 - sum(groups.values()), 2)
    if residual != 0.0:
        largest_key = max(groups, key=lambda k: groups[k])
        groups[largest_key] = round(max(0.0, groups[largest_key] + residual), 2)
    return groups
