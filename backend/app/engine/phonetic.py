"""Layer 2 — Bilingual Arabic-English Phonetic Engine (Double Metaphone + G2P/IPA)."""
from __future__ import annotations

import re
from rapidfuzz.distance import JaroWinkler, Levenshtein

try:
    from pyarabic import araby as _araby
except Exception:  # pragma: no cover
    _araby = None

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_NON_ALPHA_RE = re.compile(r"[^a-z]+")

_AR_TO_LATIN: dict[str, str] = {
    "ا": "a", "أ": "a", "إ": "i", "آ": "a", "ى": "a", "ة": "a", "ؤ": "o", "ئ": "i", "ء": "",
    "ب": "b", "پ": "p", "ت": "t", "ث": "th", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh",
    "د": "d", "ذ": "th", "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ص": "s", "ض": "d",
    "ط": "t", "ظ": "z", "ع": "a", "غ": "g", "ف": "f", "ڤ": "v", "ق": "q", "ك": "k",
    "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "o", "ي": "i",
}


def has_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def transliterate_to_latin(text: str) -> str:
    """Convert Arabic script drug names to Latin phonetic approximation; preserve Latin."""
    raw = (text or "").strip()
    if not raw:
        return ""
    if has_arabic(raw):
        if _araby is not None:
            raw = _araby.strip_tashkeel(raw)
        chars = [_AR_TO_LATIN.get(ch, ch) for ch in raw]
        raw = "".join(chars)
    return _NON_ALPHA_RE.sub("", raw.lower())


def double_metaphone_key(word: str) -> tuple[str, str]:
    """Deterministic pure-Python Double Metaphone encoder (primary, secondary).

    Handles English clinical drug name pronunciation cleanly without native C extensions.
    """
    s = transliterate_to_latin(word).upper()
    if not s:
        return ("", "")

    def _encode(text: str, alternate: bool = False) -> str:
        t = text
        # Initial cluster simplifications
        for pref, rep in [("GN", "N"), ("KN", "N"), ("PN", "N"), ("WR", "R"), ("PS", "S")]:
            if t.startswith(pref):
                t = rep + t[len(pref):]
                break
        if t.startswith("X"):
            t = "S" + t[1:]

        out: list[str] = []
        i = 0
        n = len(t)
        vowels = frozenset("AEIOUY")

        while i < n and len(out) < 8:
            ch = t[i]
            nxt = t[i + 1] if i + 1 < n else ""
            prev = t[i - 1] if i > 0 else ""

            if ch in vowels:
                if i == 0:
                    out.append("A")
                i += 1
            elif ch == "B":
                out.append("P")
                i += 2 if nxt == "B" else 1
            elif ch == "C":
                if nxt == "H":
                    out.append("K" if alternate else "X")
                    i += 2
                elif nxt in ("I", "E", "Y"):
                    out.append("S")
                    i += 2 if (i + 2 < n and t[i + 2] == "A") else 1
                else:
                    out.append("K")
                    i += 2 if nxt == "K" else 1
            elif ch == "D":
                if nxt == "G" and i + 2 < n and t[i + 2] in ("E", "I", "Y"):
                    out.append("J")
                    i += 3
                else:
                    out.append("T")
                    i += 2 if nxt == "D" else 1
            elif ch == "F":
                out.append("F")
                i += 2 if nxt == "F" else 1
            elif ch == "G":
                if nxt == "H":
                    if prev not in vowels:
                        out.append("K")
                    i += 2
                elif nxt == "N":
                    out.append("N")
                    i += 2
                elif nxt in ("E", "I", "Y"):
                    out.append("J" if not alternate else "K")
                    i += 1
                else:
                    out.append("K")
                    i += 2 if nxt == "G" else 1
            elif ch == "H":
                if nxt in vowels and prev not in vowels:
                    out.append("H")
                i += 1
            elif ch == "J":
                out.append("J")
                i += 2 if nxt == "J" else 1
            elif ch == "K":
                out.append("K")
                i += 2 if nxt == "K" else 1
            elif ch == "L":
                out.append("L")
                i += 2 if nxt == "L" else 1
            elif ch == "M":
                out.append("M")
                i += 2 if nxt == "M" else 1
            elif ch == "N":
                out.append("N")
                i += 2 if nxt == "N" else 1
            elif ch == "P":
                if nxt == "H":
                    out.append("F")
                    i += 2
                else:
                    out.append("P")
                    i += 2 if nxt == "P" else 1
            elif ch == "Q":
                out.append("K")
                i += 2 if nxt == "Q" else 1
            elif ch == "R":
                out.append("R")
                i += 2 if nxt == "R" else 1
            elif ch == "S":
                if nxt == "H":
                    out.append("X")
                    i += 2
                elif nxt == "C" and i + 2 < n and t[i + 2] in ("I", "E", "Y"):
                    out.append("S")
                    i += 2
                else:
                    out.append("S")
                    i += 2 if nxt == "S" else 1
            elif ch == "T":
                if nxt == "H":
                    out.append("0" if not alternate else "T")
                    i += 2
                elif t[i : i + 3] in ("TIO", "TIA"):
                    out.append("X")
                    i += 2
                else:
                    out.append("T")
                    i += 2 if nxt == "T" else 1
            elif ch == "V":
                out.append("F")
                i += 2 if nxt == "V" else 1
            elif ch == "W":
                if nxt in vowels:
                    out.append("A")
                i += 1
            elif ch == "X":
                out.append("KS")
                i += 1
            elif ch == "Z":
                out.append("S")
                i += 2 if nxt == "Z" else 1
            else:
                i += 1
        return "".join(out)[:8]

    return (_encode(s, False), _encode(s, True))


def arabic_english_g2p(text: str) -> str:
    """Normalize a drug name into Arabic-English clinical G2P/IPA equivalence form.

    Collapses documented Arabic-speaker phonetic confusions:
      P <-> B -> b
      V <-> F -> f
      C <-> K <-> Q -> k
      S <-> Z -> s
      PH <-> F -> f
      TH <-> T -> t
    """
    s = transliterate_to_latin(text)
    if not s:
        return ""
    s = s.replace("ph", "f").replace("th", "t").replace("qu", "k").replace("ck", "k")
    s = s.replace("sh", "s").replace("ch", "s").replace("x", "ks")
    trans = str.maketrans({
        "p": "b",
        "v": "f",
        "c": "k",
        "q": "k",
        "z": "s",
        "y": "i",
        "w": "o",
        "e": "i",
    })
    s = s.translate(trans)
    # Collapse consecutive duplicate characters (e.g. mm -> m)
    collapsed: list[str] = []
    for ch in s:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    return "".join(collapsed)


def detect_phonetic_confusions(drug_a: str, drug_b: str) -> list[str]:
    """Identify specific Arabic-English phonetic confusion classes active between two names."""
    a = transliterate_to_latin(drug_a)
    b = transliterate_to_latin(drug_b)
    if not a or not b:
        return []
    hits: list[str] = []

    def _present_pair(g1: str, g2: str) -> bool:
        return (g1 in a and g2 in b) or (g2 in a and g1 in b)

    # Check both digraphs and single-letter confusions
    if ("ph" in a and "f" in b and "ph" not in b) or ("ph" in b and "f" in a and "ph" not in a):
        hits.append("PH↔F")
    if ("th" in a and "t" in b and "th" not in b) or ("th" in b and "t" in a and "th" not in a):
        hits.append("TH↔T")
    if _present_pair("p", "b"):
        hits.append("P↔B")
    if _present_pair("v", "f"):
        hits.append("V↔F")
    if _present_pair("c", "k") or _present_pair("c", "q") or _present_pair("k", "q"):
        hits.append("C↔K↔Q")
    if _present_pair("s", "z"):
        hits.append("S↔Z")

    return hits


def compute_layer2(drug_a: str, drug_b: str) -> dict:
    if not (drug_a or "").strip() or not (drug_b or "").strip():
        return {
            "double_metaphone_sim": 0.0,
            "ar_en_phonetic_sim": 0.0,
            "metaphone_a": ["", ""],
            "metaphone_b": ["", ""],
            "ipa_a": "",
            "ipa_b": "",
            "confusions_detected": [],
            "layer2_score": 0.0,
        }

    m1a, m2a = double_metaphone_key(drug_a)
    m1b, m2b = double_metaphone_key(drug_b)
    dm_scores = [
        Levenshtein.normalized_similarity(ca, cb)
        for ca in (m1a, m2a)
        for cb in (m1b, m2b)
        if ca and cb
    ]
    dm_sim = max(dm_scores) if dm_scores else 0.0

    ipa_a = arabic_english_g2p(drug_a)
    ipa_b = arabic_english_g2p(drug_b)
    g2p_lev = Levenshtein.normalized_similarity(ipa_a, ipa_b) if ipa_a and ipa_b else 0.0
    g2p_jw = JaroWinkler.normalized_similarity(ipa_a, ipa_b) if ipa_a and ipa_b else 0.0
    ar_en_sim = 0.65 * g2p_lev + 0.35 * g2p_jw

    confusions = detect_phonetic_confusions(drug_a, drug_b)
    composite = (0.50 * dm_sim + 0.50 * ar_en_sim) * 100.0
    if confusions and composite >= 45.0:
        composite = min(100.0, composite + min(8.0, 2.5 * len(confusions)))

    return {
        "double_metaphone_sim": round(float(dm_sim), 5),
        "ar_en_phonetic_sim": round(float(ar_en_sim), 5),
        "metaphone_a": [m1a, m2a],
        "metaphone_b": [m1b, m2b],
        "ipa_a": ipa_a,
        "ipa_b": ipa_b,
        "confusions_detected": confusions,
        "layer2_score": round(min(100.0, max(0.0, composite)), 2),
    }
