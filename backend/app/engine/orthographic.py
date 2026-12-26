"""Layer 1 — Orthographic, Character N-gram TF-IDF, and SFDA Visual Stroke Similarity."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler, Levenshtein

_ALPHA_RE = re.compile(r"[^a-z0-9]+")

# SFDA visual stroke classes for confusable Latin medication names.
_UPSTROKES = frozenset("bdfhklt")
_DOWNSTROKES = frozenset("gjpqy")
_CROSS_STROKES = frozenset("ftx")
_DOTTED = frozenset("ij")


def normalize_orthographic(text: str) -> str:
    return _ALPHA_RE.sub("", text.lower().strip())


def char_ngrams(text: str, n_range: tuple[int, int] = (2, 4)) -> Counter[str]:
    norm = f"^{normalize_orthographic(text)}$"
    counts: Counter[str] = Counter()
    lo, hi = n_range
    for n in range(lo, hi + 1):
        if len(norm) >= n:
            for i in range(len(norm) - n + 1):
                counts[norm[i : i + n]] += 1
    return counts


def build_idf_map(names: Iterable[str], n_range: tuple[int, int] = (2, 4)) -> dict[str, float]:
    docs = [name for name in names if name and name.strip()]
    n_docs = len(docs)
    if n_docs == 0:
        return {}
    df: Counter[str] = Counter()
    for name in docs:
        for gram in set(char_ngrams(name, n_range).keys()):
            df[gram] += 1
    return {gram: math.log((n_docs + 1) / (freq + 1)) + 1.0 for gram, freq in df.items()}


def char_ngram_tfidf_cosine(
    drug_a: str,
    drug_b: str,
    idf_map: dict[str, float] | None = None,
    n_range: tuple[int, int] = (2, 4),
) -> float:
    ca = char_ngrams(drug_a, n_range)
    cb = char_ngrams(drug_b, n_range)
    if not ca or not cb:
        return 0.0
    keys = set(ca.keys()) | set(cb.keys())
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for k in keys:
        w = idf_map.get(k, 1.0) if idf_map else 1.0
        va = ca.get(k, 0) * w
        vb = cb.get(k, 0) * w
        dot += va * vb
        norm_a += va * va
        norm_b += vb * vb
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return round(dot / denom, 5) if denom > 0 else 0.0


def sfda_stroke_fingerprint(text: str) -> str:
    """Encode a medication name into its SFDA visual silhouette stroke sequence.

    U = Upstroke (b, d, h, k, l)
    X = Cross-stroke (f, t, x)
    D = Downstroke (g, p, q, y)
    I = Dotted (i, j)
    N = Neutral x-height letter
    """
    norm = normalize_orthographic(text)
    out: list[str] = []
    for ch in norm:
        if ch in _CROSS_STROKES:
            out.append("X")
        elif ch in _DOTTED:
            out.append("I")
        elif ch in _UPSTROKES:
            out.append("U")
        elif ch in _DOWNSTROKES:
            out.append("D")
        else:
            out.append("N")
    return "".join(out)


def _stroke_bucket_counts(text: str) -> tuple[float, float, float, float]:
    norm = normalize_orthographic(text)
    up = sum(1 for c in norm if c in _UPSTROKES)
    down = sum(1 for c in norm if c in _DOWNSTROKES)
    cross = sum(1 for c in norm if c in _CROSS_STROKES)
    dotted = sum(1 for c in norm if c in _DOTTED)
    return (float(up), float(down), float(cross), float(dotted))


def _cosine_4(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def prefix_suffix_overlap(drug_a: str, drug_b: str) -> float:
    a = normalize_orthographic(drug_a)
    b = normalize_orthographic(drug_b)
    if not a or not b:
        return 0.0
    max_len = max(len(a), len(b))
    pref = 0
    for ca, cb in zip(a, b):
        if ca == cb:
            pref += 1
        else:
            break
    suff = 0
    for ca, cb in zip(reversed(a), reversed(b)):
        if ca == cb:
            suff += 1
        else:
            break
    return round(min(1.0, (pref + suff) / max_len), 5)


def length_ratio(drug_a: str, drug_b: str) -> float:
    a = normalize_orthographic(drug_a)
    b = normalize_orthographic(drug_b)
    if not a or not b:
        return 0.0
    return round(min(len(a), len(b)) / max(len(a), len(b)), 5)


def compute_layer1(drug_a: str, drug_b: str, idf_map: dict[str, float] | None = None) -> dict:
    a = normalize_orthographic(drug_a)
    b = normalize_orthographic(drug_b)
    if not a or not b:
        return {
            "levenshtein": 0.0,
            "damerau_levenshtein": 0.0,
            "jaro_winkler": 0.0,
            "char_ngram_tfidf": 0.0,
            "sfda_stroke_sim": 0.0,
            "prefix_suffix_overlap": 0.0,
            "length_ratio": 0.0,
            "stroke_fp_a": "",
            "stroke_fp_b": "",
            "stroke_buckets_a": {},
            "stroke_buckets_b": {},
            "layer1_score": 0.0,
        }

    lev = float(Levenshtein.normalized_similarity(a, b))
    dlev = float(DamerauLevenshtein.normalized_similarity(a, b))
    jw = float(JaroWinkler.normalized_similarity(a, b))
    tfidf = float(char_ngram_tfidf_cosine(a, b, idf_map=idf_map))

    fp_a = sfda_stroke_fingerprint(a)
    fp_b = sfda_stroke_fingerprint(b)
    seq_sim = float(Levenshtein.normalized_similarity(fp_a, fp_b))
    ba = _stroke_bucket_counts(a)
    bb = _stroke_bucket_counts(b)
    buck_sim = _cosine_4(ba, bb)
    stroke_sim = round(0.60 * seq_sim + 0.40 * buck_sim, 5)

    pref_suff = prefix_suffix_overlap(a, b)
    len_r = length_ratio(a, b)

    composite = (
        0.26 * lev
        + 0.22 * dlev
        + 0.22 * jw
        + 0.16 * tfidf
        + 0.14 * stroke_sim
    ) * 100.0

    return {
        "levenshtein": round(lev, 5),
        "damerau_levenshtein": round(dlev, 5),
        "jaro_winkler": round(jw, 5),
        "char_ngram_tfidf": round(tfidf, 5),
        "sfda_stroke_sim": stroke_sim,
        "prefix_suffix_overlap": pref_suff,
        "length_ratio": len_r,
        "stroke_fp_a": fp_a,
        "stroke_fp_b": fp_b,
        "stroke_buckets_a": {
            "upstrokes": int(ba[0]),
            "downstrokes": int(ba[1]),
            "cross_strokes": int(ba[2]),
            "dotted": int(ba[3]),
        },
        "stroke_buckets_b": {
            "upstrokes": int(bb[0]),
            "downstrokes": int(bb[1]),
            "cross_strokes": int(bb[2]),
            "dotted": int(bb[3]),
        },
        "layer1_score": round(min(100.0, max(0.0, composite)), 2),
    }
