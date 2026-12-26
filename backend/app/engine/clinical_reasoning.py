"""Layer 4 — Clinical Reasoning, 158-Pair LASA Registry Index, ATC/ICD-10 & Tall Man Lettering."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from app.config import REGISTRY_PATH

_CLEAN_RE = re.compile(r"[^a-z0-9]+")

# Oncology & high-alert abbreviations mapped to canonical generic INN.
CLINICAL_ALIASES: dict[str, str] = {
    "vcr": "vincristine",
    "vbl": "vinblastine",
    "vncristine": "vincristine",
    "vnblastine": "vinblastine",
    "vincristin": "vincristine",
    "vinblastin": "vinblastine",
    "vincrisitne": "vincristine",
    "vinblasitne": "vinblastine",
    "mtx": "methotrexate",
    "5fu": "fluorouracil",
    "kcl": "potassium chloride",
    "nacl": "sodium chloride",
    "mso4": "morphine",
    "mgso4": "magnesium sulfate",
}


def _norm(text: str) -> str:
    return _CLEAN_RE.sub("", (text or "").lower().strip())


def _extract_alias_hint(text: str) -> str | None:
    """Resolve exact, parenthesized, or token clinical alias/abbreviation."""
    raw = (text or "").strip().lower()
    if not raw:
        return None
    full_norm = _norm(raw)
    if full_norm in CLINICAL_ALIASES:
        return CLINICAL_ALIASES[full_norm]
    tokens = [t for t in re.split(r"[^a-z0-9]+", raw) if t]
    for tok in tokens:
        if tok in CLINICAL_ALIASES:
            return CLINICAL_ALIASES[tok]
    return None


class LasaRegistryIndex:
    """In-memory index over the 158-pair GS1-verified LASA Knowledge Base."""

    def __init__(self, registry_path: Path = REGISTRY_PATH) -> None:
        self.path = Path(registry_path)
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.metadata: dict[str, Any] = raw.get("metadata", {})
        self.pairs: list[dict[str, Any]] = raw.get("pairs", [])
        self.drugs: dict[str, dict[str, Any]] = {}
        self.pair_by_keys: dict[tuple[str, str], dict[str, Any]] = {}
        self.neighbors: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self.brand_to_generic: dict[str, str] = {}
        self._build_index()

    def _register_drug(
        self,
        *,
        name: str,
        tall_man: str,
        atc: str,
        icd10: list[str],
        routes: list[str],
        strengths: list[str],
        brands: list[str],
        high_alert: bool,
        gtin: str,
        storage_group: str,
        ncc_merp: str,
        partner: str,
    ) -> None:
        key = _norm(name)
        if key not in self.drugs:
            self.drugs[key] = {
                "name": name,
                "tall_man": tall_man,
                "atc": atc,
                "icd10": list(icd10),
                "routes": list(routes),
                "strengths": list(strengths),
                "brands": list(brands),
                "high_alert": bool(high_alert),
                "gtin": gtin,
                "storage_group": storage_group,
                "ncc_merp_level": ncc_merp,
                "paired_with": [partner],
            }
        else:
            existing = self.drugs[key]
            if partner not in existing["paired_with"]:
                existing["paired_with"].append(partner)
            if high_alert:
                existing["high_alert"] = True
            for c in icd10:
                if c not in existing["icd10"]:
                    existing["icd10"].append(c)
        for b in brands:
            bk = _norm(b)
            if bk and bk not in self.brand_to_generic:
                self.brand_to_generic[bk] = name

    def _build_index(self) -> None:
        for p in self.pairs:
            a, b = p["drug_a"], p["drug_b"]
            ka, kb = _norm(a), _norm(b)
            self.pair_by_keys[(ka, kb)] = p
            self.pair_by_keys[(kb, ka)] = p
            self.neighbors.setdefault(ka, []).append((b, p))
            self.neighbors.setdefault(kb, []).append((a, p))

            self._register_drug(
                name=a,
                tall_man=p["tall_man_a"],
                atc=p["atc_a"],
                icd10=p["icd10_a"],
                routes=p["routes_a"],
                strengths=p["strengths_a"],
                brands=p.get("brands_a", []),
                high_alert=p.get("high_alert", False),
                gtin=p.get("gtin_a", ""),
                storage_group=p.get("storage_group", ""),
                ncc_merp=p.get("ncc_merp_level", "Category D"),
                partner=b,
            )
            self._register_drug(
                name=b,
                tall_man=p["tall_man_b"],
                atc=p["atc_b"],
                icd10=p["icd10_b"],
                routes=p["routes_b"],
                strengths=p["strengths_b"],
                brands=p.get("brands_b", []),
                high_alert=p.get("high_alert", False),
                gtin=p.get("gtin_b", ""),
                storage_group=p.get("storage_group", ""),
                ncc_merp=p.get("ncc_merp_level", "Category D"),
                partner=a,
            )

    def all_drug_names(self) -> list[str]:
        return [d["name"] for d in self.drugs.values()]

    def resolve_canonical_name(self, raw_name: str) -> str:
        """Resolve typos, brands, or clinical abbreviations (VCR, VBL) to canonical KB name."""
        text = (raw_name or "").strip()
        if not text:
            return ""
        alias_target = _extract_alias_hint(text)
        if alias_target:
            ak = _norm(alias_target)
            if ak in self.drugs:
                return self.drugs[ak]["name"]
        k = _norm(text)
        if k in self.drugs:
            return self.drugs[k]["name"]
        if k in self.brand_to_generic:
            return self.brand_to_generic[k]
        # Strip trailing strength/dose tokens before fuzzy matching
        stripped = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units|u|iu|%)\b", "", text, flags=re.I).strip()
        ks = _norm(stripped)
        if ks in self.drugs:
            return self.drugs[ks]["name"]
        # High-confidence fuzzy match against canonical KB drug names
        best_name = text
        best_sim = 0.0
        for dk, info in self.drugs.items():
            sim = float(Levenshtein.normalized_similarity(ks or k, dk))
            if sim > best_sim:
                best_sim = sim
                best_name = info["name"]
        return best_name if best_sim >= 0.78 else text

    def find_pair(self, drug_a: str, drug_b: str) -> dict[str, Any] | None:
        ca = self.resolve_canonical_name(drug_a)
        cb = self.resolve_canonical_name(drug_b)
        return self.pair_by_keys.get((_norm(ca), _norm(cb)))

    def get_drug(self, name: str) -> dict[str, Any] | None:
        ca = self.resolve_canonical_name(name)
        return self.drugs.get(_norm(ca))

    def search_drugs(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        q = (query or "").strip().lower()
        results: list[tuple[int, dict[str, Any]]] = []
        for d in self.drugs.values():
            if not q:
                results.append((0 if d["high_alert"] else 1, d))
                continue
            name_low = d["name"].lower()
            brands_low = " ".join(d["brands"]).lower()
            if name_low.startswith(q):
                results.append((0, d))
            elif q in name_low or q in brands_low or q in d["atc"].lower():
                results.append((1, d))
        results.sort(key=lambda item: (item[0], item[1]["name"]))
        return [item[1] for item in results[:limit]]

    def suggest_best_neighbor(self, drug_a: str, icd10_code: str = "") -> tuple[str | None, dict[str, Any] | None]:
        ca = self.resolve_canonical_name(drug_a)
        ka = _norm(ca)
        cand_list = self.neighbors.get(ka, [])
        if not cand_list:
            return (None, None)
        norm_icd = (icd10_code or "").strip().upper()
        if norm_icd:
            # Prefer a LASA neighbor whose indication MATCHES the entered ICD-10 code
            for neighbor_name, pair in cand_list:
                other_codes = pair["icd10_b"] if _norm(pair["drug_a"]) == ka else pair["icd10_a"]
                if _icd10_matches_list(norm_icd, other_codes):
                    return (neighbor_name, pair)
        # Prefer high-alert neighbor first, then first pair
        cand_list_sorted = sorted(cand_list, key=lambda x: (0 if x[1].get("high_alert") else 1, x[1]["id"]))
        return cand_list_sorted[0]


def _icd10_matches_list(code: str, code_list: list[str]) -> bool:
    c = (code or "").strip().upper()
    if not c:
        return False
    base = c.split(".")[0]
    for item in code_list:
        it = item.strip().upper()
        if c == it or c.startswith(it) or it.startswith(c) or base == it.split(".")[0]:
            return True
    return False


def compute_atc_proximity(atc_a: str, atc_b: str) -> float:
    a = (atc_a or "").strip().upper()
    b = (atc_b or "").strip().upper()
    if not a or not b:
        return 0.0
    common = 0
    for ca, cb in zip(a, b):
        if ca == cb:
            common += 1
        else:
            break
    if common >= 5:
        return 1.0
    if common == 4:
        return 0.75
    if common == 3:
        return 0.50
    if common >= 1:
        return 0.25
    return 0.0


def generate_tall_man(drug_a: str, drug_b: str, kb_pair: dict[str, Any] | None = None, resolved_a: str = "") -> tuple[str, str]:
    """Use FDA/ISMP Tall Man Lettering from KB or dynamically highlight differentiating characters."""
    if kb_pair is not None:
        if _norm(resolved_a or drug_a) == _norm(kb_pair["drug_a"]):
            return (kb_pair["tall_man_a"], kb_pair["tall_man_b"])
        return (kb_pair["tall_man_b"], kb_pair["tall_man_a"])

    a = (drug_a or "").strip().lower()
    b = (drug_b or "").strip().lower()
    if not a or not b:
        return (drug_a, drug_b)

    # Dynamic differential TML generator via longest common prefix and suffix
    pref = 0
    for ca, cb in zip(a, b):
        if ca == cb:
            pref += 1
        else:
            break
    rem_a = a[pref:]
    rem_b = b[pref:]
    suff = 0
    for ca, cb in zip(reversed(rem_a), reversed(rem_b)):
        if ca == cb:
            suff += 1
        else:
            break

    def _apply(orig: str) -> str:
        end = len(orig) - suff if suff > 0 else len(orig)
        if end <= pref:
            return orig
        return orig[:pref] + orig[pref:end].upper() + orig[end:]

    return (_apply(a), _apply(b))


def compute_layer4(
    *,
    registry: LasaRegistryIndex,
    drug_a: str,
    drug_b: str,
    icd10_code: str,
) -> dict[str, Any]:
    auto_discovered = False
    resolved_a = registry.resolve_canonical_name(drug_a)
    resolved_b = registry.resolve_canonical_name(drug_b) if drug_b.strip() else ""
    kb_pair = None

    if not resolved_b:
        nb_name, nb_pair = registry.suggest_best_neighbor(resolved_a, icd10_code=icd10_code)
        if nb_name:
            resolved_b = nb_name
            kb_pair = nb_pair
            auto_discovered = True
    else:
        kb_pair = registry.find_pair(resolved_a, resolved_b)

    meta_a = registry.get_drug(resolved_a)
    meta_b = registry.get_drug(resolved_b) if resolved_b else None

    atc_a = meta_a["atc"] if meta_a else ""
    atc_b = meta_b["atc"] if meta_b else ""
    atc_prox = compute_atc_proximity(atc_a, atc_b)

    icd_a = meta_a["icd10"] if meta_a else []
    icd_b = meta_b["icd10"] if meta_b else []

    norm_icd = (icd10_code or "").strip().upper()
    match_a = _icd10_matches_list(norm_icd, icd_a) if norm_icd else False
    match_b = _icd10_matches_list(norm_icd, icd_b) if norm_icd else False

    # Indication mismatch: ordered drug_a does NOT cover entered ICD-10, while LASA drug_b DOES!
    indication_mismatch = bool(norm_icd and not match_a and match_b)
    indication_match = bool(norm_icd and match_a)

    high_alert = bool(
        (kb_pair and kb_pair.get("high_alert"))
        or (meta_a and meta_a.get("high_alert"))
        or (meta_b and meta_b.get("high_alert"))
    )

    tml_a, tml_b = generate_tall_man(resolved_a or drug_a, resolved_b or drug_b, kb_pair=kb_pair, resolved_a=resolved_a)

    score = 0.0
    if kb_pair is not None:
        score += 32.0
    score += 22.0 * atc_prox
    if high_alert:
        score += 28.0
    if indication_mismatch:
        score += 35.0
    elif indication_match:
        score -= 8.0

    # Extract counseling text matching resolved drug pair
    counseling_en = (
        kb_pair["counseling_en"]
        if kb_pair
        else f"Verify {tml_a} versus {tml_b} by generic name, indication, and dosage strength before dispensing."
    )
    counseling_ar = (
        kb_pair["counseling_ar"]
        if kb_pair
        else f"تحقق من الاسم العلمي والاستطباب والتركيز للتمييز بين {tml_a} و {tml_b} قبل الصرف."
    )

    clinical_meta = {
        "atc_a": atc_a,
        "atc_b": atc_b,
        "icd10_a": icd_a,
        "icd10_b": icd_b,
        "routes_a": meta_a["routes"] if meta_a else [],
        "routes_b": meta_b["routes"] if meta_b else [],
        "strengths_a": meta_a["strengths"] if meta_a else [],
        "strengths_b": meta_b["strengths"] if meta_b else [],
        "brands_a": meta_a["brands"] if meta_a else [],
        "brands_b": meta_b["brands"] if meta_b else [],
        "gtin_a": meta_a["gtin"] if meta_a else "",
        "gtin_b": meta_b["gtin"] if meta_b else "",
        "high_alert": high_alert,
        "ncc_merp_level": kb_pair["ncc_merp_level"] if kb_pair else ("Category H" if high_alert else "Category D"),
        "storage_group": kb_pair["storage_group"] if kb_pair else (meta_a["storage_group"] if meta_a else "General Formulary"),
        "source": kb_pair["source"] if kb_pair else "Dynamic Neurosymbolic Engine",
        "kb_pair_id": kb_pair["id"] if kb_pair else None,
        "auto_discovered_neighbor": auto_discovered,
    }

    return {
        "resolved_drug_a": resolved_a or drug_a,
        "resolved_drug_b": resolved_b or drug_b,
        "kb_pair": kb_pair,
        "atc_proximity": round(atc_prox, 3),
        "icd10_match": 1.0 if indication_match else 0.0,
        "icd10_mismatch": 1.0 if indication_mismatch else 0.0,
        "icd10_entered": norm_icd,
        "high_alert_flag": 1.0 if high_alert else 0.0,
        "tall_man_a": tml_a,
        "tall_man_b": tml_b,
        "clinical_meta": clinical_meta,
        "counseling_en": counseling_en,
        "counseling_ar": counseling_ar,
        "layer4_score": round(min(100.0, max(0.0, score)), 2),
    }
