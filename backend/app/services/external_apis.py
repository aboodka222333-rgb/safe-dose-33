"""NIH RxNorm and openFDA clinical API clients with strict timeout=5s, SQLite cache & offline fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from app.config import EXTERNAL_API_TIMEOUT_SEC
from app.db.database import get_api_cache, set_api_cache
from app.engine.clinical_reasoning import LasaRegistryIndex

RXNORM_BASE = "https://rxnav.nlm.nih.gov/REST"
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
OPENFDA_RECALL_URL = "https://api.fda.gov/drug/enforcement.json"


def _local_rxnorm_fallback(term: str, registry: LasaRegistryIndex, reason: str) -> dict[str, Any]:
    matches = registry.search_drugs(term, limit=5)
    candidates = [
        {
            "rxcui": f"LOCAL-{idx + 1}",
            "name": m["name"],
            "tall_man": m["tall_man"],
            "atc": m["atc"],
            "score": "local_kb",
            "routes": m["routes"],
            "high_alert": m["high_alert"],
        }
        for idx, m in enumerate(matches)
    ]
    return {
        "query": term,
        "source": "local_kb_offline",
        "timeout_sec": EXTERNAL_API_TIMEOUT_SEC,
        "candidates": candidates,
        "properties": {"atc": matches[0]["atc"], "storage_group": matches[0]["storage_group"]} if matches else None,
        "offline_reason": reason,
        "fetched_at": None,
    }


def _local_openfda_fallback(drug: str, registry: LasaRegistryIndex, reason: str) -> dict[str, Any]:
    meta = registry.get_drug(drug)
    warnings: list[str] = []
    local_summary: dict[str, Any] | None = None
    if meta:
        if meta["high_alert"]:
            warnings.append(f"ISMP High-Alert Medication ({meta['ncc_merp_level']}). Independent double-check recommended.")
        if meta["paired_with"]:
            warnings.append(f"Documented LASA confusable counterpart(s): {', '.join(meta['paired_with'][:5])}.")
        local_summary = {
            "name": meta["name"],
            "tall_man": meta["tall_man"],
            "atc": meta["atc"],
            "high_alert": meta["high_alert"],
            "ncc_merp_level": meta["ncc_merp_level"],
            "routes": meta["routes"],
            "strengths": meta["strengths"],
            "gtin": meta["gtin"],
        }
    return {
        "query": drug,
        "source": "local_kb_offline",
        "timeout_sec": EXTERNAL_API_TIMEOUT_SEC,
        "warnings": warnings or ["Local fallback active — verify official labeling and SFDA/FDA monograph before dispensing."],
        "boxed_warning": None,
        "recalls": [],
        "local_safety_summary": local_summary,
        "offline_reason": reason,
        "fetched_at": None,
    }


async def lookup_rxnorm(
    term: str,
    registry: LasaRegistryIndex,
    db_path: Path | None = None,
) -> dict[str, Any]:
    cleaned = term.strip()
    cache_key = f"rxnorm:{cleaned.lower()}"
    cached = get_api_cache(cache_key, db_path=db_path)
    if cached is not None:
        return {
            **cached["payload"],
            "source": "sqlite_cache",
            "fetched_at": cached["fetched_at"],
        }

    try:
        async with httpx.AsyncClient(timeout=EXTERNAL_API_TIMEOUT_SEC) as client:
            resp = await client.get(
                f"{RXNORM_BASE}/approximateTerm.json",
                params={"term": cleaned, "maxEntries": 5},
            )
            resp.raise_for_status()
            data = resp.json()
            raw_cands = data.get("approximateGroup", {}).get("candidate", []) or []
            seen_rxcui: set[str] = set()
            candidates: list[dict[str, Any]] = []
            for c in raw_cands:
                rxcui = str(c.get("rxcui", "")).strip()
                if not rxcui or rxcui in seen_rxcui:
                    continue
                seen_rxcui.add(rxcui)
                candidates.append(
                    {
                        "rxcui": rxcui,
                        "name": c.get("name") or cleaned,
                        "score": str(c.get("score", "")),
                    }
                )
                if len(candidates) >= 5:
                    break
            properties: dict[str, Any] | None = None
            if candidates and candidates[0]["rxcui"]:
                prop_resp = await client.get(
                    f"{RXNORM_BASE}/rxcui/{candidates[0]['rxcui']}/properties.json"
                )
                if prop_resp.status_code == 200:
                    properties = prop_resp.json().get("properties")
                    if properties and properties.get("name"):
                        candidates[0]["name"] = properties["name"]

            payload = {
                "query": cleaned,
                "source": "live_api",
                "timeout_sec": EXTERNAL_API_TIMEOUT_SEC,
                "candidates": candidates,
                "properties": properties,
                "offline_reason": None,
                "fetched_at": None,
            }
            set_api_cache(cache_key, "rxnorm", payload, db_path=db_path)
            return payload
    except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
        return _local_rxnorm_fallback(cleaned, registry, f"{type(exc).__name__}: {exc}")


async def lookup_openfda(
    drug: str,
    registry: LasaRegistryIndex,
    db_path: Path | None = None,
) -> dict[str, Any]:
    cleaned = drug.strip()
    cache_key = f"openfda:{cleaned.lower()}"
    cached = get_api_cache(cache_key, db_path=db_path)
    if cached is not None:
        return {
            **cached["payload"],
            "source": "sqlite_cache",
            "fetched_at": cached["fetched_at"],
        }

    meta = registry.get_drug(cleaned)
    local_summary = (
        {
            "name": meta["name"],
            "tall_man": meta["tall_man"],
            "atc": meta["atc"],
            "high_alert": meta["high_alert"],
            "ncc_merp_level": meta["ncc_merp_level"],
            "routes": meta["routes"],
            "strengths": meta["strengths"],
            "gtin": meta["gtin"],
        }
        if meta
        else None
    )

    try:
        async with httpx.AsyncClient(timeout=EXTERNAL_API_TIMEOUT_SEC) as client:
            label_resp = await client.get(
                OPENFDA_LABEL_URL,
                params={"search": f'openfda.generic_name:"{cleaned}"', "limit": 1},
            )
            warnings: list[str] = []
            boxed_warning: str | None = None
            if label_resp.status_code == 200:
                results = label_resp.json().get("results", [])
                if results:
                    item = results[0]
                    bw = item.get("boxed_warning") or []
                    if bw:
                        boxed_warning = str(bw[0])[:600]
                    ws = item.get("warnings_and_cautions") or item.get("warnings") or []
                    if ws:
                        warnings.append(str(ws[0])[:480])

            recall_resp = await client.get(
                OPENFDA_RECALL_URL,
                params={"search": f'product_description:"{cleaned}"', "limit": 3},
            )
            recalls: list[dict[str, Any]] = []
            if recall_resp.status_code == 200:
                for rec in recall_resp.json().get("results", [])[:3]:
                    recalls.append(
                        {
                            "recall_number": rec.get("recall_number", ""),
                            "classification": rec.get("classification", ""),
                            "status": rec.get("status", ""),
                            "reason": str(rec.get("reason_for_recall", ""))[:220],
                            "date": rec.get("report_date", ""),
                        }
                    )

            if label_resp.status_code >= 500 and recall_resp.status_code >= 500:
                raise httpx.HTTPStatusError("openFDA unavailable", request=label_resp.request, response=label_resp)

            payload = {
                "query": cleaned,
                "source": "live_api",
                "timeout_sec": EXTERNAL_API_TIMEOUT_SEC,
                "warnings": warnings,
                "boxed_warning": boxed_warning,
                "recalls": recalls,
                "local_safety_summary": local_summary,
                "offline_reason": None,
                "fetched_at": None,
            }
            set_api_cache(cache_key, "openfda", payload, db_path=db_path)
            return payload
    except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
        return _local_openfda_fallback(cleaned, registry, f"{type(exc).__name__}: {exc}")
