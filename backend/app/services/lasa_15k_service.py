"""Indexed SQLite WAL query engine for the 15,000-pair Safe-Dose 3.4 Master LASA Database."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.db.database import get_connection

TIER_1_LABEL = "Tier 1 - Regulatory Confirmed"
TIER_2_LABEL = "Tier 2 - POCA Computational Screening (NIH RxNorm)"

# Lightweight 200-byte stats cache keyed by (resolved_db_path, total_row_count).
_STATS_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _tier_number(evidence_tier: str) -> int:
    return 1 if evidence_tier.startswith("Tier 1") else 2


def normalize_tier_filter(tier: str) -> tuple[str, str | None]:
    """Return (canonical_filter_key, exact_evidence_tier_value_or_None)."""
    t = (tier or "").strip().lower()
    if not t or t in ("all", "*"):
        return ("all", None)
    if t in (
        "1",
        "tier1",
        "tier_1",
        "tier 1",
        "tier 1 regulatory",
        "regulatory",
        TIER_1_LABEL.lower(),
    ):
        return ("tier1", TIER_1_LABEL)
    if t in (
        "2",
        "tier2",
        "tier_2",
        "tier 2",
        "tier 2 poca",
        "poca",
        TIER_2_LABEL.lower(),
    ):
        return ("tier2", TIER_2_LABEL)
    return ("custom", tier.strip())


def normalize_category_filter(category: str) -> str | None:
    c = (category or "").strip().lower()
    if not c or c in ("all", "*"):
        return None
    mapping = {
        "generic-generic": "Generic-Generic",
        "generic_generic": "Generic-Generic",
        "brand-generic": "Brand-Generic",
        "brand_generic": "Brand-Generic",
        "generic-brand": "Brand-Generic",
        "brand-brand": "Brand-Brand",
        "brand_brand": "Brand-Brand",
    }
    return mapping.get(c, category.strip())


def _parse_authorities(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [raw]
    return []


def serialize_lasa_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    evidence_tier = str(d["evidence_tier"])
    return {
        "pair_id": str(d["pair_id"]),
        "evidence_tier": evidence_tier,
        "tier_number": _tier_number(evidence_tier),
        "drug_a": str(d["drug_a"]),
        "drug_b": str(d["drug_b"]),
        "drug_a_normalized": str(d["drug_a_normalized"]),
        "drug_b_normalized": str(d["drug_b_normalized"]),
        "rxcui_a": d.get("rxcui_a"),
        "rxcui_b": d.get("rxcui_b"),
        "category": str(d["category"]),
        "tall_man_listed": bool(d["tall_man_listed"]),
        "same_first_letter": bool(d["same_first_letter"]),
        "length_diff": int(d["length_diff"]),
        "bisim_score": round(float(d["bisim_score"]), 4),
        "orthographic_similarity": round(float(d["orthographic_similarity"]), 4),
        "phonetic_similarity": round(float(d["phonetic_similarity"]), 4),
        "poca_combined_score": round(float(d["poca_combined_score"]), 4),
        "authority_count": int(d["authority_count"]),
        "authorities": _parse_authorities(d.get("authorities")),
    }


def _has_tall_man_casing(label: str) -> bool:
    """Detect mixed-case Tall Man emphasis (2+ consecutive uppercase letters with lowercase)."""
    has_lower = any(ch.islower() for ch in label)
    if not has_lower:
        return False
    run = 0
    for ch in label:
        if ch.isupper():
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def query_lasa_pairs(
    db_path: Path,
    *,
    q: str = "",
    tier: str = "",
    category: str = "",
    page: int = 1,
    limit: int = 50,
) -> dict[str, Any]:
    """Server-side paginated & indexed search over all 15,000 LASA pairs (limit capped at 100)."""
    effective_page = max(1, int(page))
    effective_limit = min(max(1, int(limit)), 100)
    offset = (effective_page - 1) * effective_limit

    _, exact_tier = normalize_tier_filter(tier)
    exact_category = normalize_category_filter(category)
    q_clean = (q or "").strip().lower()

    where_parts: list[str] = []
    params: list[Any] = []

    if exact_tier is not None:
        where_parts.append("evidence_tier = ?")
        params.append(exact_tier)

    if exact_category is not None:
        where_parts.append("category = ?")
        params.append(exact_category)

    if q_clean:
        like_pat = f"%{_escape_like(q_clean)}%"
        where_parts.append(
            "(drug_a_normalized LIKE ? ESCAPE '\\' "
            "OR drug_b_normalized LIKE ? ESCAPE '\\' "
            "OR LOWER(pair_id) LIKE ? ESCAPE '\\' "
            "OR rxcui_a = ? OR rxcui_b = ?)"
        )
        params.extend([like_pat, like_pat, like_pat, q_clean, q_clean])

    where_sql = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""

    conn = get_connection(db_path)
    try:
        total = int(
            conn.execute(
                f"SELECT COUNT(*) FROM lasa_pairs {where_sql}",
                params,
            ).fetchone()[0]
        )

        if q_clean:
            order_sql = (
                "ORDER BY "
                "CASE WHEN drug_a_normalized = ? OR drug_b_normalized = ? THEN 0 ELSE 1 END ASC, "
                "CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC, "
                "poca_combined_score DESC, pair_id ASC"
            )
            query_params = [*params, q_clean, q_clean, TIER_1_LABEL, effective_limit, offset]
        else:
            order_sql = (
                "ORDER BY "
                "CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC, "
                "poca_combined_score DESC, pair_id ASC"
            )
            query_params = [*params, TIER_1_LABEL, effective_limit, offset]

        rows = conn.execute(
            f"SELECT * FROM lasa_pairs {where_sql} {order_sql} LIMIT ? OFFSET ?",
            query_params,
        ).fetchall()

        total_pages = (total + effective_limit - 1) // effective_limit if total > 0 else 0
        return {
            "total": total,
            "page": effective_page,
            "limit": effective_limit,
            "total_pages": total_pages,
            "items": [serialize_lasa_row(r) for r in rows],
        }
    finally:
        conn.close()


def check_lasa_pair(
    db_path: Path,
    *,
    drug_a: str = "",
    drug_b: str = "",
) -> dict[str, Any]:
    """Fast indexed lookup for exact pair match + top 10 closest LASA neighbors."""
    clean_a = (drug_a or "").strip()
    clean_b = (drug_b or "").strip()
    norm_a = clean_a.lower()
    norm_b = clean_b.lower()

    conn = get_connection(db_path)
    try:
        exact_match: dict[str, Any] | None = None
        if norm_a and norm_b:
            row = conn.execute(
                """
                SELECT * FROM lasa_pairs
                WHERE (drug_a_normalized = ? AND drug_b_normalized = ?)
                   OR (drug_a_normalized = ? AND drug_b_normalized = ?)
                ORDER BY
                    CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
                    poca_combined_score DESC
                LIMIT 1
                """,
                (norm_a, norm_b, norm_b, norm_a, TIER_1_LABEL),
            ).fetchone()
            if row is not None:
                exact_match = serialize_lasa_row(row)

        targets = [t for t in dict.fromkeys([norm_a, norm_b]) if t]
        neighbor_rows: list[sqlite3.Row] = []
        if targets:
            placeholders = ", ".join("?" for _ in targets)
            neighbor_rows = conn.execute(
                f"""
                SELECT * FROM lasa_pairs
                WHERE drug_a_normalized IN ({placeholders})
                   OR drug_b_normalized IN ({placeholders})
                ORDER BY
                    CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
                    authority_count DESC,
                    poca_combined_score DESC,
                    pair_id ASC
                LIMIT 24
                """,
                [*targets, *targets, TIER_1_LABEL],
            ).fetchall()

            # Prefix fallback when caller enters a partial drug stem not exact-matched
            if not neighbor_rows and norm_a:
                prefix_pat = f"{_escape_like(norm_a)}%"
                neighbor_rows = conn.execute(
                    """
                    SELECT * FROM lasa_pairs
                    WHERE drug_a_normalized LIKE ? ESCAPE '\\'
                       OR drug_b_normalized LIKE ? ESCAPE '\\'
                    ORDER BY
                        CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
                        poca_combined_score DESC,
                        pair_id ASC
                    LIMIT 15
                    """,
                    (prefix_pat, prefix_pat, TIER_1_LABEL),
                ).fetchall()

        neighbors: list[dict[str, Any]] = []
        seen_pair_ids: set[str] = set()
        for r in neighbor_rows:
            item = serialize_lasa_row(r)
            pid = item["pair_id"]
            if pid in seen_pair_ids:
                continue
            seen_pair_ids.add(pid)

            if norm_a and item["drug_a_normalized"] == norm_a:
                queried = item["drug_a"]
                partner = item["drug_b"]
            elif norm_a and item["drug_b_normalized"] == norm_a:
                queried = item["drug_b"]
                partner = item["drug_a"]
            elif norm_b and item["drug_a_normalized"] == norm_b:
                queried = item["drug_a"]
                partner = item["drug_b"]
            elif norm_b and item["drug_b_normalized"] == norm_b:
                queried = item["drug_b"]
                partner = item["drug_a"]
            else:
                queried = item["drug_a"]
                partner = item["drug_b"]

            neighbors.append({
                **item,
                "queried_drug": queried,
                "neighbor_drug": partner,
            })
            if len(neighbors) >= 10:
                break

        return {
            "drug_a": clean_a,
            "drug_b": clean_b,
            "matched": exact_match is not None,
            "exact_match": exact_match,
            "neighbors": neighbors,
        }
    finally:
        conn.close()


def get_lasa_stats(db_path: Path) -> dict[str, Any]:
    """Live SQLite counts for the 15,000-pair LASA catalog (strictly separate from V1.0 baseline)."""
    resolved_key = str(Path(db_path).resolve())
    conn = get_connection(db_path)
    try:
        total_pairs = int(conn.execute("SELECT COUNT(*) FROM lasa_pairs").fetchone()[0])
        cache_key = (resolved_key, total_pairs)
        cached = _STATS_CACHE.get(cache_key)
        if cached is not None and total_pairs >= 15_000:
            return dict(cached)

        unique_drugs = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT drug_a_normalized AS d FROM lasa_pairs
                    UNION
                    SELECT drug_b_normalized AS d FROM lasa_pairs
                )
                """
            ).fetchone()[0]
        )

        tier_rows = conn.execute(
            "SELECT evidence_tier, COUNT(*) AS cnt FROM lasa_pairs GROUP BY evidence_tier"
        ).fetchall()
        tier_breakdown: dict[str, int] = {}
        tier1_count = 0
        tier2_count = 0
        for tr in tier_rows:
            t_name = str(tr["evidence_tier"])
            cnt = int(tr["cnt"])
            tier_breakdown[t_name] = cnt
            if t_name.startswith("Tier 1"):
                tier1_count += cnt
            else:
                tier2_count += cnt

        cat_rows = conn.execute(
            "SELECT category, COUNT(*) AS cnt FROM lasa_pairs GROUP BY category ORDER BY cnt DESC"
        ).fetchall()
        category_breakdown = {str(cr["category"]): int(cr["cnt"]) for cr in cat_rows}

        agg_row = conn.execute(
            """
            SELECT
                SUM(CASE WHEN tall_man_listed = 1 THEN 1 ELSE 0 END) AS tall_man_cnt,
                SUM(CASE WHEN same_first_letter = 1 THEN 1 ELSE 0 END) AS same_letter_cnt,
                AVG(poca_combined_score) AS avg_poca
            FROM lasa_pairs
            """
        ).fetchone()

        stats = {
            "evidence_badge": "V3.4 Enterprise 15K LASA Catalog",
            "total_pairs": total_pairs,
            "unique_drugs": unique_drugs,
            "tier1_count": tier1_count,
            "tier2_count": tier2_count,
            "tier_breakdown": tier_breakdown,
            "category_breakdown": category_breakdown,
            "tall_man_pairs": int(agg_row["tall_man_cnt"] or 0),
            "same_first_letter_pairs": int(agg_row["same_letter_cnt"] or 0),
            "average_poca_combined_score": round(float(agg_row["avg_poca"] or 0.0), 4),
            "v1_baseline_separate": True,
            "evidence_separation_note": (
                "Live SQLite counts for the V3.4 15,000-pair LASA catalog. "
                "Historical V1.0 Validated Baseline metrics (N=250, 106 reference pairs, 97.6% accuracy) "
                "remain strictly separate and untouched at /api/v1/governance/v1-baseline."
            ),
        }
        if total_pairs >= 15_000:
            _STATS_CACHE[cache_key] = dict(stats)
        return stats
    finally:
        conn.close()


def search_lasa_15k_drugs(
    db_path: Path,
    *,
    q: str = "",
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Fast indexed autocomplete search across all 6,891 unique drugs in lasa_pairs."""
    effective_limit = min(max(1, int(limit)), 50)
    q_clean = (q or "").strip().lower()

    conn = get_connection(db_path)
    try:
        if q_clean:
            prefix_pat = f"{_escape_like(q_clean)}%"
            contains_pat = f"%{_escape_like(q_clean)}%"
            rows = conn.execute(
                """
                SELECT drug_a, drug_b, drug_a_normalized, drug_b_normalized,
                       rxcui_a, rxcui_b, evidence_tier, poca_combined_score
                FROM lasa_pairs
                WHERE drug_a_normalized LIKE ? ESCAPE '\\'
                   OR drug_b_normalized LIKE ? ESCAPE '\\'
                ORDER BY
                    CASE
                        WHEN drug_a_normalized = ? OR drug_b_normalized = ? THEN 0
                        WHEN drug_a_normalized LIKE ? ESCAPE '\\' OR drug_b_normalized LIKE ? ESCAPE '\\' THEN 1
                        ELSE 2
                    END ASC,
                    CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
                    poca_combined_score DESC
                LIMIT 120
                """,
                (
                    contains_pat,
                    contains_pat,
                    q_clean,
                    q_clean,
                    prefix_pat,
                    prefix_pat,
                    TIER_1_LABEL,
                ),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT drug_a, drug_b, drug_a_normalized, drug_b_normalized,
                       rxcui_a, rxcui_b, evidence_tier, poca_combined_score
                FROM lasa_pairs
                WHERE evidence_tier = ?
                ORDER BY authority_count DESC, poca_combined_score DESC
                LIMIT 80
                """,
                (TIER_1_LABEL,),
            ).fetchall()

        drugs_acc: dict[str, dict[str, Any]] = {}
        for r in rows:
            is_t1 = str(r["evidence_tier"]).startswith("Tier 1")
            for disp, norm, rxcui, partner in (
                (
                    str(r["drug_a"]),
                    str(r["drug_a_normalized"]),
                    r["rxcui_a"],
                    str(r["drug_b"]),
                ),
                (
                    str(r["drug_b"]),
                    str(r["drug_b_normalized"]),
                    r["rxcui_b"],
                    str(r["drug_a"]),
                ),
            ):
                if q_clean and q_clean not in norm:
                    continue
                entry = drugs_acc.get(norm)
                if entry is None:
                    has_tm = _has_tall_man_casing(disp)
                    drugs_acc[norm] = {
                        "name": disp,
                        "tall_man": disp,
                        "normalized": norm,
                        "_has_tm": has_tm,
                        "rxcui": str(rxcui) if rxcui else None,
                        "has_tier1": is_t1,
                        "top_partner": partner,
                    }
                else:
                    if not entry["_has_tm"] and _has_tall_man_casing(disp):
                        entry["name"] = disp
                        entry["tall_man"] = disp
                        entry["_has_tm"] = True
                    if is_t1:
                        entry["has_tier1"] = True
                    if entry["rxcui"] is None and rxcui:
                        entry["rxcui"] = str(rxcui)

        ranked = sorted(
            drugs_acc.values(),
            key=lambda d: (
                0 if (q_clean and d["normalized"] == q_clean) else 1,
                0 if (q_clean and d["normalized"].startswith(q_clean)) else 1,
                0 if d["has_tier1"] else 1,
                d["normalized"],
            ),
        )[:effective_limit]

        for item in ranked:
            item.pop("_has_tm", None)
        return ranked
    finally:
        conn.close()


def _resolve_anchor_drug(conn: sqlite3.Connection, query_drug: str) -> str | None:
    """Resolve user drug query to an exact normalized drug key in lasa_pairs."""
    q_norm = query_drug.strip().lower()
    if not q_norm:
        return None

    exact = conn.execute(
        """
        SELECT drug_a_normalized, drug_b_normalized
        FROM lasa_pairs
        WHERE drug_a_normalized = ? OR drug_b_normalized = ?
        LIMIT 1
        """,
        (q_norm, q_norm),
    ).fetchone()
    if exact is not None:
        return q_norm

    # Prefix search next (fast B-tree scan)
    prefix_pat = f"{_escape_like(q_norm)}%"
    pref_rows = conn.execute(
        """
        SELECT drug_a_normalized, drug_b_normalized, evidence_tier, poca_combined_score
        FROM lasa_pairs
        WHERE drug_a_normalized LIKE ? ESCAPE '\\'
           OR drug_b_normalized LIKE ? ESCAPE '\\'
        ORDER BY
            CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
            poca_combined_score DESC
        LIMIT 25
        """,
        (prefix_pat, prefix_pat, TIER_1_LABEL),
    ).fetchall()
    for r in pref_rows:
        a_n = str(r["drug_a_normalized"])
        b_n = str(r["drug_b_normalized"])
        if a_n.startswith(q_norm):
            return a_n
        if b_n.startswith(q_norm):
            return b_n

    # Substring fallback across all 6,891 drugs
    sub_pat = f"%{_escape_like(q_norm)}%"
    sub_rows = conn.execute(
        """
        SELECT drug_a_normalized, drug_b_normalized, evidence_tier, poca_combined_score
        FROM lasa_pairs
        WHERE drug_a_normalized LIKE ? ESCAPE '\\'
           OR drug_b_normalized LIKE ? ESCAPE '\\'
        ORDER BY
            CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
            poca_combined_score DESC
        LIMIT 25
        """,
        (sub_pat, sub_pat, TIER_1_LABEL),
    ).fetchall()
    for r in sub_rows:
        a_n = str(r["drug_a_normalized"])
        b_n = str(r["drug_b_normalized"])
        if q_norm in a_n:
            return a_n
        if q_norm in b_n:
            return b_n

    return None


def build_smart_lasa_graph(
    db_path: Path,
    *,
    drug: str = "",
    tier: str = "",
    limit: int = 100,
) -> dict[str, Any]:
    """
    Build a 60-FPS Cytoscape subgraph from SQLite WAL:
    - When `drug` is empty: top `limit` (default 100) highest-risk interconnected nodes & edges
      prioritizing Tier 1 Regulatory Confirmed pairs.
    - When `drug` is provided: focused neighborhood subgraph (anchor drug + up to 40 connected
      neighbors + all cross-edges across the 15,000-pair database).
    """
    effective_limit = min(max(10, int(limit)), 200)
    tier_key, exact_tier = normalize_tier_filter(tier)
    clean_drug = (drug or "").strip()

    stats = get_lasa_stats(db_path)
    db_totals = {
        "total_pairs": stats["total_pairs"],
        "unique_drugs": stats["unique_drugs"],
        "tier1_pairs": stats["tier1_count"],
        "tier2_pairs": stats["tier2_count"],
    }

    conn = get_connection(db_path)
    try:
        selected_rows: list[dict[str, Any]] = []
        selected_norms: set[str] = set()
        anchor_norm: str | None = None

        if clean_drug:
            anchor_norm = _resolve_anchor_drug(conn, clean_drug)
            if anchor_norm is None:
                return {
                    "mode": "neighborhood",
                    "focused_drug": None,
                    "focused_drug_normalized": None,
                    "tier_filter": tier_key,
                    "database_totals": db_totals,
                    "total_nodes": 0,
                    "total_edges": 0,
                    "tier1_edges": 0,
                    "tier2_edges": 0,
                    "nodes": [],
                    "edges": [],
                }

            tier_clause = "AND evidence_tier = ?" if exact_tier is not None else ""
            direct_params: list[Any] = [anchor_norm, anchor_norm]
            if exact_tier is not None:
                direct_params.append(exact_tier)
            direct_params.append(TIER_1_LABEL)

            direct_rows = conn.execute(
                f"""
                SELECT * FROM lasa_pairs
                WHERE (drug_a_normalized = ? OR drug_b_normalized = ?)
                {tier_clause}
                ORDER BY
                    CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
                    authority_count DESC,
                    poca_combined_score DESC,
                    pair_id ASC
                LIMIT 120
                """,
                direct_params,
            ).fetchall()

            # If a narrow tier filter yielded 0 edges for an existing drug, fall back across all tiers
            # only if tier was not strictly locked, or keep anchor node visible if strictly filtered.
            max_neighbors = min(40, max(1, effective_limit - 1))
            neighbor_norms: list[str] = []
            seen_nb: set[str] = {anchor_norm}
            for r in direct_rows:
                a_n = str(r["drug_a_normalized"])
                b_n = str(r["drug_b_normalized"])
                other = b_n if a_n == anchor_norm else a_n
                if other not in seen_nb:
                    seen_nb.add(other)
                    neighbor_norms.append(other)
                    if len(neighbor_norms) >= max_neighbors:
                        break

            sub_norms = [anchor_norm, *neighbor_norms]
            selected_norms = set(sub_norms)

            if len(sub_norms) > 1:
                placeholders = ", ".join("?" for _ in sub_norms)
                cross_params: list[Any] = [*sub_norms, *sub_norms]
                if exact_tier is not None:
                    cross_params.append(exact_tier)
                cross_params.append(TIER_1_LABEL)

                cross_rows = conn.execute(
                    f"""
                    SELECT * FROM lasa_pairs
                    WHERE drug_a_normalized IN ({placeholders})
                      AND drug_b_normalized IN ({placeholders})
                      {tier_clause}
                    ORDER BY
                        CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
                        authority_count DESC,
                        poca_combined_score DESC,
                        pair_id ASC
                    LIMIT 240
                    """,
                    cross_params,
                ).fetchall()
                selected_rows = [serialize_lasa_row(r) for r in cross_rows]
        else:
            # Overview Mode: Top interconnected high-risk clusters (prioritizing Tier 1 Regulatory pairs)
            where_sql = "WHERE evidence_tier = ?" if exact_tier is not None else ""
            cand_params: list[Any] = [exact_tier] if exact_tier is not None else []
            cand_params.extend([TIER_1_LABEL, 650])

            cand_raw = conn.execute(
                f"""
                SELECT * FROM lasa_pairs
                {where_sql}
                ORDER BY
                    CASE WHEN evidence_tier = ? THEN 0 ELSE 1 END ASC,
                    authority_count DESC,
                    poca_combined_score DESC,
                    pair_id ASC
                LIMIT ?
                """,
                cand_params,
            ).fetchall()
            candidates = [serialize_lasa_row(r) for r in cand_raw]

            cand_deg: dict[str, int] = {}
            for item in candidates:
                a_n = item["drug_a_normalized"]
                b_n = item["drug_b_normalized"]
                cand_deg[a_n] = cand_deg.get(a_n, 0) + 1
                cand_deg[b_n] = cand_deg.get(b_n, 0) + 1

            ranked = sorted(
                candidates,
                key=lambda item: (
                    0 if item["tier_number"] == 1 else 1,
                    0
                    if (
                        cand_deg.get(item["drug_a_normalized"], 0) >= 2
                        or cand_deg.get(item["drug_b_normalized"], 0) >= 2
                    )
                    else 1,
                    -min(
                        8,
                        cand_deg.get(item["drug_a_normalized"], 0)
                        + cand_deg.get(item["drug_b_normalized"], 0),
                    ),
                    -item["authority_count"],
                    -item["poca_combined_score"],
                    item["pair_id"],
                ),
            )

            picked_ids: set[str] = set()
            for item in ranked:
                if len(selected_rows) >= effective_limit:
                    break
                a_n = item["drug_a_normalized"]
                b_n = item["drug_b_normalized"]
                new_nodes = (0 if a_n in selected_norms else 1) + (
                    0 if b_n in selected_norms else 1
                )
                if len(selected_norms) + new_nodes > effective_limit:
                    continue
                selected_norms.add(a_n)
                selected_norms.add(b_n)
                selected_rows.append(item)
                picked_ids.add(item["pair_id"])

            # Fill any remaining edge budget with cross-edges between already-selected nodes
            if len(selected_rows) < effective_limit:
                for item in candidates:
                    if len(selected_rows) >= effective_limit:
                        break
                    if item["pair_id"] in picked_ids:
                        continue
                    if (
                        item["drug_a_normalized"] in selected_norms
                        and item["drug_b_normalized"] in selected_norms
                    ):
                        selected_rows.append(item)
                        picked_ids.add(item["pair_id"])

        # Compute true total connection count across all 15,000 pairs for visible nodes
        total_db_degree: dict[str, int] = {n: 0 for n in selected_norms}
        anchor_display_fallback: str | None = None
        if selected_norms:
            norm_list = list(selected_norms)
            placeholders = ", ".join("?" for _ in norm_list)
            deg_rows = conn.execute(
                f"""
                SELECT drug_a, drug_b, drug_a_normalized, drug_b_normalized
                FROM lasa_pairs
                WHERE drug_a_normalized IN ({placeholders})
                   OR drug_b_normalized IN ({placeholders})
                """,
                [*norm_list, *norm_list],
            ).fetchall()
            for dr in deg_rows:
                da_n = str(dr["drug_a_normalized"])
                db_n = str(dr["drug_b_normalized"])
                if da_n in total_db_degree:
                    total_db_degree[da_n] += 1
                    if anchor_norm and da_n == anchor_norm and anchor_display_fallback is None:
                        anchor_display_fallback = str(dr["drug_a"])
                if db_n in total_db_degree:
                    total_db_degree[db_n] += 1
                    if anchor_norm and db_n == anchor_norm and anchor_display_fallback is None:
                        anchor_display_fallback = str(dr["drug_b"])

        # Assemble nodes and edges
        node_acc: dict[str, dict[str, Any]] = {}

        def _ensure_node(norm_key: str, display_name: str, rxcui: str | None) -> dict[str, Any]:
            existing = node_acc.get(norm_key)
            if existing is None:
                has_tm = _has_tall_man_casing(display_name)
                node_acc[norm_key] = {
                    "id": norm_key,
                    "normalized": norm_key,
                    "label": display_name,
                    "tall_man": display_name,
                    "_has_tm": has_tm,
                    "rxcui": rxcui,
                    "is_focused": norm_key == anchor_norm,
                    "has_tier1": False,
                    "tall_man_listed": has_tm,
                    "max_poca_score": 0.0,
                    "degree": 0,
                    "total_db_degree": total_db_degree.get(norm_key, 0),
                    "_neighbors": [],
                }
                return node_acc[norm_key]
            # Upgrade label if a pair provides explicit Tall Man mixed-case lettering
            if not existing["_has_tm"] and _has_tall_man_casing(display_name):
                existing["label"] = display_name
                existing["tall_man"] = display_name
                existing["_has_tm"] = True
                existing["tall_man_listed"] = True
            if existing["rxcui"] is None and rxcui:
                existing["rxcui"] = rxcui
            return existing

        if anchor_norm and anchor_norm not in node_acc:
            _ensure_node(anchor_norm, anchor_display_fallback or clean_drug, None)

        edges_out: list[dict[str, Any]] = []
        tier1_edges = 0
        tier2_edges = 0

        for item in selected_rows:
            a_n = item["drug_a_normalized"]
            b_n = item["drug_b_normalized"]
            na = _ensure_node(a_n, item["drug_a"], item["rxcui_a"])
            nb = _ensure_node(b_n, item["drug_b"], item["rxcui_b"])

            is_t1 = item["tier_number"] == 1
            poca = float(item["poca_combined_score"])
            score_pct = round(poca * 100.0, 1)

            if is_t1:
                tier1_edges += 1
                na["has_tier1"] = True
                nb["has_tier1"] = True
            else:
                tier2_edges += 1

            if item["tall_man_listed"]:
                na["tall_man_listed"] = True
                nb["tall_man_listed"] = True

            na["max_poca_score"] = max(na["max_poca_score"], poca)
            nb["max_poca_score"] = max(nb["max_poca_score"], poca)
            na["degree"] += 1
            nb["degree"] += 1

            edge_sev = "critical" if (is_t1 or poca >= 0.78) else "caution"
            edges_out.append({
                "id": item["pair_id"],
                "pair_id": item["pair_id"],
                "source": a_n,
                "target": b_n,
                "drug_a": item["drug_a"],
                "drug_b": item["drug_b"],
                "evidence_tier": item["evidence_tier"],
                "tier_number": item["tier_number"],
                "category": item["category"],
                "tall_man_listed": item["tall_man_listed"],
                "poca_combined_score": poca,
                "score_pct": score_pct,
                "bisim_score": item["bisim_score"],
                "orthographic_similarity": item["orthographic_similarity"],
                "phonetic_similarity": item["phonetic_similarity"],
                "authority_count": item["authority_count"],
                "authorities": item["authorities"],
                "severity": edge_sev,
            })

            na["_neighbors"].append({
                "id": b_n,
                "drug": item["drug_b"],
                "tall_man": nb["tall_man"],
                "pair_id": item["pair_id"],
                "evidence_tier": item["evidence_tier"],
                "tier_number": item["tier_number"],
                "poca_combined_score": poca,
                "score_pct": score_pct,
                "category": item["category"],
                "authority_count": item["authority_count"],
                "authorities": item["authorities"],
                "rxcui": item["rxcui_b"],
            })
            nb["_neighbors"].append({
                "id": a_n,
                "drug": item["drug_a"],
                "tall_man": na["tall_man"],
                "pair_id": item["pair_id"],
                "evidence_tier": item["evidence_tier"],
                "tier_number": item["tier_number"],
                "poca_combined_score": poca,
                "score_pct": score_pct,
                "category": item["category"],
                "authority_count": item["authority_count"],
                "authorities": item["authorities"],
                "rxcui": item["rxcui_a"],
            })

        nodes_out: list[dict[str, Any]] = []
        for norm_key in sorted(
            node_acc.keys(),
            key=lambda k: (
                0 if k == anchor_norm else 1,
                0 if node_acc[k]["has_tier1"] else 1,
                -node_acc[k]["degree"],
                -node_acc[k]["max_poca_score"],
                k,
            ),
        ):
            n = node_acc[norm_key]
            raw_nbs: list[dict[str, Any]] = n.pop("_neighbors")
            n.pop("_has_tm", None)

            # Refresh tall_man on neighbor entries after all labels were finalized
            for entry in raw_nbs:
                partner_node = node_acc.get(entry["id"])
                if partner_node is not None:
                    entry["tall_man"] = partner_node["tall_man"]

            sorted_nbs = sorted(
                raw_nbs,
                key=lambda x: (
                    0 if x["tier_number"] == 1 else 1,
                    -x["authority_count"],
                    -x["poca_combined_score"],
                    x["id"],
                ),
            )
            seen_ids: set[str] = set()
            top_nbs: list[dict[str, Any]] = []
            for entry in sorted_nbs:
                if entry["id"] in seen_ids:
                    continue
                seen_ids.add(entry["id"])
                top_nbs.append(entry)
                if len(top_nbs) >= 8:
                    break

            max_poca = round(float(n["max_poca_score"]), 4)
            if n["has_tier1"]:
                sev = "critical"
            elif max_poca >= 0.72:
                sev = "caution"
            else:
                sev = "clinical"

            n["max_poca_score"] = max_poca
            n["max_score_pct"] = round(max_poca * 100.0, 1)
            n["severity"] = sev
            n["top_neighbors"] = top_nbs
            nodes_out.append(n)

        focused_display = (
            node_acc[anchor_norm]["tall_man"]
            if (anchor_norm and anchor_norm in node_acc)
            else None
        )

        return {
            "mode": "neighborhood" if clean_drug else "overview",
            "focused_drug": focused_display,
            "focused_drug_normalized": anchor_norm,
            "tier_filter": tier_key,
            "database_totals": db_totals,
            "total_nodes": len(nodes_out),
            "total_edges": len(edges_out),
            "tier1_edges": tier1_edges,
            "tier2_edges": tier2_edges,
            "nodes": nodes_out,
            "edges": edges_out,
        }
    finally:
        conn.close()
