"""Workspace 5 — Cytoscape.js LASA Knowledge Graph builder from the 158-pair registry."""
from __future__ import annotations

from typing import Any

from app.config import EVIDENCE_BADGE_V3
from app.engine.orthographic import compute_layer1
from app.engine.phonetic import compute_layer2
from app.engine.pipeline import SafeDoseEngine

CLUSTER_META: dict[str, tuple[str, str, str]] = {
    "oncology": ("Oncology (L)", "الأورام (L)", "#E11D48"),
    "cardiology": ("Cardiology (C)", "القلب والأوعية (C)", "#60A5FA"),
    "cns": ("CNS / Neuro (N)", "الجهاز العصبي (N)", "#93C5FD"),
    "endocrine_gi": ("Endocrine / GI (A)", "الغدد والهضم (A)", "#FBBF24"),
    "anti_infective": ("Anti-Infective (J)", "مضادات العدوى (J)", "#34D399"),
    "hematology": ("Hematology (B)", "أمراض الدم (B)", "#FB7185"),
    "hormones": ("Hormones (H)", "الهرمونات (H)", "#A78BFA"),
    "respiratory": ("Respiratory (R)", "التنفسي (R)", "#38BDF8"),
    "other": ("Other Classes", "فئات أخرى", "#A1A1AA"),
}


def _cluster_from_atc(atc: str) -> str:
    prefix = (atc or "").strip().upper()[:1]
    return {
        "L": "oncology",
        "C": "cardiology",
        "N": "cns",
        "A": "endocrine_gi",
        "J": "anti_infective",
        "B": "hematology",
        "H": "hormones",
        "R": "respiratory",
    }.get(prefix, "other")


def _compute_edge_score(drug_a: str, drug_b: str, high_alert: bool) -> float:
    l1 = compute_layer1(drug_a, drug_b)
    l2 = compute_layer2(drug_a, drug_b)
    raw = 0.56 * float(l1["layer1_score"]) + 0.36 * float(l2["layer2_score"]) + (12.0 if high_alert else 4.0)
    return round(min(99.5, max(52.0, raw)), 1)


def build_knowledge_graph(
    engine: SafeDoseEngine,
    *,
    cluster: str = "all",
    query: str = "",
    high_alert_only: bool = False,
) -> dict[str, Any]:
    """Return Cytoscape-ready nodes/edges with top-5 risk neighbors per node."""
    cluster_key = (cluster or "all").strip().lower()
    q_norm = (query or "").strip().lower()

    # Build full adjacency and cluster counts across all 158 pairs
    cluster_counts: dict[str, int] = {k: 0 for k in CLUSTER_META}
    all_nodes: dict[str, dict[str, Any]] = {}
    all_edges: list[dict[str, Any]] = []
    neighbor_map: dict[str, list[dict[str, Any]]] = {}

    for p in engine.registry.pairs:
        a = str(p["drug_a"])
        b = str(p["drug_b"])
        high_alert = bool(p.get("high_alert", False))
        pair_score = _compute_edge_score(a, b, high_alert)

        for name, tml, atc, routes, strengths, ncc in (
            (
                a,
                p.get("tall_man_a", a),
                p.get("atc_a", ""),
                p.get("routes_a", []),
                p.get("strengths_a", []),
                p.get("ncc_merp_level", "NCC MERP E"),
            ),
            (
                b,
                p.get("tall_man_b", b),
                p.get("atc_b", ""),
                p.get("routes_b", []),
                p.get("strengths_b", []),
                p.get("ncc_merp_level", "NCC MERP E"),
            ),
        ):
            if name not in all_nodes:
                c_key = _cluster_from_atc(str(atc))
                cluster_counts[c_key] = cluster_counts.get(c_key, 0) + 1
                all_nodes[name] = {
                    "id": name,
                    "label": name,
                    "tall_man": str(tml),
                    "atc": str(atc),
                    "cluster": c_key,
                    "cluster_label_en": CLUSTER_META[c_key][0],
                    "cluster_label_ar": CLUSTER_META[c_key][1],
                    "color": "#E11D48" if high_alert else CLUSTER_META[c_key][2],
                    "high_alert": high_alert,
                    "ncc_merp_level": str(ncc),
                    "routes": list(routes),
                    "strengths": list(strengths),
                }
            elif high_alert:
                all_nodes[name]["high_alert"] = True
                all_nodes[name]["color"] = "#E11D48"

        edge_id = f"e-{p.get('id', len(all_edges) + 1)}"
        all_edges.append({
            "id": edge_id,
            "source": a,
            "target": b,
            "score": pair_score,
            "high_alert": high_alert,
            "pair_id": p.get("id"),
        })

        neighbor_map.setdefault(a, []).append({
            "drug": b,
            "tall_man": str(p.get("tall_man_b", b)),
            "atc": str(p.get("atc_b", "")),
            "score": pair_score,
            "high_alert": high_alert,
        })
        neighbor_map.setdefault(b, []).append({
            "drug": a,
            "tall_man": str(p.get("tall_man_a", a)),
            "atc": str(p.get("atc_a", "")),
            "score": pair_score,
            "high_alert": high_alert,
        })

    # Attach sorted top-5 highest-risk neighbors to every node
    for name, node in all_nodes.items():
        nbs = sorted(
            neighbor_map.get(name, []),
            key=lambda x: (-1 if x["high_alert"] else 0, -x["score"], x["drug"]),
        )
        # Deduplicate neighbor drug names while keeping highest risk
        seen: set[str] = set()
        top5: list[dict[str, Any]] = []
        for nb in nbs:
            if nb["drug"] in seen:
                continue
            seen.add(nb["drug"])
            top5.append(nb)
            if len(top5) >= 5:
                break
        node["top_neighbors"] = top5
        node["degree"] = len(nbs)

    # Filter nodes by cluster, high_alert_only, and query (keeping direct partners of matched nodes)
    matched_ids: set[str] = set()
    for name, node in all_nodes.items():
        if high_alert_only and not node["high_alert"]:
            continue
        if cluster_key != "all" and node["cluster"] != cluster_key:
            continue
        if q_norm:
            hay = f"{name} {node['tall_man']} {node['atc']}".lower()
            if q_norm not in hay:
                continue
        matched_ids.add(name)

    # Include direct partner nodes so edges remain connected during cluster/search filtering
    visible_ids = set(matched_ids)
    for e in all_edges:
        if e["source"] in matched_ids or e["target"] in matched_ids:
            if not high_alert_only or (
                all_nodes[e["source"]]["high_alert"] and all_nodes[e["target"]]["high_alert"]
            ):
                visible_ids.add(e["source"])
                visible_ids.add(e["target"])

    filtered_nodes = [all_nodes[nid] for nid in sorted(visible_ids)]
    filtered_edges = [
        e for e in all_edges if e["source"] in visible_ids and e["target"] in visible_ids
    ]

    clusters_out = [
        {
            "key": k,
            "label_en": meta[0],
            "label_ar": meta[1],
            "color": meta[2],
            "count": cluster_counts.get(k, 0),
        }
        for k, meta in CLUSTER_META.items()
        if cluster_counts.get(k, 0) > 0
    ]

    return {
        "evidence_badge": EVIDENCE_BADGE_V3,
        "total_registry_pairs": len(engine.registry.pairs),
        "total_nodes": len(filtered_nodes),
        "total_edges": len(filtered_edges),
        "clusters": clusters_out,
        "nodes": filtered_nodes,
        "edges": filtered_edges,
    }
