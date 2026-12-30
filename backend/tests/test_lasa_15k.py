"""Integration tests for Safe-Dose 3.4 — 15,000-Pair SQLite WAL Backend & Smart Knowledge Graph."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.db.database import get_connection
from scripts.import_15k_lasa import ensure_15k_lasa_imported, import_15k_lasa


def test_import_15k_lasa_idempotent_wal_and_indexes(temp_db: Path):
    res1 = import_15k_lasa(db_path=temp_db)
    assert res1["row_count"] == 15000
    assert res1["journal_mode"] == "wal"

    # Second startup check must skip re-importing when >= 15,000 rows already exist
    res2 = ensure_15k_lasa_imported(db_path=temp_db)
    assert res2["imported"] is False
    assert res2["row_count"] == 15000

    conn = get_connection(temp_db)
    try:
        idx_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='lasa_pairs'"
        ).fetchall()
        idx_names = {str(r["name"]) for r in idx_rows}
        assert "idx_lasa_drug_a_norm" in idx_names
        assert "idx_lasa_drug_b_norm" in idx_names
        assert "idx_lasa_evidence_tier" in idx_names
        assert "idx_lasa_category" in idx_names
        assert "idx_lasa_poca_desc" in idx_names
    finally:
        conn.close()


def test_lasa_stats_and_v1_baseline_strictly_separate(client: TestClient):
    resp = client.get("/api/lasa/stats")
    assert resp.status_code == 200
    stats = resp.json()
    assert stats["total_pairs"] == 15000
    assert stats["unique_drugs"] == 6891
    assert stats["tier1_count"] == 1140
    assert stats["tier2_count"] == 13860
    assert stats["category_breakdown"]["Generic-Generic"] == 9337
    assert stats["category_breakdown"]["Brand-Brand"] == 2928
    assert stats["category_breakdown"]["Brand-Generic"] == 2735

    # Ensure historical V1.0 validated baseline remains untouched
    v1_resp = client.get("/api/v1/governance/v1-baseline")
    assert v1_resp.status_code == 200
    v1 = v1_resp.json()["baseline"]
    assert v1["reference_pairs"] == 106
    assert v1["test_scenarios_n"] == 250
    assert v1["accuracy_pct"] == 97.6


def test_lasa_pairs_pagination_search_filters_and_limit_cap(client: TestClient):
    # Default page=1, limit=50
    r1 = client.get("/api/lasa/pairs")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["total"] == 15000
    assert b1["page"] == 1
    assert b1["limit"] == 50
    assert len(b1["items"]) == 50
    assert isinstance(b1["items"][0]["authorities"], list)

    # Cap limit at 100
    r_cap = client.get("/api/lasa/pairs", params={"limit": 500, "page": 2})
    assert r_cap.status_code == 200
    b_cap = r_cap.json()
    assert b_cap["limit"] == 100
    assert b_cap["page"] == 2
    assert len(b_cap["items"]) == 100

    # Tier 1 & Tier 2 filters
    r_t1 = client.get("/api/lasa/pairs", params={"tier": "1"})
    assert r_t1.status_code == 200
    assert r_t1.json()["total"] == 1140
    assert all(it["evidence_tier"].startswith("Tier 1") for it in r_t1.json()["items"])

    r_t2 = client.get("/api/lasa/pairs", params={"tier": "2"})
    assert r_t2.status_code == 200
    assert r_t2.json()["total"] == 13860

    # Category + search query
    r_q = client.get(
        "/api/lasa/pairs",
        params={"q": "acetazolamide", "category": "Generic-Generic"},
    )
    assert r_q.status_code == 200
    bq = r_q.json()
    assert bq["total"] >= 2
    assert any(
        "acetazolamide" in (it["drug_a_normalized"], it["drug_b_normalized"])
        for it in bq["items"]
    )


def test_lasa_check_exact_match_and_top_10_neighbors(client: TestClient):
    # Symmetric exact match lookup (B, A order)
    r_exact = client.get(
        "/api/lasa/check",
        params={"drug_a": "acetaZOLAMIDE", "drug_b": "acetaminophen"},
    )
    assert r_exact.status_code == 200
    body = r_exact.json()
    assert body["matched"] is True
    assert body["exact_match"] is not None
    assert body["exact_match"]["evidence_tier"] == "Tier 1 - Regulatory Confirmed"
    assert body["exact_match"]["poca_combined_score"] > 0.5
    assert "ISMP 2024" in body["exact_match"]["authorities"]
    assert 1 <= len(body["neighbors"]) <= 10

    # Tier 2 RxCUI exact pair check
    r_t2 = client.get(
        "/api/lasa/check",
        params={"drug_a": "xipamide", "drug_b": "zonisamide"},
    )
    assert r_t2.status_code == 200
    m2 = r_t2.json()["exact_match"]
    assert m2 is not None
    assert m2["rxcui_a"] == "11371"
    assert m2["rxcui_b"] == "39998"


def test_smart_lasa_graph_overview_and_neighborhood_expansion(client: TestClient):
    # 1. Empty drug -> top 100 highest-risk interconnected nodes & edges prioritizing Tier 1
    r_ov = client.get("/api/lasa/graph", params={"limit": 100})
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["mode"] == "overview"
    assert 10 <= ov["total_nodes"] <= 100
    assert 10 <= ov["total_edges"] <= 100
    assert ov["tier1_edges"] > 0
    assert ov["database_totals"]["total_pairs"] == 15000
    assert ov["database_totals"]["unique_drugs"] == 6891

    # 2. Focused drug neighborhood -> anchor + up to 40 neighbors + cross-edges
    r_nb = client.get("/api/lasa/graph", params={"drug": "amoxicillin"})
    assert r_nb.status_code == 200
    nb = r_nb.json()
    assert nb["mode"] == "neighborhood"
    assert nb["focused_drug_normalized"] == "amoxicillin"
    assert 2 <= nb["total_nodes"] <= 41
    focused_nodes = [n for n in nb["nodes"] if n["is_focused"]]
    assert len(focused_nodes) == 1
    assert focused_nodes[0]["normalized"] == "amoxicillin"
    # Verify cross-edge detection (e.g. ampicillin <-> cloxacillin / piperacillin)
    non_anchor_edges = [
        e for e in nb["edges"] if e["source"] != "amoxicillin" and e["target"] != "amoxicillin"
    ]
    assert len(non_anchor_edges) >= 1


def test_lasa_drugs_6891_autocomplete(client: TestClient):
    resp = client.get("/api/lasa/drugs", params={"q": "cefa", "limit": 10})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) >= 1
    assert any("cefa" in it["normalized"] for it in items)
