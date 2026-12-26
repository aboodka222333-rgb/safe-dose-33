"""Tests for additive Milestone 3 & 4 endpoints (WS 5-8)."""
from __future__ import annotations


def test_knowledge_graph_and_filters(client):
    r = client.get("/api/v1/graph")
    assert r.status_code == 200
    data = r.json()
    assert data["evidence_badge"] == "V3.0 Engineering Architecture"
    assert data["total_registry_pairs"] >= 158
    assert data["total_edges"] >= 158
    assert data["total_nodes"] >= 200
    assert len(data["clusters"]) >= 4
    # Every node has top_neighbors <= 5
    for node in data["nodes"][:20]:
        assert "top_neighbors" in node
        assert len(node["top_neighbors"]) <= 5

    # Cluster filter narrows graph cleanly
    r_onc = client.get("/api/v1/graph?cluster=oncology")
    assert r_onc.status_code == 200
    onc = r_onc.json()
    assert 0 < onc["total_nodes"] < data["total_nodes"]


def test_shelf_optimizer_reaches_zero_collision(client):
    r = client.post("/api/v1/operations/shelf/optimize", json={})
    assert r.status_code == 200
    data = r.json()
    assert data["rows"] == 4
    assert data["cols"] == 6
    assert len(data["initial_grid"]) == 24
    assert len(data["optimized_grid"]) == 24
    assert data["initial_collisions"] > 0
    assert data["optimized_collisions"] == 0
    assert data["optimized_collision_pct"] == 0.0


def test_bulk_sample_shift_and_audit(client):
    r_sample = client.get("/api/v1/operations/bulk/sample-shift?count=50")
    assert r_sample.status_code == 200
    items = r_sample.json()["items"]
    assert len(items) == 50

    r_audit = client.post("/api/v1/operations/bulk/audit", json={"items": items})
    assert r_audit.status_code == 200
    data = r_audit.json()
    assert data["summary"]["total"] == 50
    assert data["summary"]["tier4"] >= 3
    assert data["summary"]["tier1"] >= 1
    assert any(row["v1_gap_resolved"] for row in data["results"])


def test_osce_cases_and_sqlite_persistence(client):
    for tier in ("tier_1", "tier_2", "tier_3"):
        r = client.get(f"/api/v1/osce/cases?difficulty={tier}")
        assert r.status_code == 200
        assert len(r.json()["cases"]) == 6

    payload = {
        "user_label": "Dr. Test Pharmacist",
        "difficulty": "tier_3",
        "score_pct": 83.3,
        "total_cases": 6,
        "correct_cases": 5,
        "elapsed_seconds": 64.5,
        "category_scores": {
            "orthographic": 100.0,
            "phonetic": 100.0,
            "dose_abbrev": 50.0,
            "high_alert": 100.0,
        },
    }
    r_save = client.post("/api/v1/osce/sessions", json=payload)
    assert r_save.status_code == 200
    assert r_save.json()["session"]["id"] >= 1

    r_list = client.get("/api/v1/osce/sessions")
    assert r_list.status_code == 200
    assert r_list.json()["summary"]["total_sessions"] == 1
    assert r_list.json()["sessions"][0]["user_label"] == "Dr. Test Pharmacist"


def test_governance_v1_baseline_immutable_and_near_miss_settings(client):
    r_v1 = client.get("/api/v1/governance/v1-baseline")
    assert r_v1.status_code == 200
    base = r_v1.json()["baseline"]
    assert r_v1.json()["evidence_badge"] == "V1.0 Validated Baseline"
    assert base["confusion_matrix"] == {"tp": 123, "fp": 4, "tn": 121, "fn": 2}
    assert base["accuracy_pct"] == 97.6
    assert base["sensitivity_pct"] == 98.4
    assert base["specificity_pct"] == 96.8
    assert base["precision_pct"] == 96.85
    assert base["f1_score_pct"] == 97.62
    assert base["mcnemar_chi2"] == 24.32
    assert base["field_survey"]["participants"] == 100
    assert base["field_survey"]["acceptance_rate_pct"] == 91.0

    # Near-Miss persistence
    r_nm = client.post(
        "/api/v1/governance/near-miss",
        json={
            "ncc_merp_category": "B",
            "drug_ordered": "Hydralazine",
            "drug_near_dispensed": "Hydroxyzine",
            "department": "ICU",
            "contributing_factors": ["Look-alike packaging", "Night shift fatigue"],
            "corrective_action": "Separated bins and added Tall Man shelf labels",
            "reporter_role": "Pharmacist",
            "is_anonymous": True,
        },
    )
    assert r_nm.status_code == 200
    assert r_nm.json()["summary"]["total_reports"] == 1
    assert r_nm.json()["summary"]["by_category"]["B"] == 1

    # Settings persistence
    r_put = client.put(
        "/api/v1/governance/settings",
        json={"shadow_mode": True, "department_preset": "icu"},
    )
    assert r_put.status_code == 200
    assert r_put.json()["shadow_mode"] is True
    assert r_put.json()["department_preset"] == "icu"

    r_sum = client.get("/api/v1/governance/summary")
    assert r_sum.status_code == 200
    s = r_sum.json()
    assert s["evidence_badge"] == "V3.0 Engineering Architecture"
    assert s["settings"]["department_preset"] == "icu"
    assert s["near_miss_summary"]["total_reports"] == 1
