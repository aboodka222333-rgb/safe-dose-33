"""API integration tests: WAL health, 5 presets, telemetry persistence, RxNorm/openFDA fallback & cache."""
from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from app.db.database import get_recent_audit_trail, set_api_cache


def test_health_wal_and_registry(client: TestClient):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["db_journal_mode"] == "wal"
    assert body["kb_pairs"] == 158
    assert body["gs1_mod10_verified"] is True
    assert body["evidence_badge"] == "V3.0 Engineering Architecture"
    assert body["ml_cv_metrics"]["folds"] == 5


def test_five_presets_and_audit_trail(client: TestClient, temp_db):
    resp = client.get("/api/v1/presets")
    assert resp.status_code == 200
    presets = resp.json()
    assert len(presets) == 5

    for preset in presets:
        ar = client.post("/api/v1/analyze", json=preset["payload"])
        assert ar.status_code == 200
        out = ar.json()
        assert "**" not in out["explanation_en"]
        assert "**" not in out["explanation_ar"]
        if preset["id"] == "safe-control":
            assert out["alert_tier"] == 1
            assert out["final_score"] < 50.0
        elif preset["id"] == "vincristine-vinblastine-gap":
            assert out["alert_tier"] == 4
            assert out["final_score"] >= 90.0
            assert out["v1_gap_resolved"] is True
        elif preset["id"] == "hydroxyzine-hydralazine-i10":
            assert out["alert_tier"] == 4
            assert out["final_score"] >= 92.0
        elif preset["id"] == "metoprolol-er-ir-abbrev":
            assert out["alert_tier"] == 4
            assert out["final_score"] >= 88.0

    rows = get_recent_audit_trail(limit=10, db_path=temp_db)
    assert len(rows) == 5


def test_telemetry_accept_override_persistence(client: TestClient):
    ar = client.post(
        "/api/v1/analyze",
        json={"drug_a": "Vincristine", "drug_b": "Vinblastine", "route": "IV", "icd10_code": "C91.0"},
    )
    req_id = ar.json()["request_id"]

    d1 = client.post(
        "/api/v1/telemetry/decision",
        json={
            "audit_request_id": req_id,
            "drug_a": "Vincristine",
            "drug_b": "Vinblastine",
            "alert_tier": 4,
            "action": "accepted",
        },
    )
    assert d1.status_code == 200
    assert d1.json()["summary"]["accepted_count"] == 1
    assert d1.json()["summary"]["ppv_pct"] == 100.0

    d2 = client.post(
        "/api/v1/telemetry/decision",
        json={
            "audit_request_id": req_id,
            "drug_a": "Vincristine",
            "drug_b": "Vinblastine",
            "alert_tier": 4,
            "action": "overridden",
            "override_reason_code": "VERIFIED_PROTOCOL",
            "override_reason_text": "Dual oncology pharmacist verification complete.",
        },
    )
    assert d2.status_code == 200
    summary = d2.json()["summary"]
    assert summary["total_decisions"] == 2
    assert summary["accepted_count"] == 1
    assert summary["overridden_count"] == 1
    assert summary["ppv_pct"] == 50.0
    assert summary["override_rate_pct"] == 50.0


def test_external_rxnorm_openfda_timeout_fallback_and_cache(client: TestClient, temp_db, monkeypatch):
    # 1. Timeout triggers graceful offline fallback (200 OK, zero crash)
    async def _raise_timeout(self, *args, **kwargs):
        raise httpx.TimeoutException("simulated 5s timeout")

    monkeypatch.setattr(httpx.AsyncClient, "get", _raise_timeout)

    r_off = client.get("/api/v1/external/rxnorm", params={"term": "Prednisone"})
    assert r_off.status_code == 200
    assert r_off.json()["source"] == "local_kb_offline"
    assert r_off.json()["timeout_sec"] == 5.0
    assert len(r_off.json()["candidates"]) >= 1

    f_off = client.get("/api/v1/external/openfda", params={"drug": "Vincristine"})
    assert f_off.status_code == 200
    assert f_off.json()["source"] == "local_kb_offline"
    assert len(f_off.json()["warnings"]) >= 1

    # 2. Pre-populated SQLite cache returns source == 'sqlite_cache'
    set_api_cache(
        "rxnorm:prednisone",
        "rxnorm",
        {
            "query": "Prednisone",
            "source": "live_api",
            "timeout_sec": 5.0,
            "candidates": [{"rxcui": "8640", "name": "prednisone", "score": "100"}],
            "properties": {"rxcui": "8640", "name": "prednisone"},
            "offline_reason": None,
            "fetched_at": None,
        },
        db_path=temp_db,
    )
    r_cache = client.get("/api/v1/external/rxnorm", params={"term": "Prednisone"})
    assert r_cache.status_code == 200
    assert r_cache.json()["source"] == "sqlite_cache"
    assert r_cache.json()["candidates"][0]["rxcui"] == "8640"


def test_drug_autocomplete_search(client: TestClient):
    resp = client.get("/api/v1/drugs", params={"q": "pred", "limit": 5})
    assert resp.status_code == 200
    names = [d["name"] for d in resp.json()]
    assert "Prednisone" in names
    assert "Prednisolone" in names
