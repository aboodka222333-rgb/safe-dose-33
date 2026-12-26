"""Safe-Dose 3.2 tests: JWT auth, RBAC scopes, IDOR checks, Dual-DB isolation, Scalar docs & Correlation ID."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.db.database import get_connection, init_db, list_patient_medications
from app.main import create_app


def _make_dual_client(tmp_path: Path):
    prod_db = tmp_path / "prod.sqlite"
    demo_db = tmp_path / "demo_seed.sqlite"
    init_db(prod_db)
    app = create_app(db_path=prod_db, demo_db_path=demo_db)
    return app, prod_db, demo_db


def test_scalar_docs_and_correlation_id(tmp_path: Path):
    app, _, _ = _make_dual_client(tmp_path)
    with TestClient(app) as client:
        r = client.get("/api/docs")
        assert r.status_code == 200
        assert "scalar" in r.text.lower() or "Safe-Dose" in r.text
        assert r.headers.get("X-Correlation-ID")

        h = client.get("/api/v1/health", headers={"X-Correlation-ID": "cid-check-123"})
        assert h.status_code == 200
        assert h.headers.get("X-Correlation-ID") == "cid-check-123"
        assert h.json()["dual_db_isolation"] is True


def test_demo_switch_role_mints_all_four_scoped_tokens(tmp_path: Path):
    app, _, _ = _make_dual_client(tmp_path)
    expected_redirects = {
        "patient": "/patient",
        "pharmacist": "/clinical",
        "doctor": "/clinical",
        "developer": "/developers",
    }
    with TestClient(app) as client:
        for role, redirect in expected_redirects.items():
            r = client.post("/api/demo/switch-role", json={"role": role})
            assert r.status_code == 200
            body = r.json()
            assert body["redirect_to"] == redirect
            assert body["user"]["role"] == role
            assert body["user"]["is_demo"] is True
            assert body["db_isolated"] == "demo_seed.sqlite"

            me = client.get(
                "/api/auth/me",
                headers={"Authorization": f"Bearer {body['access_token']}"},
            )
            assert me.status_code == 200
            assert "demo:readonly" in me.json()["user"]["scopes"]


def test_rbac_patient_blocked_from_clinical_routes(tmp_path: Path):
    app, _, _ = _make_dual_client(tmp_path)
    with TestClient(app) as client:
        # Unauthenticated -> 401
        assert client.get("/api/clinical/summary").status_code == 401
        assert client.get("/api/patient/medications").status_code == 401

        # Patient demo token -> 403 on /api/clinical/*
        pat_tok = client.post("/api/demo/switch-role", json={"role": "patient"}).json()["access_token"]
        pat_headers = {"Authorization": f"Bearer {pat_tok}"}
        assert client.get("/api/patient/medications", headers=pat_headers).status_code == 200
        assert client.get("/api/clinical/summary", headers=pat_headers).status_code == 403
        assert (
            client.post(
                "/api/clinical/analyze",
                json={"drug_a": "Vincristine", "drug_b": "Vinblastine"},
                headers=pat_headers,
            ).status_code
            == 403
        )

        # Pharmacist demo token -> 200 on /api/clinical/*
        ph_tok = client.post("/api/demo/switch-role", json={"role": "pharmacist"}).json()["access_token"]
        ph_headers = {"Authorization": f"Bearer {ph_tok}"}
        res = client.get("/api/clinical/summary", headers=ph_headers)
        assert res.status_code == 200
        assert res.json()["db_isolated"] == "demo_seed.sqlite"


def test_strict_dual_db_isolation_and_demo_reset(tmp_path: Path):
    app, prod_db, demo_db = _make_dual_client(tmp_path)
    with TestClient(app) as client:
        # Register a real patient in prod.sqlite
        reg = client.post(
            "/api/auth/register",
            json={
                "email": "real.patient@example.sa",
                "password": "StrongPassword!123",
                "full_name": "Real Patient",
                "role": "patient",
            },
        )
        assert reg.status_code == 201
        real_tok = reg.json()["access_token"]
        real_uid = reg.json()["user"]["id"]
        real_headers = {"Authorization": f"Bearer {real_tok}"}

        add_real = client.post(
            "/api/patient/medications",
            json={"generic_name": "Warfarin", "dosage": "5 mg tablet", "schedule_slot": "evening", "schedule_time": "19:00"},
            headers=real_headers,
        )
        assert add_real.status_code == 201
        real_med_id = add_real.json()["medication"]["id"]

        # Switch to demo patient and mutate demo_seed.sqlite
        demo_tok = client.post("/api/demo/switch-role", json={"role": "patient"}).json()["access_token"]
        demo_headers = {"Authorization": f"Bearer {demo_tok}"}
        add_demo = client.post(
            "/api/patient/medications",
            json={"generic_name": "Aspirin", "dosage": "81 mg tablet", "schedule_slot": "morning", "schedule_time": "09:00"},
            headers=demo_headers,
        )
        assert add_demo.status_code == 201

        # Verify demo_seed.sqlite does NOT contain Warfarin, prod.sqlite does NOT contain Aspirin
        demo_meds = list_patient_medications("demo-patient", db_path=demo_db)
        assert any(m["generic_name"] == "Aspirin" for m in demo_meds)
        assert not any(m["generic_name"] == "Warfarin" for m in demo_meds)

        prod_meds = list_patient_medications(real_uid, db_path=prod_db)
        assert len(prod_meds) == 1
        assert prod_meds[0]["generic_name"] == "Warfarin"

        # Verify IDOR: demo patient cannot read/mutate real patient's medication or vice versa
        assert client.get(f"/api/patient/medications/{real_med_id}", headers=demo_headers).status_code == 404

        # Reset demo DB -> Aspirin disappears from demo_seed.sqlite, Warfarin remains untouched in prod.sqlite!
        reset_res = client.post("/api/demo/reset")
        assert reset_res.status_code == 200
        assert reset_res.json()["status"] == "reset"
        assert reset_res.json()["seeded_medications"] == 5

        demo_after = list_patient_medications("demo-patient", db_path=demo_db)
        assert not any(m["generic_name"] == "Aspirin" for m in demo_after)
        assert len(demo_after) == 5

        prod_after = list_patient_medications(real_uid, db_path=prod_db)
        assert len(prod_after) == 1
        assert prod_after[0]["generic_name"] == "Warfarin"

        # Verify WAL + synchronous=FULL is active
        conn = get_connection(prod_db)
        try:
            assert conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"
            assert conn.execute("PRAGMA synchronous;").fetchone()[0] == 2  # FULL
        finally:
            conn.close()


def test_patient_idor_protection_same_db(tmp_path: Path):
    app, _, _ = _make_dual_client(tmp_path)
    with TestClient(app) as client:
        tok_a = client.post(
            "/api/auth/register",
            json={"email": "a@example.sa", "password": "Password!123", "full_name": "Patient A", "role": "patient"},
        ).json()["access_token"]
        tok_b = client.post(
            "/api/auth/register",
            json={"email": "b@example.sa", "password": "Password!123", "full_name": "Patient B", "role": "patient"},
        ).json()["access_token"]

        med_a = client.post(
            "/api/patient/medications",
            json={"generic_name": "Hydralazine", "dosage": "25 mg tablet"},
            headers={"Authorization": f"Bearer {tok_a}"},
        ).json()["medication"]["id"]

        b_headers = {"Authorization": f"Bearer {tok_b}"}
        assert client.get(f"/api/patient/medications/{med_a}", headers=b_headers).status_code == 403
        assert (
            client.patch(
                f"/api/patient/medications/{med_a}/action",
                json={"action": "take"},
                headers=b_headers,
            ).status_code
            == 403
        )
        assert client.delete(f"/api/patient/medications/{med_a}", headers=b_headers).status_code == 403
