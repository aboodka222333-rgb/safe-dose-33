"""
Automated Test Suite â€” Safe-Dose 4.0 Priority 3:
Alert Fatigue Control Engine + Silent Pilot Shadow Mode + Zero-PII Audit Log (`alert_logs`)
-------------------------------------------------------------------------------------------
Covers:
1. Cross-Route Suppression suppresses/downgrades non-overlapping routes (e.g. Topical / Ophthalmic /
   Otic vs Oral / IV) while NEVER suppressing Tier-4 High-Alert Hard-Stops.
2. Shadow Mode (`shadow_mode_enabled=True`) runs full detection and logs every alert to `alert_logs`
   with `shadow_mode=1` while returning `{"cards": []}` from CDS Hooks (`safedose-lasa-check` & `safedose-lasa-sign`).
3. HIPAA / Saudi PDPL Zero-PII Compliance: verifies `alert_logs` WAL schema contains ONLY the 15
   approved non-PII columns and zero patient/MRN/DOB/National-ID strings leak into stored rows.
4. `GET /api/v3/analytics/alert-fatigue`, `POST /api/v3/cds/feedback`, `GET /api/v3/config/thresholds`,
   and `PUT /api/v3/config/thresholds` (`X-SafeDose-Admin-Key` verified against `SAFEDOSE_ADMIN_KEY`
   with HTTP 503 / 401 / 403 / 200 enforcement), plus full backward compatibility of existing endpoints.
5. Restores default `HospitalPolicyConfig` and `AlertLogger` paths on teardown so existing suites remain unaffected.
"""
from __future__ import annotations

import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.alert_fatigue_engine import (  # noqa: E402
    DEFAULT_POLICY_PATH,
    HospitalPolicyConfig,
    get_alert_fatigue_engine,
)
from app.core.alert_logger import (  # noqa: E402
    ALLOWED_ALERT_LOG_COLUMNS,
    DEFAULT_ALERT_LOGS_DB_PATH,
    get_alert_logger,
)
from app.main import app  # noqa: E402
from scripts.ingest_sfda_formulary import compute_gs1_gtin14  # noqa: E402

TEST_ADMIN_KEY = "safedose-v40-test-admin-key-rotate-only"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


@pytest.fixture(autouse=True)
def isolated_policy_and_alert_log_db(tmp_path: Path):
    """
    Bind `AlertLogger` to an isolated temporary SQLite WAL database per test and
    always restore `backend/data/hospital_policy.json` to factory defaults afterward.
    """
    engine = get_alert_fatigue_engine()
    logger = get_alert_logger()

    prior_policy_bytes = (
        DEFAULT_POLICY_PATH.read_bytes() if DEFAULT_POLICY_PATH.exists() else None
    )
    temp_alert_db = tmp_path / "test_alert_logs.db"

    engine.set_policy_path(DEFAULT_POLICY_PATH)
    engine.reset_policy()
    logger.set_db_path(temp_alert_db)

    try:
        yield temp_alert_db
    finally:
        logger.close_all_connections()
        logger.set_db_path(DEFAULT_ALERT_LOGS_DB_PATH)
        engine.set_policy_path(DEFAULT_POLICY_PATH)
        if prior_policy_bytes is not None:
            DEFAULT_POLICY_PATH.write_bytes(prior_policy_bytes)
            # Ensure default policy (shadow_mode_enabled=False) is active for subsequent suites
            if engine.get_policy() != HospitalPolicyConfig():
                engine.reset_policy()
        else:
            engine.reset_policy()


def _fetch_all_alert_logs(db_path: Path) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM alert_logs ORDER BY id ASC;").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _build_vinblastine_cds_payload(
    *,
    hook: str = "order-select",
    route: str = "Intravenous",
    include_synthetic_pii: bool = False,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "hook": hook,
        "hookInstance": str(uuid.uuid4()),
        "fhirServer": "https://fhir.epic.com/interconnect-fhir-oauth/api/FHIR/R4",
        "context": {
            "userId": "Practitioner/onc-401",
            "patientId": "PAT-MRN-99887766" if include_synthetic_pii else "patient-onc-1",
            "draftOrders": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-vinb-401",
                            "status": "draft",
                            "intent": "order",
                            "subject": {
                                "reference": "Patient/PAT-MRN-99887766",
                                "display": "Abdullah Al-TestPatient (MRN: 99887766, DOB: 1978-05-19, NID: 1045678912)",
                            }
                            if include_synthetic_pii
                            else {"reference": "Patient/patient-onc-1"},
                            "medicationCodeableConcept": {
                                "text": f"Vinblastine Sulfate 10 mg/10 mL {route} Solution",
                                "coding": [
                                    {
                                        "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                                        "code": "11198",
                                        "display": "Vinblastine",
                                    }
                                ],
                            },
                            "dosageInstruction": [
                                {
                                    "text": f"6 mg {route} once weekly",
                                    "route": {"text": route},
                                    "doseAndRate": [{"doseQuantity": {"value": 6, "unit": "mg"}}],
                                }
                            ],
                        }
                    }
                ],
            },
        },
    }
    if include_synthetic_pii:
        payload["prefetch"] = {
            "patient": {
                "resourceType": "Patient",
                "id": "PAT-MRN-99887766",
                "identifier": [
                    {"system": "http://hospital.sa/mrn", "value": "MRN-99887766"},
                    {"system": "http://moi.gov.sa/nid", "value": "1045678912"},
                ],
                "name": [{"family": "Al-TestPatient", "given": ["Abdullah", "Saleh"]}],
                "birthDate": "1978-05-19",
                "telecom": [
                    {"system": "phone", "value": "+966501234567"},
                    {"system": "email", "value": "abdullah.patient@example.sa"},
                ],
                "address": [{"text": "King Fahd Rd, Sakaka, Al-Jouf"}],
            }
        }
    return payload


def _build_hydralazine_cds_payload(hook: str = "order-sign") -> Dict[str, Any]:
    return {
        "hook": hook,
        "hookInstance": str(uuid.uuid4()),
        "context": {
            "userId": "Practitioner/md-202",
            "patientId": "patient-cardio-2",
            "draftOrders": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-hyd-202",
                            "status": "draft",
                            "intent": "order",
                            "medicationCodeableConcept": {
                                "text": "Hydralazine 25 MG Oral Tablet",
                            },
                            "dosageInstruction": [
                                {
                                    "text": "25 mg PO TID",
                                    "route": {"text": "Oral"},
                                }
                            ],
                        }
                    }
                ],
            },
        },
    }


def test_1_cross_route_suppression_and_tier4_hard_stop_invariance(
    client: TestClient,
    isolated_policy_and_alert_log_db: Path,
):
    """
    Verify Contextual Cross-Route Suppression suppresses/downgrades non-overlapping routes
    (Topical / Ophthalmic / Otic vs Oral / IV) while NEVER suppressing Tier-4 Hard-Stops.
    """
    engine = get_alert_fatigue_engine()
    default_policy = engine.get_policy()
    assert default_policy.suppress_cross_route is True
    assert default_policy.min_poca_threshold == 0.50
    assert default_policy.min_ml_risk_threshold == 0.45
    assert default_policy.shadow_mode_enabled is False

    # 1a. Topical vs Oral (standard non-Tier-4) -> SUPPRESSED (cross_route_mismatch)
    topical_vs_oral = engine.evaluate(
        drug_incoming="Clotrimazole 1% Topical Cream",
        drug_matched="Ketoconazole 200 mg Oral Tablet",
        ml_risk_score=0.78,
        poca_score=0.76,
        risk_tier="Tier-2",
        incoming_route="Topical",
        matched_route="Oral",
        incoming_form="Cream",
        matched_form="Tablet",
    )
    assert topical_vs_oral.risk_tier == "Tier-2"
    assert topical_vs_oral.action_taken == "SUPPRESSED"
    assert topical_vs_oral.suppression_reason == "cross_route_mismatch"
    assert topical_vs_oral.cds_indicator is None

    # 1b. Ophthalmic vs Oral (Tier-1 non-High-Alert) -> SUPPRESSED (cross_route_mismatch)
    ophthalmic_vs_oral = engine.evaluate(
        drug_incoming="Timolol 0.5% Ophthalmic Drops",
        drug_matched="Atenolol 50 mg Oral Tablet",
        ml_risk_score=0.81,
        poca_score=0.74,
        risk_tier="Tier-1",
        incoming_route="Ophthalmic",
        matched_route="Oral",
    )
    assert ophthalmic_vs_oral.risk_tier == "Tier-1"
    assert ophthalmic_vs_oral.action_taken == "SUPPRESSED"
    assert ophthalmic_vs_oral.suppression_reason == "cross_route_mismatch"

    # 1c. Systemic Oral vs Parenteral IV on Tier-1 confirmed pair -> downgraded INTERRUPTIVE -> PASSIVE
    tier1_iv_vs_oral = engine.evaluate(
        drug_incoming="Hydralazine 20 mg Injectable Solution",
        drug_matched="Hydroxyzine 25 mg Oral Tablet",
        ml_risk_score=0.84,
        poca_score=0.77,
        risk_tier="Tier-1",
        incoming_route="Intravenous",
        matched_route="Oral",
    )
    assert tier1_iv_vs_oral.risk_tier == "Tier-1"
    assert tier1_iv_vs_oral.action_taken == "PASSIVE"
    assert tier1_iv_vs_oral.cross_route_downgraded is True
    assert tier1_iv_vs_oral.cds_indicator == "info"

    # 1d. Threshold suppressions (below_ml_threshold & below_poca_threshold)
    below_ml = engine.evaluate(
        drug_incoming="Celebrex",
        drug_matched="Celexa",
        ml_risk_score=0.30,
        poca_score=0.70,
        risk_tier="Tier-2",
        incoming_route="Oral",
        matched_route="Oral",
    )
    assert below_ml.action_taken == "SUPPRESSED"
    assert below_ml.suppression_reason == "below_ml_threshold"

    below_poca = engine.evaluate(
        drug_incoming="Celebrex",
        drug_matched="Celexa",
        ml_risk_score=0.65,
        poca_score=0.40,
        risk_tier="Tier-2",
        incoming_route="Oral",
        matched_route="Oral",
    )
    assert below_poca.action_taken == "SUPPRESSED"
    assert below_poca.suppression_reason == "below_poca_threshold"

    # 1e. CRITICAL INVARIANT: Tier-4 High-Alert Hard-Stop is NEVER suppressed under ANY cross-route or threshold policy
    extreme_policy = HospitalPolicyConfig(
        min_poca_threshold=0.99,
        min_ml_risk_threshold=0.99,
        suppress_cross_route=True,
        shadow_mode_enabled=False,
    )
    tier4_cross_route = engine.evaluate(
        drug_incoming="Vinblastine",
        drug_matched="Vincristine",
        ml_risk_score=0.62,
        poca_score=0.72,
        risk_tier="Tier-4",
        incoming_route="Topical",
        matched_route="Intravenous",
        is_tier4_hard_stop=True,
        either_high_alert=True,
        policy=extreme_policy,
    )
    assert tier4_cross_route.risk_tier == "Tier-4"
    assert tier4_cross_route.action_taken == "HARD_STOP"
    assert tier4_cross_route.suppression_reason is None
    assert tier4_cross_route.cds_indicator == "critical"

    # 1f. End-to-end CDS Hooks HTTP verification of Cross-Route Suppression vs Tier-4 Hard-Stop
    cross_route_fhir_payload = {
        "hook": "order-select",
        "hookInstance": str(uuid.uuid4()),
        "context": {
            "userId": "Practitioner/derm-101",
            "patientId": "patient-derm-1",
            "draftOrders": {
                "resourceType": "Bundle",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-topical-1",
                            "status": "draft",
                            "intent": "order",
                            "medicationCodeableConcept": {"text": "Topidermzx 1% Topical Cream"},
                            "dosageInstruction": [
                                {"text": "Apply topically BID", "route": {"text": "Topical"}}
                            ],
                        }
                    }
                ],
            },
        },
        "prefetch": {
            "draftOrders": {
                "resourceType": "Bundle",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-oral-2",
                            "status": "active",
                            "intent": "order",
                            "medicationCodeableConcept": {"text": "Topidermzy 10 mg Oral Tablet"},
                            "dosageInstruction": [
                                {"text": "10 mg PO daily", "route": {"text": "Oral"}}
                            ],
                        }
                    }
                ],
            }
        },
    }

    resp_suppressed = client.post("/cds-services/safedose-lasa-check", json=cross_route_fhir_payload)
    assert resp_suppressed.status_code == 200
    assert resp_suppressed.json()["cards"] == []

    rows = _fetch_all_alert_logs(isolated_policy_and_alert_log_db)
    assert any(
        r["drug_incoming"] == "Topidermzx"
        and r["drug_matched"] == "Topidermzy"
        and r["action_taken"] == "SUPPRESSED"
        and r["suppression_reason"] == "cross_route_mismatch"
        for r in rows
    )

    # Even with Topical route text on a Tier-4 High-Alert medication, CDS Hooks MUST still emit critical Hard-Stop card
    vinb_cross_payload = _build_vinblastine_cds_payload(hook="order-select", route="Topical")
    resp_tier4 = client.post("/cds-services/safedose-lasa-check", json=vinb_cross_payload)
    assert resp_tier4.status_code == 200
    t4_cards = resp_tier4.json()["cards"]
    assert len(t4_cards) >= 1
    assert t4_cards[0]["indicator"] == "critical"


def test_2_shadow_mode_logs_full_alerts_and_returns_empty_cards(
    client: TestClient,
    isolated_policy_and_alert_log_db: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Verify Silent Pilot Shadow Mode (`shadow_mode_enabled=True`) runs full ML + guardrail
    detection and logs `shadow_mode=1` to `alert_logs`, while returning `{"cards": []}`
    on both `safedose-lasa-check` and `safedose-lasa-sign`.
    """
    monkeypatch.setenv("SAFEDOSE_ADMIN_KEY", TEST_ADMIN_KEY)

    put_resp = client.put(
        "/api/v3/config/thresholds",
        json={"shadow_mode_enabled": True},
        headers={"X-SafeDose-Admin-Key": TEST_ADMIN_KEY},
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["shadow_mode_enabled"] is True

    # 2a. Tier-4 Vinblastine on safedose-lasa-check (order-select) -> HTTP 200 with cards == []
    resp_check = client.post(
        "/cds-services/safedose-lasa-check",
        json=_build_vinblastine_cds_payload(hook="order-select"),
    )
    assert resp_check.status_code == 200
    assert resp_check.json() == {"cards": []}

    # 2b. Tier-1 Hydralazine on safedose-lasa-sign (order-sign) -> HTTP 200 with cards == []
    resp_sign = client.post(
        "/cds-services/safedose-lasa-sign",
        json=_build_hydralazine_cds_payload(hook="order-sign"),
    )
    assert resp_sign.status_code == 200
    assert resp_sign.json() == {"cards": []}

    # 2c. Inspect `alert_logs` SQLite WAL table: full detections logged with shadow_mode == 1
    rows = _fetch_all_alert_logs(isolated_policy_and_alert_log_db)
    assert len(rows) >= 2
    assert all(r["shadow_mode"] == 1 for r in rows)
    assert any(
        r["hook_name"] == "order-select"
        and r["drug_incoming"] == "Vinblastine"
        and r["risk_tier"] == "Tier-4"
        and r["action_taken"] == "HARD_STOP"
        and r["shadow_mode"] == 1
        for r in rows
    )
    assert any(
        r["hook_name"] == "order-sign"
        and r["drug_incoming"] == "Hydralazine"
        and r["risk_tier"] in ("Tier-1", "Tier-4")
        and r["action_taken"] in ("INTERRUPTIVE", "HARD_STOP")
        and r["shadow_mode"] == 1
        for r in rows
    )

    # 2d. Disable Shadow Mode -> CDS Hooks immediately resumes returning visible clinician cards with shadow_mode == 0
    off_resp = client.put(
        "/api/v3/config/thresholds",
        json={"shadow_mode_enabled": False},
        headers={"X-SafeDose-Admin-Key": TEST_ADMIN_KEY},
    )
    assert off_resp.status_code == 200
    assert off_resp.json()["shadow_mode_enabled"] is False

    live_resp = client.post(
        "/cds-services/safedose-lasa-check",
        json=_build_vinblastine_cds_payload(hook="order-select"),
    )
    assert live_resp.status_code == 200
    assert len(live_resp.json()["cards"]) >= 1
    assert live_resp.json()["cards"][0]["indicator"] == "critical"

    rows_after = _fetch_all_alert_logs(isolated_policy_and_alert_log_db)
    assert rows_after[-1]["shadow_mode"] == 0


def test_3_zero_pii_hipaa_and_saudi_pdpl_compliance(
    client: TestClient,
    isolated_policy_and_alert_log_db: Path,
):
    """
    Verify `alert_logs` SQLite WAL database contains ONLY the 15 approved non-PII columns
    and zero PHI/PII values even when FHIR requests contain full Patient/MRN/DOB/National-ID metadata.
    """
    # 3a. Verify SQLite WAL mode and exact 15 non-PII columns
    conn = sqlite3.connect(str(isolated_policy_and_alert_log_db))
    try:
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert journal_mode == "wal"

        col_info = conn.execute("PRAGMA table_info(alert_logs);").fetchall()
        actual_columns = tuple(str(c[1]) for c in col_info)
        assert actual_columns == ALLOWED_ALERT_LOG_COLUMNS
    finally:
        conn.close()

    # 3b. Direct logger rejection of forbidden PII dictionary keys
    logger = get_alert_logger()
    with pytest.raises(ValueError, match="Zero-PII"):
        logger.log_alerts_batch(
            [
                {
                    "source_channel": "cds_hooks",
                    "hook_name": "order-select",
                    "drug_incoming": "Vinblastine",
                    "drug_matched": "Vincristine",
                    "risk_tier": "Tier-4",
                    "ml_risk_score": 0.91,
                    "poca_score": 0.84,
                    "action_taken": "HARD_STOP",
                    "patient_id": "PAT-MRN-99887766",
                }
            ]
        )

    # 3c. Send FHIR request packed with synthetic PHI/PII (Name, MRN, DOB, Saudi National ID, Phone, Email, Address)
    pii_payload = _build_vinblastine_cds_payload(
        hook="order-select",
        route="Intravenous",
        include_synthetic_pii=True,
    )
    resp = client.post("/cds-services/safedose-lasa-check", json=pii_payload)
    assert resp.status_code == 200
    assert len(resp.json()["cards"]) >= 1

    # Also reject PII fields on POST /api/v3/cds/feedback
    bad_fb = client.post(
        "/api/v3/cds/feedback",
        json={
            "drug_incoming": "Vinblastine",
            "drug_matched": "Vincristine",
            "action": "accepted",
            "mrn": "MRN-99887766",
        },
    )
    assert bad_fb.status_code == 422

    rows = _fetch_all_alert_logs(isolated_policy_and_alert_log_db)
    assert len(rows) >= 1

    serialized_db_dump = repr(rows)
    forbidden_pii_markers = (
        "Abdullah",
        "Al-TestPatient",
        "99887766",
        "1978-05-19",
        "1045678912",
        "+966501234567",
        "abdullah.patient@example.sa",
        "Sakaka",
    )
    for marker in forbidden_pii_markers:
        assert marker not in serialized_db_dump, f"PII marker {marker!r} leaked into alert_logs!"


def test_4_admin_key_thresholds_feedback_analytics_and_backward_compatibility(
    client: TestClient,
    isolated_policy_and_alert_log_db: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Verify:
      - `GET /api/v3/config/thresholds` & `PUT /api/v3/config/thresholds` admin-key security (503, 401, 403, 200).
      - `POST /api/v3/cds/feedback` updates `alert_logs` by `log_id` and by `drug_incoming` + `drug_matched`.
      - `GET /api/v3/analytics/alert-fatigue` returns live CBAHI metrics with isolated Tier-1, Tier-2, Tier-4 counts.
      - Existing `/cds-services`, `/api/v3/check/barcode`, `/api/v3/sfda/search`, `/api/v3/ml-metrics`, `/api/lasa/stats` stay intact.
    """
    # 4a. GET /api/v3/config/thresholds returns defaults
    get_cfg = client.get("/api/v3/config/thresholds")
    assert get_cfg.status_code == 200
    assert get_cfg.json() == {
        "min_poca_threshold": 0.50,
        "min_ml_risk_threshold": 0.45,
        "suppress_cross_route": True,
        "shadow_mode_enabled": False,
    }

    # 4b. PUT /api/v3/config/thresholds -> 503 when SAFEDOSE_ADMIN_KEY is not configured
    monkeypatch.delenv("SAFEDOSE_ADMIN_KEY", raising=False)
    r_503 = client.put(
        "/api/v3/config/thresholds",
        json={"min_poca_threshold": 0.55},
        headers={"X-SafeDose-Admin-Key": "any-key"},
    )
    assert r_503.status_code == 503

    # 4c. Configure SAFEDOSE_ADMIN_KEY -> 401 when header missing, 403 when invalid, 200 when valid
    monkeypatch.setenv("SAFEDOSE_ADMIN_KEY", TEST_ADMIN_KEY)

    r_401 = client.put("/api/v3/config/thresholds", json={"min_poca_threshold": 0.55})
    assert r_401.status_code == 401

    r_403 = client.put(
        "/api/v3/config/thresholds",
        json={"min_poca_threshold": 0.55},
        headers={"X-SafeDose-Admin-Key": "wrong-admin-secret"},
    )
    assert r_403.status_code == 403

    r_200 = client.put(
        "/api/v3/config/thresholds",
        json={
            "min_poca_threshold": 0.52,
            "min_ml_risk_threshold": 0.48,
            "suppress_cross_route": True,
            "shadow_mode_enabled": False,
        },
        headers={"X-SafeDose-Admin-Key": TEST_ADMIN_KEY},
    )
    assert r_200.status_code == 200
    assert r_200.json() == {
        "min_poca_threshold": 0.52,
        "min_ml_risk_threshold": 0.48,
        "suppress_cross_route": True,
        "shadow_mode_enabled": False,
    }
    assert client.get("/api/v3/config/thresholds").json()["min_poca_threshold"] == 0.52

    # 4d. Generate Tier-4 (CDS Hooks Vinblastine), Tier-1 & Tier-2 (GS1 Barcode Losec scan + CDS Hooks Hydralazine)
    r_vin = client.post(
        "/cds-services/safedose-lasa-check",
        json=_build_vinblastine_cds_payload(hook="order-select"),
    )
    assert r_vin.status_code == 200

    r_hyd = client.post(
        "/cds-services/safedose-lasa-sign",
        json=_build_hydralazine_cds_payload(hook="order-sign"),
    )
    assert r_hyd.status_code == 200

    losec_gtin14 = compute_gs1_gtin14("0628108600001")
    r_bar = client.post("/api/v3/check/barcode", json={"gtin": losec_gtin14, "top_k": 5})
    assert r_bar.status_code == 200
    bar_json = r_bar.json()
    assert bar_json["scanned_drug"]["trade_name_en"] == "Losec"
    assert len(bar_json["lasa_matches"]) >= 1
    assert bar_json["lasa_matches"][0]["intervention_level"] in (
        "HARD_STOP",
        "INTERRUPTIVE",
        "PASSIVE",
        "SUPPRESSED",
    )

    rows = _fetch_all_alert_logs(isolated_policy_and_alert_log_db)
    assert len(rows) >= 3
    first_log_id = rows[0]["id"]

    # 4e. POST /api/v3/cds/feedback by log_id (`accepted`) and by drug_incoming + drug_matched (`overridden`)
    fb_by_id = client.post(
        "/api/v3/cds/feedback",
        json={"log_id": first_log_id, "action": "accepted"},
    )
    assert fb_by_id.status_code == 200
    assert fb_by_id.json()["feedback_action"] == "accepted"

    fb_by_pair = client.post(
        "/api/v3/cds/feedback",
        json={
            "drug_incoming": "Losec",
            "drug_matched": "Lasix",
            "action": "overridden",
            "override_reason": "indication-verified",
        },
    )
    assert fb_by_pair.status_code == 200
    assert fb_by_pair.json()["feedback_action"] == "overridden"
    assert fb_by_pair.json()["override_reason"] == "indication-verified"

    fb_missing = client.post(
        "/api/v3/cds/feedback",
        json={"log_id": 999999, "action": "accepted"},
    )
    assert fb_missing.status_code == 404

    # 4f. GET /api/v3/analytics/alert-fatigue returns complete CBAHI-ready metrics with isolated tiers
    analytics_resp = client.get("/api/v3/analytics/alert-fatigue")
    assert analytics_resp.status_code == 200
    metrics = analytics_resp.json()

    assert metrics["total_checks"] == len(rows)
    assert 0.0 <= metrics["interruptive_rate_pct"] <= 100.0
    assert 0.0 <= metrics["alert_fatigue_reduction_pct"] <= 100.0
    assert abs((metrics["interruptive_rate_pct"] + metrics["alert_fatigue_reduction_pct"]) - 100.0) <= 0.05

    tier_dist = metrics["tier_distribution"]
    assert set(tier_dist.keys()) == {"Tier-1", "Tier-2", "Tier-4"}
    assert tier_dist["Tier-1"] >= 1
    assert tier_dist["Tier-4"] >= 1
    assert sum(tier_dist.values()) == metrics["total_checks"]

    assert isinstance(metrics["top_10_pairs"], list) and len(metrics["top_10_pairs"]) >= 1
    assert len(metrics["top_10_pairs"]) <= 10
    assert metrics["override_reasons"].get("indication-verified", 0) >= 1
    assert metrics["avg_latency_ms"] >= 0.0
    assert metrics["shadow_mode_enabled"] is False

    # 4g. Confirm backward compatibility of existing endpoints
    assert client.get("/cds-services").status_code == 200
    assert client.get("/api/v3/sfda/search", params={"q": "Losec"}).status_code == 200
    assert client.get("/api/v3/ml-metrics").status_code == 200
    assert client.get("/api/lasa/stats").status_code == 200

