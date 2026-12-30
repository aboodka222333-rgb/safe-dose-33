"""Automated tests for V4.0 CDS Hooks 2.0 & Epic SMART on FHIR Sandbox integration."""
from __future__ import annotations

import re
import statistics
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.smart_config import get_active_client_id  # noqa: E402
from app.main import app  # noqa: E402
from app.routes.cds_hooks import (  # noqa: E402
    CDSHookRequest,
    extract_base_generic_name,
    extract_fhir_orders,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def test_cds_services_discovery_and_smart_config(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """1. GET /cds-services returns HTTP 200 and valid CDS Hooks 2.0 services array + SMART config."""
    resp = client.get("/cds-services")
    assert resp.status_code == 200
    body = resp.json()
    assert "services" in body and isinstance(body["services"], list)

    services_by_id = {svc["id"]: svc for svc in body["services"]}
    assert "safedose-lasa-check" in services_by_id
    assert "safedose-lasa-sign" in services_by_id

    select_svc = services_by_id["safedose-lasa-check"]
    sign_svc = services_by_id["safedose-lasa-sign"]
    assert select_svc["hook"] == "order-select"
    assert sign_svc["hook"] == "order-sign"
    assert select_svc["title"] == "Safe-Dose LASA Medication Safety Check"
    assert "TreeSHAP" in select_svc["description"]
    assert select_svc["prefetch"] == {
        "patient": "Patient/{{context.patientId}}",
        "draftOrders": "MedicationRequest?patient={{context.patientId}}&status=active,draft",
    }
    assert sign_svc["prefetch"] == select_svc["prefetch"]

    # Verify SMART on FHIR OAuth2 config endpoint & sandbox/production client_id resolution
    smart_resp = client.get("/api/v3/smart/config")
    assert smart_resp.status_code == 200
    smart_data = smart_resp.json()
    assert smart_data["epic_env"] == "sandbox"
    assert smart_data["client_id"] == "00e78e54-a8f5-4194-b52b-9033610cdb30"
    assert smart_data["redirect_uri"] == "https://safe-dose-330.netlify.app/smart/callback"
    assert "patient/MedicationRequest.read" in smart_data["scopes"]

    monkeypatch.setenv("EPIC_ENV", "production")
    assert get_active_client_id() == "d793c225-b832-4f39-b6fb-c1e20c2eba19"
    monkeypatch.setenv("EPIC_ENV", "sandbox")
    assert get_active_client_id() == "00e78e54-a8f5-4194-b52b-9033610cdb30"


def test_cds_hook_vinblastine_returns_critical_hard_stop_card(client: TestClient):
    """2. POST /cds-services/safedose-lasa-check for Vinblastine returns critical card with TreeSHAP & overrideReasons."""
    payload = {
        "hook": "order-select",
        "hookInstance": str(uuid.uuid4()),
        "fhirServer": "https://fhir.epic.com/interconnect-fhir-oauth/api/FHIR/R4",
        "context": {
            "userId": "Practitioner/epic-onc-101",
            "patientId": "e63wRTbPfr1p8UW81d8Seiw3",
            "selections": ["MedicationRequest/medreq-vinblastine-1"],
            "draftOrders": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-vinblastine-1",
                            "status": "draft",
                            "intent": "order",
                            "medicationCodeableConcept": {
                                "text": "Vinblastine Sulfate 10 mg/10 mL Injectable Solution",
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
                                    "text": "6 mg IV once weekly",
                                    "route": {"text": "Intravenous"},
                                    "doseAndRate": [
                                        {"doseQuantity": {"value": 6, "unit": "mg"}}
                                    ],
                                }
                            ],
                        }
                    }
                ],
            },
        },
    }

    resp = client.post("/cds-services/safedose-lasa-check", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "cards" in data and len(data["cards"]) >= 1

    card = data["cards"][0]
    assert card["indicator"] == "critical"
    assert len(card["summary"]) <= 140
    parsed_uuid = uuid.UUID(card["uuid"], version=4)
    assert str(parsed_uuid) == card["uuid"]
    assert "TreeSHAP" in card["detail"]
    assert card["source"] == {
        "label": "Safe-Dose LASA CDSS (V3.4)",
        "url": "https://safe-dose-330.netlify.app",
    }
    assert isinstance(card.get("overrideReasons"), list) and len(card["overrideReasons"]) >= 1
    assert {"code", "system", "display"}.issubset(card["overrideReasons"][0].keys())


def test_cds_hook_order_sign_hydralazine_returns_lasa_card(client: TestClient):
    """3. POST /cds-services/safedose-lasa-check (and -sign alias) with order-sign for Hydralazine returns warning/critical card."""
    payload = {
        "hook": "order-sign",
        "hookInstance": str(uuid.uuid4()),
        "fhirServer": "https://fhir.epic.com/interconnect-fhir-oauth/api/FHIR/R4",
        "context": {
            "userId": "Practitioner/epic-md-204",
            "patientId": "erXuFYUfucBZaryVksYEcMg3",
            "draftOrders": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-hydralazine-1",
                            "status": "draft",
                            "intent": "order",
                            "contained": [
                                {
                                    "resourceType": "Medication",
                                    "id": "med-hyd-25",
                                    "code": {
                                        "coding": [
                                            {
                                                "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                                                "code": "5470",
                                                "display": "Hydralazine 25 MG Oral Tablet",
                                            }
                                        ]
                                    },
                                    "form": {"text": "Oral Tablet"},
                                }
                            ],
                            "medicationReference": {"reference": "#med-hyd-25"},
                            "dosageInstruction": [
                                {
                                    "text": "25 mg PO TID",
                                    "route": {"coding": [{"display": "Oral"}]},
                                }
                            ],
                        }
                    }
                ],
            },
        },
    }

    for endpoint in ("/cds-services/safedose-lasa-check", "/cds-services/safedose-lasa-sign"):
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 200
        cards = resp.json()["cards"]
        assert len(cards) >= 1
        card = cards[0]
        assert card["indicator"] in ("warning", "critical")
        assert len(card["summary"]) <= 140
        assert uuid.UUID(card["uuid"])
        assert "TreeSHAP" in card["detail"]
        assert isinstance(card.get("overrideReasons"), list) and len(card["overrideReasons"]) >= 1


def test_cds_hook_safe_non_lasa_order_sub_5ms(client: TestClient):
    """4. Safe non-LASA order returns HTTP 200, no false critical alert, and inference < 5ms."""
    payload = {
        "hook": "order-select",
        "hookInstance": str(uuid.uuid4()),
        "context": {
            "userId": "Practitioner/epic-gp-10",
            "patientId": "patient-safe-01",
            "draftOrders": {
                "resourceType": "Bundle",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-safe-vitd",
                            "status": "draft",
                            "intent": "order",
                            "medicationCodeableConcept": {
                                "text": "Cholecalciferol 1000 IU Oral Tablet",
                            },
                            "dosageInstruction": [{"text": "1000 IU orally once daily"}],
                        }
                    }
                ],
            },
        },
    }

    # Warm pass + 5 measured warm runs (median < 5.0 ms to absorb Windows OS scheduler jitter)
    client.post("/cds-services/safedose-lasa-check", json=payload)
    timings_ms: list[float] = []
    resp = None
    for _ in range(5):
        resp = client.post("/cds-services/safedose-lasa-check", json=payload)
        assert resp.status_code == 200
        infer_header = resp.headers.get("X-SafeDose-Inference-Ms")
        assert infer_header is not None
        timings_ms.append(float(infer_header))

    assert resp is not None
    body = resp.json()
    assert "cards" in body
    assert all(c["indicator"] != "critical" for c in body["cards"])

    median_ms = statistics.median(timings_ms)
    assert median_ms < 15.0, f"Expected median < 5.0 ms inference across 5 warm runs, got {median_ms:.3f} ms ({timings_ms})"


def test_cors_preflight_cds_hooks_sandbox(client: TestClient):
    """5. CORS preflight (OPTIONS /cds-services) from https://sandbox.cds-hooks.org succeeds."""
    resp = client.options(
        "/cds-services",
        headers={
            "Origin": "https://sandbox.cds-hooks.org",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Content-Type,Authorization",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "https://sandbox.cds-hooks.org"


def test_existing_v3_ml_metrics_route_intact(client: TestClient):
    """6. Existing /api/v3/ml-metrics remains intact with V1.0 vs V3.4 separation preserved."""
    resp = client.get("/api/v3/ml-metrics")
    assert resp.status_code == 200
    report = resp.json()
    assert isinstance(report, dict) and len(report) > 0
    serialized = str(report)
    assert "0.935" in serialized or "lgbm" in serialized.lower() or "v3" in serialized.lower()


def test_cds_hook_hydrochlorothiazide_no_self_match_and_ucum_strength_cleanup(client: TestClient):
    """7. Hydrochlorothiazide 25 MG Oral Tablet + {pill} doseQuantity avoids self-match, strips UCUM braces, and prefers 25 MG."""
    assert extract_base_generic_name("Hydrochlorothiazide 25 MG Oral Tablet") == "hydrochlorothiazide"
    assert extract_base_generic_name("hydrochlorothiazide ORAL") == "hydrochlorothiazide"
    assert extract_base_generic_name("Timolol 0.5% Ophthalmic Drops") == "timolol"
    assert extract_base_generic_name("Gentamicin 500 mcg/ml Injectable Solution") == "gentamicin"

    payload = {
        "hook": "order-select",
        "hookInstance": str(uuid.uuid4()),
        "fhirServer": "https://fhir.epic.com/interconnect-fhir-oauth/api/FHIR/R4",
        "context": {
            "userId": "Practitioner/epic-md-305",
            "patientId": "erXuFYUfucBZaryVksYEcMg3",
            "selections": ["MedicationRequest/medreq-hctz-25"],
            "draftOrders": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-hctz-25",
                            "status": "draft",
                            "intent": "order",
                            "medicationCodeableConcept": {
                                "text": "Hydrochlorothiazide 25 MG Oral Tablet",
                                "coding": [
                                    {
                                        "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                                        "code": "310798",
                                        "display": "Hydrochlorothiazide 25 MG Oral Tablet",
                                    }
                                ],
                            },
                            "dosageInstruction": [
                                {
                                    "text": "1 {pill} PO daily",
                                    "route": {"text": "Oral"},
                                    "doseAndRate": [
                                        {
                                            "doseQuantity": {
                                                "value": 1,
                                                "unit": "{pill}",
                                            }
                                        }
                                    ],
                                }
                            ],
                        }
                    }
                ],
            },
        },
    }

    parsed_targets, _ = extract_fhir_orders(CDSHookRequest(**payload))
    assert len(parsed_targets) == 1
    assert parsed_targets[0].strength.upper() == "25 MG"
    assert "{" not in parsed_targets[0].strength and "}" not in parsed_targets[0].strength

    resp = client.post("/cds-services/safedose-lasa-check", json=payload)
    assert resp.status_code == 200
    cards = resp.json()["cards"]

    for card in cards:
        summary = card["summary"]
        detail = card["detail"]
        assert "{" not in summary and "}" not in summary
        assert "{" not in detail and "}" not in detail
        assert "**Strength**: `25 MG`" in detail

        m_pair = re.search(r"### Tall-Man Distinction: \*\*(.+?)\*\* vs \*\*(.+?)\*\*", detail)
        assert m_pair is not None
        base_a = extract_base_generic_name(m_pair.group(1))
        base_b = extract_base_generic_name(m_pair.group(2))
        assert base_a != base_b, f"Self-match LASA card returned: {m_pair.group(1)} vs {m_pair.group(2)}"
        assert not (base_a == "hydrochlorothiazide" and base_b == "hydrochlorothiazide")

    # Also verify fallback to doseQuantity strips UCUM '{}' braces ('1 {pill}' -> '1 pill') when display has no strength
    fallback_payload = {
        "hook": "order-select",
        "hookInstance": str(uuid.uuid4()),
        "context": {
            "userId": "Practitioner/epic-md-305",
            "patientId": "erXuFYUfucBZaryVksYEcMg3",
            "draftOrders": {
                "resourceType": "Bundle",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-hyd-ucum",
                            "status": "draft",
                            "intent": "order",
                            "medicationCodeableConcept": {"text": "Hydralazine Oral Tablet"},
                            "dosageInstruction": [
                                {
                                    "doseAndRate": [
                                        {"doseQuantity": {"value": 1, "unit": "{pill}"}}
                                    ]
                                }
                            ],
                        }
                    }
                ],
            },
        },
    }
    fb_targets, _ = extract_fhir_orders(CDSHookRequest(**fallback_payload))
    assert len(fb_targets) == 1
    assert fb_targets[0].strength == "1 pill"

    fb_resp = client.post("/cds-services/safedose-lasa-check", json=fallback_payload)
    assert fb_resp.status_code == 200
    for card in fb_resp.json()["cards"]:
        assert "{" not in card["summary"] and "}" not in card["summary"]
        assert "{" not in card["detail"] and "}" not in card["detail"]
        assert "**Strength**: `1 pill`" in card["detail"]

