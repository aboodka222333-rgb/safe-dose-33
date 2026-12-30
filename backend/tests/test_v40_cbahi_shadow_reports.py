"""
Automated Pytest Suite — Safe-Dose 4.0 Priority 4:
CBAHI MM.62 Compliance Audit Engine (Excel + PDF) & Shadow Mode Executive Report
--------------------------------------------------------------------------------
Verifies:
  1. `POST /api/v3/cbahi/audit` works across uploaded CSV, uploaded XLSX, uploaded JSON,
     inline JSON body (`drugs`, `hospital_name`), and automatic built-in SFDA formulary
     (`sfda_formulary.db`) fallback, keeping `Tier-4 Hard-Stop`, `Tier-1 ISMP/FDA Confirmed`,
     and `Tier-2 POCA Computational` strictly isolated (zero Tier-1/Tier-2 conflation).
  2. `POST /api/v3/cbahi/report/excel` returns HTTP 200, valid `.xlsx` (`PK` magic bytes),
     `Content-Disposition` attachment header, and all 4 required styled non-empty tabs:
     `Executive Summary`, `LASA Master List (MM.62)`, `High-Alert & Tier-4`, and
     `P&T Committee Sign-Off`.
  3. `POST /api/v3/cbahi/report/pdf` and
     `GET /api/v3/shadow/report?days=14&hospital_name=Al-Jouf+Hospital&format=pdf`
     return HTTP 200, `application/pdf`, and valid PDF bytes starting with `%PDF-`.
  4. `GET /api/v3/shadow/report?days=14&format=json` filters by the `days` lookback window,
     returns expected telemetry metrics with isolated `tier_distribution`, and contains
     ZERO PII/PHI fields or values (HIPAA Safe Harbor & Saudi PDPL compliant).
  5. 100% backward compatibility of all existing Safe-Dose endpoints.
"""
from __future__ import annotations

import io
import json
import sqlite3
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import openpyxl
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
    DEFAULT_ALERT_LOGS_DB_PATH,
    FORBIDDEN_PII_KEYS,
    get_alert_logger,
)
from app.main import app  # noqa: E402
from scripts.ingest_sfda_formulary import compute_gs1_gtin14  # noqa: E402

REQUIRED_EXCEL_TABS = [
    "Executive Summary",
    "LASA Master List (MM.62)",
    "High-Alert & Tier-4",
    "P&T Committee Sign-Off",
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


@pytest.fixture(autouse=True)
def isolated_alert_log_and_policy(tmp_path: Path):
    """Isolate `AlertLogger` per test and restore factory policy & DB path on teardown."""
    engine = get_alert_fatigue_engine()
    logger = get_alert_logger()

    prior_policy_bytes = (
        DEFAULT_POLICY_PATH.read_bytes() if DEFAULT_POLICY_PATH.exists() else None
    )
    temp_alert_db = tmp_path / "test_v40_priority4_alerts.db"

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
            if engine.get_policy() != HospitalPolicyConfig():
                engine.reset_policy()
        else:
            engine.reset_policy()


def _pair_key(rec: Dict[str, Any]) -> Tuple[str, str]:
    a = str(rec.get("drug_a", "")).strip().lower()
    b = str(rec.get("drug_b", "")).strip().lower()
    return (a, b) if a < b else (b, a)


def _assert_strict_layer_isolation(audit: Dict[str, Any]) -> None:
    """Assert Tier-4, Tier-1, and Tier-2 are strictly isolated and never conflated."""
    assert audit["standard"] == "CBAHI MM.62"
    assert audit["tier1_vs_tier2_conflated"] is False
    assert "complements" in audit["cdss_attestation"].lower()
    assert "pharmacist" in audit["cdss_attestation"].lower()

    ri = audit["readiness_index"]
    layers = audit["isolated_layers"]

    t4_list = layers["tier4_hard_stop"]
    t1_list = layers["tier1_ismp_fda_confirmed"]
    t2_list = layers["tier2_poca_computational"]

    assert ri["tier1_vs_tier2_isolated"] is True
    assert ri["tier4_hard_stop_count"] == len(t4_list)
    assert ri["tier1_ismp_fda_confirmed_count"] == len(t1_list)
    assert ri["tier2_poca_computational_count"] == len(t2_list)
    assert ri["high_alert_count"] == len(audit["high_alert_medications"])
    assert (
        ri["tier4_hard_stop_count"]
        + ri["tier1_ismp_fda_confirmed_count"]
        + ri["tier2_poca_computational_count"]
        == ri["total_lasa_pairs_detected"]
        == len(audit["lasa_pairs"])
    )
    assert 0.0 < ri["coverage_pct"] <= 100.0

    set_t4: Set[Tuple[str, str]] = {_pair_key(p) for p in t4_list}
    set_t1: Set[Tuple[str, str]] = {_pair_key(p) for p in t1_list}
    set_t2: Set[Tuple[str, str]] = {_pair_key(p) for p in t2_list}

    assert set_t4.isdisjoint(set_t1), "Tier-4 and Tier-1 sets must be disjoint"
    assert set_t1.isdisjoint(set_t2), "Tier-1 and Tier-2 sets must NEVER be conflated"
    assert set_t4.isdisjoint(set_t2), "Tier-4 and Tier-2 sets must be disjoint"

    for p in audit["lasa_pairs"]:
        assert p["isolated_layer"] in (
            "Tier-4 Hard-Stop",
            "Tier-1 ISMP/FDA Confirmed",
            "Tier-2 POCA Computational",
        )
        assert p["risk_level"] in ("Tier-4 Hard-Stop", "High", "Moderate")
        assert p["tall_man_a"] and p["tall_man_b"]
        assert p["physical_shelf_separation"]
        assert p["auxiliary_warning_label"]


def _collect_all_keys(obj: Any, out: Set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k).lower())
            _collect_all_keys(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_all_keys(item, out)


def test_1_cbahi_audit_uploaded_csv_json_xlsx_and_default_sfda_fallback(client: TestClient):
    """
    Verify `POST /api/v3/cbahi/audit` works with:
      1) Default built-in SFDA formulary fallback (empty POST & hospital_name override)
      2) Uploaded CSV formulary via multipart/form-data
      3) Uploaded JSON formulary via multipart/form-data & inline JSON body
      4) Uploaded XLSX formulary via multipart/form-data
    while strictly isolating Tier-4 Hard-Stop, Tier-1 ISMP/FDA Confirmed, and Tier-2 POCA.
    """
    # 1a. Default SFDA fallback (no body / no file)
    sfda_resp = client.post("/api/v3/cbahi/audit")
    assert sfda_resp.status_code == 200
    sfda_audit = sfda_resp.json()
    assert sfda_audit["hospital_name"] == "Saudi Hospital Formulary"
    assert sfda_audit["formulary_source"] == "sfda_builtin_formulary"
    assert sfda_audit["readiness_index"]["total_drugs_screened"] >= 46
    assert sfda_audit["readiness_index"]["tier4_hard_stop_count"] >= 4
    assert sfda_audit["readiness_index"]["tier1_ismp_fda_confirmed_count"] >= 5
    assert sfda_audit["readiness_index"]["high_alert_count"] >= 8
    _assert_strict_layer_isolation(sfda_audit)

    # 1b. Uploaded CSV formulary containing Tier-4, Tier-1, and computational Tier-2 pairs
    csv_content = (
        "trade_name_en,scientific_name,strength,dosage_form,route\n"
        "Vinblastine,Vinblastine Sulfate,1 mg/mL,Solution for Injection,Intravenous\n"
        "Vincristine,Vincristine Sulfate,1 mg/mL,Solution for Injection,Intravenous\n"
        "Hydralazine,Hydralazine Hydrochloride,25 mg,Tablet,Oral\n"
        "Hydroxyzine,Hydroxyzine Hydrochloride,25 mg,Tablet,Oral\n"
        "Losec,Omeprazole,20 mg,Capsule,Oral\n"
        "Lasix,Furosemide,40 mg,Tablet,Oral\n"
        "Loraxime,Loraxime Sodium,500 mg,Tablet,Oral\n"
        "Lorazime,Lorazime Hydrochloride,500 mg,Tablet,Oral\n"
    ).encode("utf-8")

    csv_resp = client.post(
        "/api/v3/cbahi/audit",
        files={"file": ("aljouf_formulary.csv", csv_content, "text/csv")},
        data={"hospital_name": "King Abdulaziz Specialist Hospital - Sakaka"},
    )
    assert csv_resp.status_code == 200
    csv_audit = csv_resp.json()
    assert csv_audit["hospital_name"] == "King Abdulaziz Specialist Hospital - Sakaka"
    assert csv_audit["formulary_source"] == "uploaded_file"
    assert csv_audit["readiness_index"]["total_drugs_screened"] == 8
    assert csv_audit["readiness_index"]["tier4_hard_stop_count"] >= 1
    assert csv_audit["readiness_index"]["tier1_ismp_fda_confirmed_count"] >= 2
    assert csv_audit["readiness_index"]["tier2_poca_computational_count"] >= 1
    _assert_strict_layer_isolation(csv_audit)

    # Verify Vinblastine/Vincristine Official Tall-Man & Tier-4 Hard-Stop
    t4_pairs = csv_audit["isolated_layers"]["tier4_hard_stop"]
    assert any(
        "vinBLAStine" in p["tall_man_display"] and "vinCRIStine" in p["tall_man_display"]
        and p["risk_level"] == "Tier-4 Hard-Stop"
        and p["never_suppressed"] is True
        for p in t4_pairs
    )

    # 1c. Inline JSON body (`drugs`, `hospital_name`)
    json_body_resp = client.post(
        "/api/v3/cbahi/audit",
        json={
            "hospital_name": "Al-Qurayyat General Hospital",
            "drugs": [
                "Vinblastine",
                "Vincristine",
                "Celebrex",
                "Celexa",
                "Loraxime",
                "Lorazime",
            ],
        },
    )
    assert json_body_resp.status_code == 200
    jb_audit = json_body_resp.json()
    assert jb_audit["hospital_name"] == "Al-Qurayyat General Hospital"
    assert jb_audit["formulary_source"] == "json_payload"
    assert jb_audit["readiness_index"]["total_drugs_screened"] == 6
    assert jb_audit["readiness_index"]["tier4_hard_stop_count"] >= 1
    assert jb_audit["readiness_index"]["tier1_ismp_fda_confirmed_count"] >= 1
    assert jb_audit["readiness_index"]["tier2_poca_computational_count"] >= 1
    _assert_strict_layer_isolation(jb_audit)

    # 1d. Uploaded JSON file via multipart form
    uploaded_json_bytes = json.dumps(
        {
            "hospital_name": "Dumat Al-Jandal General Hospital",
            "drugs": ["Humalog", "Humulin", "Lamisil", "Lamictal", "Loraxime", "Lorazime"],
        }
    ).encode("utf-8")
    up_json_resp = client.post(
        "/api/v3/cbahi/audit",
        files={"file": ("formulary.json", uploaded_json_bytes, "application/json")},
    )
    assert up_json_resp.status_code == 200
    assert up_json_resp.json()["hospital_name"] == "Dumat Al-Jandal General Hospital"
    _assert_strict_layer_isolation(up_json_resp.json())

    # 1e. Uploaded Excel (.xlsx) file via multipart form (closing BytesIO & Workbook cleanly)
    xlsx_buf = io.BytesIO()
    wb_in = openpyxl.Workbook()
    try:
        ws_in = wb_in.active
        ws_in.append(["trade_name_en", "scientific_name", "strength", "route"])
        ws_in.append(["Morphine", "Morphine Sulfate", "10 mg/mL", "Intravenous"])
        ws_in.append(["Hydromorphone", "Hydromorphone HCl", "2 mg/mL", "Intravenous"])
        ws_in.append(["Zyrtec", "Cetirizine", "10 mg", "Oral"])
        ws_in.append(["Zantac", "Ranitidine", "150 mg", "Oral"])
        wb_in.save(xlsx_buf)
        xlsx_input_bytes = xlsx_buf.getvalue()
    finally:
        wb_in.close()
        xlsx_buf.close()

    up_xlsx_resp = client.post(
        "/api/v3/cbahi/audit",
        files={
            "file": (
                "formulary.xlsx",
                xlsx_input_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
        data={"hospital_name": "Riyadh Tertiary Medical City"},
    )
    assert up_xlsx_resp.status_code == 200
    xlsx_audit = up_xlsx_resp.json()
    assert xlsx_audit["hospital_name"] == "Riyadh Tertiary Medical City"
    assert xlsx_audit["readiness_index"]["total_drugs_screened"] == 4
    assert xlsx_audit["readiness_index"]["tier4_hard_stop_count"] >= 1
    assert xlsx_audit["readiness_index"]["tier1_ismp_fda_confirmed_count"] >= 1
    _assert_strict_layer_isolation(xlsx_audit)


def test_2_cbahi_excel_export_has_pk_magic_bytes_and_4_non_empty_styled_tabs(client: TestClient):
    """
    Verify `POST /api/v3/cbahi/report/excel` returns HTTP 200, valid `.xlsx` (`PK` magic bytes),
    attachment header, and EXACTLY the 4 required non-empty worksheets via `openpyxl`.
    """
    resp = client.post(
        "/api/v3/cbahi/report/excel",
        json={
            "hospital_name": "Al-Jouf Regional Specialist Hospital",
            "drugs": [
                "Vinblastine",
                "Vincristine",
                "Hydralazine",
                "Hydroxyzine",
                "Losec",
                "Lasix",
                "Loraxime",
                "Lorazime",
            ],
        },
    )
    assert resp.status_code == 200
    assert (
        resp.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert 'filename="SafeDose_CBAHI_MM62_Report.xlsx"' in resp.headers.get(
        "content-disposition", ""
    )

    xlsx_bytes = resp.content
    assert xlsx_bytes[:2] == b"PK", "Excel output must start with ZIP/XLSX 'PK' magic bytes"
    assert len(xlsx_bytes) > 4000

    buf = io.BytesIO(xlsx_bytes)
    wb = None
    try:
        wb = openpyxl.load_workbook(buf, read_only=False, data_only=True)
        assert wb.sheetnames == REQUIRED_EXCEL_TABS

        for tab_name in REQUIRED_EXCEL_TABS:
            ws = wb[tab_name]
            non_empty_rows = 0
            sheet_text_blob = []
            for row in ws.iter_rows(values_only=True):
                vals = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if vals:
                    non_empty_rows += 1
                    sheet_text_blob.extend(vals)
            assert non_empty_rows >= 3, f"Tab {tab_name!r} must be populated and non-empty"

        exec_text = " ".join(
            str(c)
            for row in wb["Executive Summary"].iter_rows(values_only=True)
            for c in row
            if c is not None
        )
        assert "Al-Jouf Regional Specialist Hospital" in exec_text
        assert "Tier-1" in exec_text and "Tier-2" in exec_text and "Tier-4" in exec_text

        master_text = " ".join(
            str(c)
            for row in wb["LASA Master List (MM.62)"].iter_rows(values_only=True)
            for c in row
            if c is not None
        )
        assert "vinBLAStine" in master_text and "vinCRIStine" in master_text
        assert "hydrALAZINE" in master_text and "hydrOXYzine" in master_text

        signoff_text = " ".join(
            str(c)
            for row in wb["P&T Committee Sign-Off"].iter_rows(values_only=True)
            for c in row
            if c is not None
        )
        assert "Pharmacy Director" in signoff_text
        assert "Quality / Patient Safety Director" in signoff_text
    finally:
        if wb is not None:
            wb.close()
        buf.close()

    # Also verify default SFDA fallback Excel generation
    sfda_excel_resp = client.post("/api/v3/cbahi/report/excel")
    assert sfda_excel_resp.status_code == 200
    assert sfda_excel_resp.content[:2] == b"PK"


def test_3_cbahi_pdf_and_shadow_pdf_exports_return_valid_pdf_bytes(
    client: TestClient,
    isolated_alert_log_and_policy: Path,
):
    """
    Verify both `POST /api/v3/cbahi/report/pdf` and
    `GET /api/v3/shadow/report?days=14&hospital_name=Al-Jouf+Hospital&format=pdf`
    return HTTP 200, `application/pdf`, and valid PDF bytes starting with `%PDF-`.
    """
    # 3a. CBAHI MM.62 PDF (default SFDA formulary & uploaded CSV)
    cbahi_pdf_resp = client.post(
        "/api/v3/cbahi/report/pdf",
        json={"hospital_name": "Al-Jouf Hospital"},
    )
    assert cbahi_pdf_resp.status_code == 200
    assert cbahi_pdf_resp.headers["content-type"].startswith("application/pdf")
    assert 'filename="SafeDose_CBAHI_MM62_Report.pdf"' in cbahi_pdf_resp.headers.get(
        "content-disposition", ""
    )
    assert cbahi_pdf_resp.content.startswith(b"%PDF-")
    assert b"%%EOF" in cbahi_pdf_resp.content[-128:]
    assert len(cbahi_pdf_resp.content) > 1500

    # 3b. Seed Zero-PII alert logs and request Shadow Mode Executive PDF
    logger = get_alert_logger()
    logger.log_alerts_batch(
        [
            {
                "source_channel": "cds_hooks",
                "hook_name": "order-select",
                "drug_incoming": "Vinblastine",
                "drug_matched": "Vincristine",
                "risk_tier": "Tier-4",
                "ml_risk_score": 0.94,
                "poca_score": 0.86,
                "action_taken": "HARD_STOP",
                "shadow_mode": 1,
                "latency_ms": 2.4,
            },
            {
                "source_channel": "cds_hooks",
                "hook_name": "order-sign",
                "drug_incoming": "Hydralazine",
                "drug_matched": "Hydroxyzine",
                "risk_tier": "Tier-1",
                "ml_risk_score": 0.88,
                "poca_score": 0.79,
                "action_taken": "INTERRUPTIVE",
                "shadow_mode": 1,
                "latency_ms": 1.9,
            },
            {
                "source_channel": "barcode",
                "hook_name": "barcode-check",
                "drug_incoming": "Clotrimazole Cream",
                "drug_matched": "Ketoconazole Tablet",
                "risk_tier": "Tier-2",
                "ml_risk_score": 0.62,
                "poca_score": 0.65,
                "action_taken": "SUPPRESSED",
                "suppression_reason": "cross_route_mismatch",
                "shadow_mode": 1,
                "latency_ms": 2.1,
            },
        ]
    )

    shadow_pdf_resp = client.get(
        "/api/v3/shadow/report",
        params={"days": 14, "hospital_name": "Al-Jouf Hospital", "format": "pdf"},
    )
    assert shadow_pdf_resp.status_code == 200
    assert shadow_pdf_resp.headers["content-type"].startswith("application/pdf")
    assert shadow_pdf_resp.content.startswith(b"%PDF-")
    assert b"%%EOF" in shadow_pdf_resp.content[-128:]
    assert len(shadow_pdf_resp.content) > 1500


def test_4_shadow_report_json_lookback_metrics_zero_pii_and_backward_compatibility(
    client: TestClient,
    isolated_alert_log_and_policy: Path,
):
    """
    Verify `GET /api/v3/shadow/report?days=14&format=json`:
      - Filters `alert_logs` accurately to the last `days` UTC days.
      - Returns `total_screened_orders`, `detected_collisions`, strictly isolated
        `tier_distribution` (`Tier-4` / `Tier-1` / `Tier-2`), `alert_fatigue_reduction_pct`,
        `interruptive_rate_pct`, `top_10_pairs`, `avg_latency_ms`, and `privacy_attestation`.
      - Contains ZERO PII/PHI keys or values even after FHIR CDS Hooks calls carrying
        synthetic Patient Name, MRN, DOB, Saudi National ID, Phone, Email, and Address.
      - Keeps all existing endpoints 100% backward-compatible.
    """
    # 4a. Send CDS Hooks request containing synthetic PHI/PII + run barcode check
    fhir_with_pii = {
        "hook": "order-select",
        "hookInstance": str(uuid.uuid4()),
        "context": {
            "userId": "Practitioner/onc-77",
            "patientId": "PAT-MRN-77665544",
            "draftOrders": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "medreq-vinb-77",
                            "status": "draft",
                            "intent": "order",
                            "subject": {
                                "reference": "Patient/PAT-MRN-77665544",
                                "display": "Fahad Al-SyntheticPatient (MRN: 77665544, DOB: 1982-11-23, NID: 1098765432)",
                            },
                            "medicationCodeableConcept": {
                                "text": "Vinblastine Sulfate 1 mg/mL Intravenous Solution",
                            },
                            "dosageInstruction": [
                                {"text": "6 mg IV weekly", "route": {"text": "Intravenous"}}
                            ],
                        }
                    }
                ],
            },
        },
        "prefetch": {
            "patient": {
                "resourceType": "Patient",
                "id": "PAT-MRN-77665544",
                "name": [{"family": "Al-SyntheticPatient", "given": ["Fahad"]}],
                "birthDate": "1982-11-23",
                "telecom": [
                    {"system": "phone", "value": "+966559998877"},
                    {"system": "email", "value": "fahad.synthetic@example.sa"},
                ],
                "address": [{"text": "King Saud Rd, Sakaka, Al-Jouf"}],
            }
        },
    }
    cds_resp = client.post("/cds-services/safedose-lasa-check", json=fhir_with_pii)
    assert cds_resp.status_code == 200

    losec_gtin14 = compute_gs1_gtin14("0628108600001")
    bar_resp = client.post("/api/v3/check/barcode", json={"gtin": losec_gtin14, "top_k": 5})
    assert bar_resp.status_code == 200

    # Insert an out-of-window historical row (35 days old) directly to verify `days=14` lookback filtering
    old_ts = (datetime.now(timezone.utc) - timedelta(days=35)).isoformat()
    conn = sqlite3.connect(str(isolated_alert_log_and_policy))
    try:
        conn.execute(
            """
            INSERT INTO alert_logs (
                timestamp_utc, source_channel, hook_name, drug_incoming, drug_matched,
                risk_tier, ml_risk_score, poca_score, action_taken, suppression_reason,
                shadow_mode, override_reason, feedback_action, latency_ms
            ) VALUES (?, 'api', 'historical-check', 'Celebrex', 'Celexa', 'Tier-1', 0.85, 0.78, 'INTERRUPTIVE', NULL, 1, NULL, NULL, 1.5);
            """,
            (old_ts,),
        )
        conn.commit()
    finally:
        conn.close()

    # 4b. Query 14-day lookback report vs 60-day lookback report
    rep_14_resp = client.get(
        "/api/v3/shadow/report",
        params={"days": 14, "hospital_name": "Al-Jouf Silent Pilot", "format": "json"},
    )
    assert rep_14_resp.status_code == 200
    rep_14 = rep_14_resp.json()

    rep_60_resp = client.get(
        "/api/v3/shadow/report",
        params={"days": 60, "hospital_name": "Al-Jouf Silent Pilot", "format": "json"},
    )
    assert rep_60_resp.status_code == 200
    rep_60 = rep_60_resp.json()

    assert rep_60["total_screened_orders"] == rep_14["total_screened_orders"] + 1

    # 4c. Validate required metrics & strict Tier-4 / Tier-1 / Tier-2 isolation
    assert rep_14["hospital_name"] == "Al-Jouf Silent Pilot"
    assert rep_14["total_screened_orders"] >= 2
    assert rep_14["detected_collisions"] == rep_14["total_screened_orders"]
    assert set(rep_14["tier_distribution"].keys()) == {"Tier-4", "Tier-1", "Tier-2"}
    assert rep_14["tier_distribution"]["Tier-4"] >= 1
    assert rep_14["tier_distribution"]["Tier-1"] >= 1
    assert sum(rep_14["tier_distribution"].values()) == rep_14["total_screened_orders"]

    assert 0.0 <= rep_14["alert_fatigue_reduction_pct"] <= 100.0
    assert 0.0 <= rep_14["interruptive_rate_pct"] <= 100.0
    assert abs(
        (rep_14["alert_fatigue_reduction_pct"] + rep_14["interruptive_rate_pct"]) - 100.0
    ) <= 0.05
    assert isinstance(rep_14["top_10_pairs"], list) and len(rep_14["top_10_pairs"]) >= 1
    assert len(rep_14["top_10_pairs"]) <= 10
    assert rep_14["avg_latency_ms"] >= 0.0

    priv = rep_14["privacy_attestation"]
    assert priv["zero_pii_verified"] is True
    assert priv["hipaa_safe_harbor_compliant"] is True
    assert priv["saudi_pdpl_compliant"] is True

    # 4d. Zero-PII / Zero-PHI key and value verification
    all_json_keys: Set[str] = set()
    _collect_all_keys(rep_14, all_json_keys)
    assert FORBIDDEN_PII_KEYS.isdisjoint(all_json_keys), (
        f"Forbidden PII keys detected in shadow report response: {FORBIDDEN_PII_KEYS & all_json_keys}"
    )

    serialized = json.dumps(rep_14)
    for forbidden_val in (
        "Fahad",
        "Al-SyntheticPatient",
        "77665544",
        "1982-11-23",
        "1098765432",
        "+966559998877",
        "fahad.synthetic@example.sa",
    ):
        assert forbidden_val not in serialized, f"PII value {forbidden_val!r} leaked into shadow report!"

    # Invalid format query parameter returns HTTP 422
    assert client.get("/api/v3/shadow/report", params={"format": "html"}).status_code == 422

    # 4e. Verify 100% backward compatibility of all locked Safe-Dose endpoints
    assert client.get("/cds-services").status_code == 200
    assert client.get("/api/v3/sfda/search", params={"q": "Losec"}).status_code == 200
    assert client.get("/api/v3/ml-metrics").status_code == 200
    assert client.get("/api/v3/analytics/alert-fatigue").status_code == 200
    assert client.get("/api/v3/config/thresholds").status_code == 200
    assert (
        client.post(
            "/api/v3/cds/feedback",
            json={
                "drug_incoming": "Vinblastine",
                "drug_matched": "Vincristine",
                "action": "accepted",
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v3/audit/cbahi-mm62",
            json={"drugs": ["Vinblastine", "Vincristine", "Hydralazine", "Hydroxyzine"]},
        ).status_code
        == 200
    )
    assert client.get("/api/lasa/stats").status_code == 200
    assert client.get("/api/lasa/pairs", params={"limit": 5}).status_code == 200
