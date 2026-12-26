"""Milestone 2 tests: Zero-Retention Vision, GS1 ECC 200 DataMatrix, Verbal ASR + WHO Read-Back, FHIR CDS Hooks."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import PROJECT_ROOT
from app.services.cds_hooks import build_sample_fhir_bundle
from app.services.gs1_parser import parse_gs1_datamatrix


def _snapshot_files(root: Path) -> set[tuple[str, int]]:
    snap: set[tuple[str, int]] = set()
    if not root.exists():
        return snap
    for p in root.rglob("*"):
        if p.is_file():
            try:
                snap.add((str(p), p.stat().st_size))
            except OSError:
                pass
    return snap


def test_zero_retention_visual_inspect_leaves_zero_disk_files(client: TestClient):
    img = Image.new("RGB", (240, 180), color=(220, 38, 38))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    buf.close()
    img.close()

    temp_root = Path(tempfile.gettempdir())
    # Track image-like files across project and temp directories before/after
    before_project = {p for p in _snapshot_files(PROJECT_ROOT) if p[0].lower().endswith((".png", ".jpg", ".jpeg", ".webp"))}
    before_temp = {p for p in temp_root.glob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")}

    resp = client.post(
        "/api/v1/multimodal/visual/inspect",
        files={"file": ("vial_test_zero_ret.png", png_bytes, "image/png")},
        data={"expected_drug": "Vincristine", "observed_label_text": "Vinblastine"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["zero_retention_verified"] is True
    assert body["storage_mode"] == "RAM_ONLY_DISCARDED"
    assert body["alert_tier"] == 4
    assert body["image_metrics"]["width"] == 240
    assert body["image_metrics"]["height"] == 180
    assert body["image_metrics"]["dominant_hex"].startswith("#")

    after_project = {p for p in _snapshot_files(PROJECT_ROOT) if p[0].lower().endswith((".png", ".jpg", ".jpeg", ".webp"))}
    after_temp = {p for p in temp_root.glob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")}
    assert after_project == before_project
    assert after_temp == before_temp


def test_gs1_all_four_presets_and_negative_cases(client: TestClient):
    presets_resp = client.get("/api/v1/multimodal/gs1/presets")
    assert presets_resp.status_code == 200
    presets = presets_resp.json()
    assert len(presets) == 4

    by_id = {p["id"]: p for p in presets}

    # 1. Valid package
    r_valid = client.post(
        "/api/v1/multimodal/gs1/parse",
        json={"raw_barcode": by_id["valid"]["raw_barcode"], "expected_drug": by_id["valid"]["expected_drug"]},
    )
    assert r_valid.status_code == 200
    v = r_valid.json()
    assert v["verdict"] == "VALID"
    assert v["alert_tier"] == 1
    assert v["parsed"]["gtin_mod10_valid"] is True
    assert v["parsed"]["serial"] == "RSD90112045"
    assert v["parsed"]["expiry_iso"] == "2028-10-31"
    assert v["parsed"]["batch_lot"] == "LOT-PRD-2026A"

    # 2. LASA Mismatch
    r_lasa = client.post(
        "/api/v1/multimodal/gs1/parse",
        json={"raw_barcode": by_id["lasa_mismatch"]["raw_barcode"], "expected_drug": by_id["lasa_mismatch"]["expected_drug"]},
    )
    assert r_lasa.status_code == 200
    lm = r_lasa.json()
    assert lm["verdict"] == "LASA_MISMATCH"
    assert lm["alert_tier"] == 4
    assert lm["is_lasa_mismatch"] is True
    assert lm["tall_man_expected"] == "vinCRISTine"
    assert lm["tall_man_scanned"] == "vinBLAStine"

    # 3. Expired Batch
    r_exp = client.post(
        "/api/v1/multimodal/gs1/parse",
        json={"raw_barcode": by_id["expired"]["raw_barcode"], "expected_drug": by_id["expired"]["expected_drug"]},
    )
    assert r_exp.status_code == 200
    ex = r_exp.json()
    assert ex["verdict"] == "EXPIRED"
    assert ex["alert_tier"] == 4
    assert ex["is_expired"] is True

    # 4. Recalled Lot
    r_rec = client.post(
        "/api/v1/multimodal/gs1/parse",
        json={"raw_barcode": by_id["recalled"]["raw_barcode"], "expected_drug": by_id["recalled"]["expected_drug"]},
    )
    assert r_rec.status_code == 200
    rc = r_rec.json()
    assert rc["verdict"] == "RECALLED"
    assert rc["alert_tier"] == 4
    assert rc["is_recalled"] is True

    # FNC1 raw DataMatrix with ]d2 prefix + \x1d Group Separator
    parsed_raw = parse_gs1_datamatrix("]d201062810000000141728103110LOT-PRD-2026A\x1d21RSD90112045")
    assert parsed_raw["gtin14"] == "06281000000014"
    assert parsed_raw["gtin_mod10_valid"] is True
    assert parsed_raw["expiry_iso"] == "2028-10-31"
    assert parsed_raw["batch_lot"] == "LOT-PRD-2026A"
    assert parsed_raw["serial"] == "RSD90112045"

    # Negative: corrupted Mod-10 check digit NEVER returns VALID
    r_bad = client.post(
        "/api/v1/multimodal/gs1/parse",
        json={"raw_barcode": "(01)06281000000019(21)SN1(17)281031(10)LOT1", "expected_drug": "Prednisone"},
    )
    assert r_bad.json()["verdict"] == "INVALID_MOD10"

    # Negative: valid Mod-10 but unregistered GTIN NEVER returns VALID
    r_unreg = client.post(
        "/api/v1/multimodal/gs1/parse",
        json={"raw_barcode": "(01)00012345600012(21)SN1(17)281031(10)LOT1", "expected_drug": "Prednisone"},
    )
    assert r_unreg.json()["verdict"] == "UNREGISTERED_GTIN"


def test_verbal_asr_simulators_and_who_readback_enforcement(client: TestClient):
    sims = client.get("/api/v1/multimodal/verbal/simulators").json()
    assert len(sims) == 4

    detected_all: set[str] = set()
    last_analysis = None
    for sim in sims:
        r = client.post("/api/v1/multimodal/verbal/analyze", json=sim["payload"])
        assert r.status_code == 200
        body = r.json()
        if sim["id"] == "icu-oncology-vf":
            assert "V↔F" in body["confusions_detected"]
            assert "P↔B" not in body["confusions_detected"]
            assert "PH↔F" not in body["confusions_detected"]
        detected_all.update(body["confusions_detected"])
        last_analysis = body

    assert {"P↔B", "V↔F", "C↔K↔Q", "S↔Z", "PH↔F", "TH↔T"}.issubset(detected_all)
    assert last_analysis is not None

    # Incomplete WHO checklist MUST be rejected with 422
    r_incomplete = client.post(
        "/api/v1/multimodal/verbal/confirm",
        json={
            "audit_request_id": last_analysis["request_id"],
            "drug_a": last_analysis["resolved_drug_a"],
            "drug_b": last_analysis["resolved_drug_b"],
            "alert_tier": last_analysis["alert_tier"],
            "action": "cleared",
            "checked_ids": ["read_back_full", "spell_back_tml"],
            "requires_readback": True,
        },
    )
    assert r_incomplete.status_code == 422

    # All 4 WHO checklist items completed succeeds and updates SQLite telemetry
    r_ok = client.post(
        "/api/v1/multimodal/verbal/confirm",
        json={
            "audit_request_id": last_analysis["request_id"],
            "drug_a": last_analysis["resolved_drug_a"],
            "drug_b": last_analysis["resolved_drug_b"],
            "alert_tier": last_analysis["alert_tier"],
            "action": "cleared",
            "checked_ids": ["read_back_full", "spell_back_tml", "verify_indication", "document_prescriber"],
            "requires_readback": True,
            "note": "Read-back completed with Dr. Tariq",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["checks_completed"] == 4
    assert r_ok.json()["telemetry_summary"]["total_decisions"] == 1


def test_cds_hooks_discovery_evaluate_no_markdown_and_feedback(client: TestClient):
    # Discovery
    disc = client.get("/cds-services")
    assert disc.status_code == 200
    service_ids = {s["id"] for s in disc.json()["services"]}
    assert service_ids == {"safedose-order-select", "safedose-order-sign"}

    # order-select: Hydroxyzine + I10
    bundle_select = build_sample_fhir_bundle(
        hook="order-select",
        patient_id="PAT-40219",
        drug_a="Hydroxyzine",
        drug_b="Hydralazine",
        dose_a="25mg",
        dose_b="25mg",
        route="PO",
        icd10_code="I10",
        sig="Take 25 mg orally twice daily for hypertension",
    )
    r_sel = client.post("/cds-services/safedose-order-select", json=bundle_select)
    assert r_sel.status_code == 200
    card = r_sel.json()["cards"][0]
    assert card["indicator"] == "critical"
    assert len(card["summary"]) <= 140
    assert "**" not in card["summary"] and "**" not in card["detail"]
    assert not card["detail"].startswith("#")
    assert len(card["overrideReasons"]) >= 1
    assert card["extension"]["evidence_badge"] == "V3.0 Engineering Architecture"

    # order-sign: Vincristine / Vinblastine V1.0 gap
    bundle_sign = build_sample_fhir_bundle(
        hook="order-sign",
        patient_id="PAT-ONC-88",
        drug_a="Vncristine (VCR)",
        drug_b="Vnblastine (VBL)",
        dose_a="1mg",
        dose_b="1mg",
        route="IV",
        icd10_code="C91.0",
        sig="Oncology protocol IV infusion",
    )
    r_sign = client.post("/cds-services/safedose-order-sign", json=bundle_sign)
    assert r_sign.status_code == 200
    sign_card = r_sign.json()["cards"][0]
    assert sign_card["indicator"] == "critical"
    assert sign_card["extension"]["v1_gap_resolved"] is True
    assert "**" not in sign_card["detail"]

    # Feedback API updates live SQLite PPV & Override Rate
    fb_acc = client.post(
        "/cds-services/safedose-order-select/feedback",
        json={"feedback": [{"card": card["uuid"], "outcome": "accepted"}]},
    )
    assert fb_acc.status_code == 200
    assert fb_acc.json()["telemetry_summary"]["accepted_count"] == 1
    assert fb_acc.json()["telemetry_summary"]["ppv_pct"] == 100.0

    fb_ovr = client.post(
        "/cds-services/safedose-order-sign/feedback",
        json={
            "feedback": [
                {
                    "card": sign_card["uuid"],
                    "outcome": "overridden",
                    "overrideReason": {
                        "reason": {"code": "VERIFIED_PROTOCOL", "display": "Verified protocol"},
                        "userComment": "Confirmed with oncology attending.",
                    },
                }
            ]
        },
    )
    assert fb_ovr.status_code == 200
    summary = fb_ovr.json()["telemetry_summary"]
    assert summary["total_decisions"] == 2
    assert summary["ppv_pct"] == 50.0
    assert summary["override_rate_pct"] == 50.0
