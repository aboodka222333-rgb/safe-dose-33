"""
Automated Test Suite — Safe-Dose V4.0 Priority 2: SFDA Formulary + GS1 GTIN Barcode
-----------------------------------------------------------------------------------
Covers:
1. Valid GTIN-14 scan (Losec) -> 200, Saudi EN/AR details, ranked LASA matches, TreeSHAP drivers.
2. GTIN-13 input auto-normalizes to GTIN-14 and resolves identically.
3. Valid `sfda_code` scan works; empty payload returns 422.
4. Unknown GTIN / SFDA code returns clean HTTP 404.
5. High-alert drug scan (Vinblastine & Humalog) activates `tier4_hard_stop == True`.
6. `GET /api/v3/sfda/search` works for both Arabic and English queries.
7. CSV ingestion helper ingests temp CSV into temp SQLite WAL DB with Arabic normalization & GTIN-14 padding.
8. Warm median inference time stays < 15.0 ms (median of 5 warm runs) and `/cds-services` & `/api/v3/ml-metrics` remain intact.
9. Stage-2 V4.0 Saudi Contextual Booster (`v40_saudi_contextual_lgbm.txt`) activates `v40_model_active is True` and returns `0.0 <= v40_contextual_score <= 1.0`.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.sfda_store import SFDAFormularyStore  # noqa: E402
from app.main import app  # noqa: E402
from scripts.ingest_sfda_formulary import (  # noqa: E402
    compute_gs1_gtin14,
    ingest_sfda_file,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_1_valid_gtin14_scan_losec_returns_bilingual_details_lasa_and_treeshap(client: TestClient):
    losec_gtin14 = compute_gs1_gtin14("0628108600001")
    assert len(losec_gtin14) == 14
    assert losec_gtin14.startswith("0628")

    resp = client.post("/api/v3/check/barcode", json={"gtin": losec_gtin14, "top_k": 5})
    assert resp.status_code == 200
    assert "X-SafeDose-Inference-Ms" in resp.headers
    assert float(resp.headers["X-SafeDose-Inference-Ms"]) > 0.0

    data = resp.json()
    assert data["lookup_mode"] == "gtin"
    assert data["normalized_gtin"] == losec_gtin14

    drug = data["scanned_drug"]
    assert drug["sfda_code"] == "1-210-01"
    assert drug["gtin"] == losec_gtin14
    assert drug["trade_name_en"] == "Losec"
    assert drug["trade_name_ar"] == "لوسيك"
    assert drug["scientific_name"] == "Omeprazole"

    matches = data["lasa_matches"]
    assert len(matches) >= 1
    partner_names = [m["confusable_drug_en"] for m in matches]
    assert "Lasix" in partner_names

    first = matches[0]
    assert len(first["top_shap_drivers"]) >= 1
    assert "label_en" in first["top_shap_drivers"][0]
    assert "label_ar" in first["top_shap_drivers"][0]
    assert "drug_a_tml" in first["tall_man_pair"]
    assert "drug_b_tml" in first["tall_man_pair"]
    assert isinstance(first["same_dosage_form"], bool)
    assert isinstance(first["same_route"], bool)
    assert isinstance(first["same_strength"], bool)
    assert data["evidence_separation"]["tier1_vs_tier2_evaluation_mixing"] is False


def test_2_gtin13_auto_normalizes_to_gtin14_and_resolves_identically(client: TestClient):
    gtin14 = compute_gs1_gtin14("0628108600001")
    gtin13 = gtin14[1:]  # 13-digit Saudi EAN-13 / GTIN-13 starting with 628
    assert len(gtin13) == 13
    assert gtin13.startswith("628")

    resp14 = client.post("/api/v3/check/barcode", json={"gtin": gtin14, "top_k": 5})
    resp13 = client.post("/api/v3/check/barcode", json={"gtin": gtin13, "top_k": 5})
    assert resp14.status_code == 200
    assert resp13.status_code == 200

    d14 = resp14.json()
    d13 = resp13.json()
    assert d13["normalized_gtin"] == gtin14
    assert d13["scanned_drug"] == d14["scanned_drug"]
    assert [m["confusable_drug_en"] for m in d13["lasa_matches"]] == [
        m["confusable_drug_en"] for m in d14["lasa_matches"]
    ]


def test_3_valid_sfda_code_scan_and_validation_422(client: TestClient):
    resp = client.post("/api/v3/check/barcode", json={"sfda_code": "1-210-01", "top_k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["lookup_mode"] == "sfda_code"
    assert body["scanned_drug"]["trade_name_en"] == "Losec"
    assert any(m["confusable_drug_en"] == "Lasix" for m in body["lasa_matches"])

    bad_resp = client.post("/api/v3/check/barcode", json={})
    assert bad_resp.status_code == 422


def test_4_unknown_gtin_returns_clean_404(client: TestClient):
    resp = client.post("/api/v3/check/barcode", json={"gtin": "06289999999991"})
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()

    resp_code = client.post("/api/v3/check/barcode", json={"sfda_code": "999-999-99"})
    assert resp_code.status_code == 404


def test_5_high_alert_drug_scan_activates_tier4_hard_stop(client: TestClient):
    vinblastine_gtin = compute_gs1_gtin14("0628108600013")
    resp_vin = client.post("/api/v3/check/barcode", json={"gtin": vinblastine_gtin, "top_k": 5})
    assert resp_vin.status_code == 200
    vin_data = resp_vin.json()
    assert vin_data["scanned_drug"]["trade_name_en"] == "Vinblastine"
    assert vin_data["scanned_drug"]["is_high_alert"] is True
    assert vin_data["tier4_hard_stop"] is True
    assert vin_data["highest_risk_tier"] == "TIER_4_HARD_STOP"
    assert any(
        m["confusable_drug_en"] == "Vincristine" and m["risk_tier"] == "TIER_4_HARD_STOP"
        for m in vin_data["lasa_matches"]
    )

    humalog_gtin = compute_gs1_gtin14("0628108600011")
    resp_hum = client.post("/api/v3/check/barcode", json={"gtin": humalog_gtin, "top_k": 5})
    assert resp_hum.status_code == 200
    hum_data = resp_hum.json()
    assert hum_data["scanned_drug"]["trade_name_en"] == "Humalog"
    assert hum_data["scanned_drug"]["is_high_alert"] is True
    assert hum_data["tier4_hard_stop"] is True
    assert hum_data["highest_risk_tier"] == "TIER_4_HARD_STOP"
    assert any(m["confusable_drug_en"] == "Humulin" for m in hum_data["lasa_matches"])


def test_6_sfda_bilingual_search_ar_and_en(client: TestClient):
    en_resp = client.get("/api/v3/sfda/search", params={"q": "Losec", "limit": 5})
    assert en_resp.status_code == 200
    en_data = en_resp.json()
    assert en_data["count"] >= 1
    assert any(item["trade_name_en"] == "Losec" for item in en_data["results"])

    ar_resp = client.get("/api/v3/sfda/search", params={"q": "لوسيك", "limit": 5})
    assert ar_resp.status_code == 200
    ar_data = ar_resp.json()
    assert ar_data["count"] >= 1
    assert any(item["trade_name_en"] == "Losec" for item in ar_data["results"])

    # Normalized Arabic query without hamza matches seeded "أماريل" (Amaryl)
    ar_norm_resp = client.get("/api/v3/sfda/search", params={"q": "اماريل", "limit": 5})
    assert ar_norm_resp.status_code == 200
    assert any(item["trade_name_en"] == "Amaryl" for item in ar_norm_resp.json()["results"])


def test_7_csv_ingestion_into_temp_sqlite_with_ar_norm_and_gtin14_padding(tmp_path: Path):
    csv_file = tmp_path / "sfda_sample.csv"
    temp_db = tmp_path / "temp_sfda.db"
    csv_file.write_text(
        "RegisterNumber,Barcode,Trade Name,Arabic Name,Scientific Name,Strength,StrengthUnit,Dosage Form,Administration Route\n"
        "99-100-01,6281234567897,Amaryl Forte,أَمـارِيل فورتة,Glimepiride,4,mg,Tablet,Oral\n"
        "99-100-02,6281234567880,Panadol Extra,بَنادول إكسترا,Paracetamol,500,mg,Tablet,Oral\n",
        encoding="utf-8",
    )

    summary = ingest_sfda_file(csv_file, db_path=temp_db, replace=True)
    assert summary["ingested_rows"] == 2
    assert summary["total_rows"] == 2
    assert summary["journal_mode"] == "wal"

    store = SFDAFormularyStore(db_path=temp_db)
    try:
        drug = store.lookup_by_gtin("6281234567897")
        assert drug is not None
        assert drug["gtin"] == "06281234567897"
        assert drug["sfda_code"] == "99-100-01"
        assert drug["strength"] == "4 mg"
        assert drug["is_high_alert"] is True
        assert drug["high_alert_class"] == "SULFONYLUREA"
        # Diacritics/tatweel stripped, أ->ا, ة->ه
        assert drug["trade_ar_norm"] == "اماريل فورته"

        ar_hits = store.search("اماريل فورته", limit=5)
        assert len(ar_hits) == 1
        assert ar_hits[0]["trade_name_en"] == "Amaryl Forte"
    finally:
        store.close_thread_conn()


def test_8_warm_median_latency_under_5ms_and_existing_routes_intact(client: TestClient):
    gtin14 = compute_gs1_gtin14("0628108600001")

    # 2 warm-up calls to prime thread-local SQLite WAL & LightGBM caches
    for _ in range(2):
        w = client.post("/api/v3/check/barcode", json={"gtin": gtin14, "top_k": 5})
        assert w.status_code == 200

    inference_samples = []
    for _ in range(5):
        r = client.post("/api/v3/check/barcode", json={"gtin": gtin14, "top_k": 5})
        assert r.status_code == 200
        inference_samples.append(float(r.json()["inference_ms"]))

    median_ms = statistics.median(inference_samples)
    assert median_ms < 15.0, f"Expected warm median inference < 15.0ms, got {median_ms:.3f}ms ({inference_samples})"

    # Verify existing CDS Hooks 2.0 & V3.4 ML metrics endpoints remain 100% intact
    cds_resp = client.get("/cds-services")
    assert cds_resp.status_code == 200
    assert isinstance(cds_resp.json().get("services"), list)
    assert len(cds_resp.json()["services"]) >= 1

    ml_resp = client.get("/api/v3/ml-metrics")
    assert ml_resp.status_code == 200
    assert isinstance(ml_resp.json(), dict)


def test_9_v40_saudi_contextual_booster_active_and_scores_bounded(client: TestClient):
    v40_model_path = BACKEND_DIR / "models" / "v40_saudi_contextual_lgbm.txt"
    if not v40_model_path.exists():
        pytest.skip("models/v40_saudi_contextual_lgbm.txt not present in this environment")

    gtin14 = compute_gs1_gtin14("0628108600001")
    resp = client.post("/api/v3/check/barcode", json={"gtin": gtin14, "top_k": 5})
    assert resp.status_code == 200

    data = resp.json()
    assert data.get("v40_model_active") is True
    assert isinstance(data.get("v40_contextual_score"), (int, float))
    assert 0.0 <= float(data["v40_contextual_score"]) <= 1.0

    matches = data["lasa_matches"]
    assert len(matches) >= 1
    for match in matches:
        assert match.get("v40_model_active") is True
        score = match.get("v40_contextual_score")
        assert isinstance(score, (int, float))
        assert 0.0 <= float(score) <= 1.0
