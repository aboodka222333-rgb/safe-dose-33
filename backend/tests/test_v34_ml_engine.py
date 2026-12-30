"""Smoke & integration tests for Safe-Dose V3.4 pre-trained LightGBM endpoints."""
from __future__ import annotations

from fastapi.testclient import TestClient


def test_v34_predict_pair_smoke_cases(client: TestClient):
    # 1. High-alert oncology pair (EN) -> CRITICAL_HARD_STOP
    r_en = client.post(
        "/api/v3/predict-pair",
        json={"drug_a": "Vinblastine", "drug_b": "Vincristine"},
    )
    assert r_en.status_code == 200
    b_en = r_en.json()
    assert b_en["clinical_action"] == "CRITICAL_HARD_STOP"
    assert b_en["poca_tier"] == "HIGH"
    assert b_en["calibrated_probability"] >= 0.70
    assert len(b_en["top_shap_drivers"]) == 5
    assert b_en["tall_man_pair"]["drug_a_tml"] == "vinBLAstine"
    assert b_en["tall_man_pair"]["drug_b_tml"] == "vinCRIstine"
    assert b_en["latency_ms"] > 0

    # 2. High-alert oncology pair (AR) -> CRITICAL_HARD_STOP
    r_ar = client.post(
        "/api/v3/predict-pair",
        json={"drug_a": "فنبلاستين", "drug_b": "فينكريستين"},
    )
    assert r_ar.status_code == 200
    b_ar = r_ar.json()
    assert b_ar["clinical_action"] == "CRITICAL_HARD_STOP"
    assert len(b_ar["top_shap_drivers"]) == 5
    assert all("label_ar" in d and "label_en" in d for d in b_ar["top_shap_drivers"])

    # 3. Distinct safe control -> Metformin / Amoxicillin
    r_safe = client.post(
        "/api/v3/predict-pair",
        json={"drug_a": "Metformin", "drug_b": "Amoxicillin"},
    )
    assert r_safe.status_code == 200
    b_safe = r_safe.json()
    assert b_safe["poca_tier"] == "LOW"
    assert b_safe["clinical_action"] != "CRITICAL_HARD_STOP"
    assert b_safe["calibrated_probability"] < 0.35


def test_v34_cbahi_mm62_20_drug_audit(client: TestClient):
    formulary_20 = [
        "Vinblastine",
        "Vincristine",
        "Hydralazine",
        "Hydroxyzine",
        "Glipizide",
        "Glyburide",
        "Cefazolin",
        "Cefotaxime",
        "Prednisone",
        "Prednisolone",
        "Dopamine",
        "Dobutamine",
        "Morphine",
        "Hydromorphone",
        "Epinephrine",
        "Ephedrine",
        "Metformin",
        "Metronidazole",
        "Amoxicillin",
        "Paracetamol",
    ]
    resp = client.post("/api/v3/audit/cbahi-mm62", json={"drug_list": formulary_20})
    assert resp.status_code == 200
    body = resp.json()
    assert body["standard"] == "CBAHI MM.62"
    kpi = body["kpi_summary"]
    assert kpi["formulary_drugs_audited"] == 20
    assert kpi["flagged_lasa_pairs"] >= 4
    assert kpi["critical_hard_stop_count"] >= 2
    assert len(body["collisions"]) == kpi["flagged_lasa_pairs"]
    assert len(body["tall_man_suggestions"]) >= 4
    assert len(body["shelf_separation_plan"]) >= 2


def test_v34_ml_metrics_strictly_separated_from_v1(client: TestClient):
    resp = client.get("/api/v3/ml-metrics")
    assert resp.status_code == 200
    report = resp.json()
    assert report["namespace"] == "v3_4_ml_engineering_benchmark"
    assert "Strictly separated from V1.0" in report["note"]
    student = report["ablation_tier1_disjoint_cv"]["safedose_v34_distilled_student"]
    assert round(student["roc_auc"], 5) == 0.93543
    assert round(student["mcc"], 4) == 0.7238
