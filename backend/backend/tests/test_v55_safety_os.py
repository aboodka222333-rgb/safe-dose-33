"""Safe-Dose 5.5 PRO — 5-Model Pharmacy Safety OS Suite integration & Zero-PII tests."""
from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from safety_os_v55_engine import SafetyOSV55Engine


def test_health_includes_suite_version_55(client: TestClient):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ok"
    assert body["suite_version"] == "5.5"
    assert body["kb_pairs"] == 158
    assert body["gs1_mod10_verified"] is True


def test_v55_alert_fatigue_predict_and_hard_stop_guardrail(client: TestClient):
    # Low-risk repeated alert under high shift fatigue -> suppress/soft banner
    r_low = client.post(
        "/api/v55/alert-fatigue/predict",
        json={
            "lasa_risk_score": 0.32,
            "is_high_alert": False,
            "same_dosage_form": True,
            "same_route": True,
            "hour_of_day": 23,
            "is_shift_changeover": True,
            "is_weekend": True,
            "department": "INPATIENT",
            "prior_alerts_in_shift": 38,
            "prior_overrides_in_shift": 29,
            "alert_repeat_for_pair": 5,
            "rx_drug_count": 6,
            "has_critical_ddi": False,
        },
    )
    assert r_low.status_code == 200, r_low.text
    d_low = r_low.json()
    assert 0.0 <= d_low["override_risk_prob"] <= 1.0
    assert d_low["recommended_action"] == "SUPPRESS_PASSIVE"
    assert d_low["fatigue_level"] in ("LOW", "MODERATE", "HIGH", "CRITICAL")
    assert len(d_low["top_drivers"]) >= 3
    assert d_low["validation_mode"]
    assert d_low["model_version"]
    assert d_low["zero_pii_verified"] is True

    # High-alert LASA pair -> never suppressed, escalates to HARD_STOP_DOUBLE_CHECK
    r_ha = client.post(
        "/api/v55/alert-fatigue/predict",
        json={
            "lasa_risk_score": 0.91,
            "is_high_alert": True,
            "hour_of_day": 15,
            "department": "ICU",
            "prior_alerts_in_shift": 25,
            "prior_overrides_in_shift": 15,
            "alert_repeat_for_pair": 2,
            "rx_drug_count": 8,
            "has_critical_ddi": True,
        },
    )
    assert r_ha.status_code == 200, r_ha.text
    assert r_ha.json()["recommended_action"] == "HARD_STOP_DOUBLE_CHECK"


def test_v55_incident_triage_english_and_arabic(client: TestClient):
    r_en = client.post(
        "/api/v55/incidents/triage",
        json={
            "text": (
                "Pharmacist intercepted look-alike vial confusion between Vincristine and "
                "Vinblastine before dispensing in oncology satellite pharmacy."
            ),
            "department": "ONCOLOGY",
        },
    )
    assert r_en.status_code == 200, r_en.text
    d_en = r_en.json()
    assert d_en["error_category"]
    assert 0.0 < d_en["error_category_confidence"] <= 1.0
    assert d_en["ncc_merp_tier"] in (
        "A_CIRCUMSTANCE",
        "B_NEAR_MISS",
        "CD_REACHED_NO_HARM",
        "E_TO_I_HARM_ALERT",
    )
    assert 0.0 < d_en["ncc_merp_confidence"] <= 1.0
    assert len(d_en["capa_en"]) > 20
    assert len(d_en["capa_ar"]) > 20
    assert isinstance(d_en["sfda_vigilance_required"], bool)
    assert d_en["zero_pii_verified"] is True

    r_ar = client.post(
        "/api/v55/incidents/triage",
        json={
            "text": (
                "أصيب المريض المنوم في العناية المركزة بهبوط سكر حاد وتدهور سريري بعد "
                "إعطاء جرعة مضاعفة من الإنسولين واحتاج نقلاً عاجلاً وتدخلاً علاجياً."
            ),
            "department": "ICU",
        },
    )
    assert r_ar.status_code == 200, r_ar.text
    d_ar = r_ar.json()
    assert d_ar["error_category"]
    assert d_ar["ncc_merp_tier"] in (
        "A_CIRCUMSTANCE",
        "B_NEAR_MISS",
        "CD_REACHED_NO_HARM",
        "E_TO_I_HARM_ALERT",
    )
    assert len(d_ar["capa_ar"]) > 20
    assert len(d_ar["capa_en"]) > 20
    assert d_ar["zero_pii_verified"] is True


def test_v55_incident_triage_rejects_pii_with_http_422(client: TestClient):
    pii_cases = [
        # Saudi National ID (10 digits starting with 1)
        "Wrong tablet almost dispensed for national id 1048592031 in outpatient pharmacy.",
        # Saudi Iqama (10 digits starting with 2)
        "LASA confusion reported on prescription 2394810293 in emergency unit.",
        # Arabic-Indic 10-digit National ID
        "تم رصد خطأ صرف دواء للهوية ١٠٢٩٣٨٤٧٥٦ في الصيدلية الخارجية.",
        # Saudi mobile phone number
        "Pharmacist called 0551234567 regarding warfarin dose discrepancy.",
        # Email address
        "Incident forwarded to john.patient@gmail.com after discharge.",
        # English patient full name pattern
        "Patient Ahmed Al-Shammari received wrong strength of Hydralazine.",
        # Arabic patient name pattern
        "تم صرف جرعة خاطئة للمريض محمد العتيبي في جناح الباطنة.",
    ]
    for pii_text in pii_cases:
        resp = client.post(
            "/api/v55/incidents/triage",
            json={"text": pii_text, "department": "INPATIENT"},
        )
        assert resp.status_code == 422, f"Expected HTTP 422 for PII text: {pii_text!r}, got {resp.status_code}"

    # Extra forbidden PII JSON key must also be rejected with HTTP 422
    r_extra = client.post(
        "/api/v55/incidents/triage",
        json={
            "text": "Pharmacist intercepted LASA pair before dispensing.",
            "department": "INPATIENT",
            "patient_name": "Test Person",
        },
    )
    assert r_extra.status_code == 422


def test_v55_rx_prioritize_and_v5_prescription_analyze_enrichment(client: TestClient):
    # Direct Model #4 endpoint: Routine order vs STAT high-risk order
    r_routine = client.post(
        "/api/v55/rx/prioritize",
        json={
            "drug_count": 2,
            "high_alert_count": 0,
            "max_lasa_score": 0.15,
            "lasa_pair_count": 0,
            "critical_ddi_count": 0,
            "duplicate_class_count": 0,
            "crcl_below_30": False,
            "crcl_30_to_60": False,
            "is_pediatric": False,
            "is_geriatric_65plus": False,
            "is_pregnant": False,
            "narrow_ti_drug_count": 0,
            "has_error_abbrev": False,
            "has_never_event_flag": False,
        },
    )
    assert r_routine.status_code == 200, r_routine.text
    d_routine = r_routine.json()
    assert 0.0 <= d_routine["ade_risk_score"] <= 100.0
    assert d_routine["priority_tier"] in ("ROUTINE", "PRIORITY_REVIEW", "STAT_INTERVENTION")
    assert d_routine["recommended_sla_minutes"] in (5, 15, 45)
    assert d_routine["zero_pii_verified"] is True

    r_stat = client.post(
        "/api/v55/rx/prioritize",
        json={
            "drug_count": 9,
            "high_alert_count": 2,
            "max_lasa_score": 0.88,
            "lasa_pair_count": 1,
            "critical_ddi_count": 1,
            "duplicate_class_count": 1,
            "crcl_below_30": True,
            "is_geriatric_65plus": True,
            "narrow_ti_drug_count": 2,
            "has_never_event_flag": True,
        },
    )
    assert r_stat.status_code == 200, r_stat.text
    d_stat = r_stat.json()
    assert d_stat["priority_tier"] == "STAT_INTERVENTION"
    assert d_stat["ade_risk_score"] >= 70.0
    assert d_stat["recommended_sla_minutes"] == 5

    # Additive enrichment on existing V5.0 /api/v5/prescription/analyze
    r_shield = client.post(
        "/api/v5/prescription/analyze",
        json={
            "medications": [
                {"name": "Warfarin", "dose": "5 mg", "frequency": "daily", "route": "PO"},
                {"name": "Ibuprofen", "dose": "400 mg", "frequency": "TID", "route": "PO"},
                {"name": "Methotrexate", "dose": "10 mg", "frequency": "daily", "route": "PO"},
            ],
            "patient_context": {
                "age_years": 74,
                "weight_kg": 64,
                "serum_creatinine_mg_dl": 2.4,
                "sex": "F",
                "pregnant": False,
            },
        },
    )
    assert r_shield.status_code == 200, r_shield.text
    body = r_shield.json()
    # Verify zero regression on existing V5.0 keys
    for existing_key in (
        "disposition",
        "risk_score",
        "crcl_ml_min",
        "ckd_stage",
        "summary_counts",
        "findings",
        "model_version",
        "zero_pii_verified",
        "latency_ms",
    ):
        assert existing_key in body
    assert body["disposition"] == "BLOCK_HIGH_RISK"

    # Verify additive Model #4 ml_queue_priority object
    assert "ml_queue_priority" in body
    mq = body["ml_queue_priority"]
    assert mq["priority_tier"] == "STAT_INTERVENTION"
    assert 70.0 <= mq["ade_risk_score"] <= 100.0
    assert mq["recommended_sla_minutes"] == 5
    assert mq["zero_pii_verified"] is True


def test_v55_command_center_summary_heatmap_and_5_model_registry(client: TestClient):
    resp = client.get("/api/v55/command-center/summary")
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["suite_version"] == "5.5"
    assert 0.0 <= data["cbahi_readiness_score"] <= 100.0
    assert len(data["pillars"]) == 4

    hm = data["shift_risk_heatmap"]
    assert len(hm["days"]) == 7
    assert len(hm["timeblocks"]) == 6
    assert len(hm["matrix"]) == 7
    assert all(len(row) == 6 for row in hm["matrix"])
    assert len(hm["grid_pct"]) == 7
    assert all(len(row) == 6 for row in hm["grid_pct"])

    reg = data["ai_model_registry"]
    assert len(reg) == 5
    assert [m["model_number"] for m in reg] == [1, 2, 3, 4, 5]
    for m in reg:
        assert m["validation_mode"]
        assert m["artifact_size_kb"] > 0
        assert m["median_latency_ms"] > 0
        assert m["primary_metric_value"] > 0.70

    assert data["render_free_tier_safe"] is True
    assert data["zero_pii_verified"] is True


def test_v55_training_adaptive_quiz(client: TestClient):
    resp = client.get(
        "/api/v55/training/quiz",
        params={
            "exp_tier": 0,
            "phonetic_miss_rate": 0.60,
            "visual_miss_rate": 0.35,
            "count": 5,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["exp_tier"] == 0
    assert data["count"] == 5
    assert len(data["questions"]) == 5
    assert data["zero_pii_verified"] is True
    assert data["validation_mode"]

    for q in data["questions"]:
        assert q["drug_a"] and q["drug_b"]
        assert q["tall_man_a"] and q["tall_man_b"]
        assert 0.0 < q["predicted_difficulty_pct"] <= 100.0
        assert len(q["options"]) == 4
        assert q["correct_answer"] in ("A", "B", "C", "D")
        assert len(q["rationale_en"]) > 15
        assert len(q["rationale_ar"]) > 15


def test_v55_engine_deterministic_fallback_when_artifacts_missing(tmp_path: Path):
    fallback_eng = SafetyOSV55Engine(models_dir=tmp_path)
    af = fallback_eng.predict_alert_fatigue({"lasa_risk_score": 0.85, "is_high_alert": True})
    assert af["recommended_action"] == "HARD_STOP_DOUBLE_CHECK"
    assert af["zero_pii_verified"] is True

    inc = fallback_eng.triage_incident(
        "تم اعتراض خطأ صرف هيدرالازين بدلاً من هيدروكسيزين قبل الصرف", "INPATIENT"
    )
    assert inc["ncc_merp_tier"] == "B_NEAR_MISS"
    assert inc["zero_pii_verified"] is True

    rx = fallback_eng.score_prescription_priority({"drug_count": 6, "critical_ddi_count": 1})
    assert rx["priority_tier"] == "STAT_INTERVENTION"

    cc = fallback_eng.build_command_center_summary()
    assert len(cc["ai_model_registry"]) == 5
    assert len(cc["shift_risk_heatmap"]["matrix"]) == 7

    qz = fallback_eng.generate_adaptive_lasa_quiz(exp_tier=1, count=5)
    assert len(qz["questions"]) == 5
