"""Engine unit tests: 4 layers, ML 5-fold CV, SHAP reconciliation, Hard Overrides, V1.0 gap."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.engine.context_radar import scan_ismp_banned_abbreviations
from app.engine.orthographic import compute_layer1, sfda_stroke_fingerprint
from app.engine.phonetic import compute_layer2, detect_phonetic_confusions
from app.engine.pipeline import SafeDoseEngine
from app.schemas import AnalyzeRequest


def test_v1_gap_vincristine_vinblastine_exact_and_typo(shared_engine: SafeDoseEngine, temp_db: Path):
    for a, b in [
        ("Vincristine", "Vinblastine"),
        ("Vncristine (VCR)", "Vnblastine (VBL)"),
    ]:
        res = shared_engine.analyze(
            AnalyzeRequest(drug_a=a, drug_b=b, dose_a="1mg", dose_b="1mg", route="IV", icd10_code="C91.0"),
            db_path=temp_db,
        )
        assert res["final_score"] >= 90.0
        assert res["alert_tier"] == 4
        assert res["risk_level"] == "critical"
        assert res["v1_gap_resolved"] is True
        ovr_ids = {o["override_id"] for o in res["overrides"]}
        assert "OVR_ONCOLOGY_V1_GAP" in ovr_ids


def test_hydroxyzine_i10_indication_mismatch_override(shared_engine: SafeDoseEngine, temp_db: Path):
    # Explicit pair
    res = shared_engine.analyze(
        AnalyzeRequest(drug_a="Hydroxyzine", drug_b="Hydralazine", dose_a="25mg", dose_b="25mg", route="PO", icd10_code="I10"),
        db_path=temp_db,
    )
    assert res["final_score"] >= 92.0
    assert res["alert_tier"] == 4
    assert "OVR_INDICATION_MISMATCH" in {o["override_id"] for o in res["overrides"]}

    # Single-drug auto-discovery of LASA neighbor matching I10
    res_single = shared_engine.analyze(
        AnalyzeRequest(drug_a="Hydroxyzine", drug_b="", icd10_code="I10"),
        db_path=temp_db,
    )
    assert res_single["resolved_drug_b"].lower() == "hydralazine"
    assert res_single["final_score"] >= 92.0
    assert res_single["alert_tier"] == 4


def test_metoprolol_er_ir_release_suffix_and_abbrevs(shared_engine: SafeDoseEngine, temp_db: Path):
    res = shared_engine.analyze(
        AnalyzeRequest(
            drug_a="Metoprolol ER",
            drug_b="Metoprolol IR",
            dose_a="50mg",
            dose_b="50mg",
            route="PO",
            icd10_code="I10",
            prescription_sig="Give 50mg QD; insulin 10 U SC",
        ),
        db_path=temp_db,
    )
    assert res["final_score"] >= 88.0
    assert res["alert_tier"] == 4
    assert "OVR_RELEASE_SUFFIX_CONFLICT" in {o["override_id"] for o in res["overrides"]}
    cats = {b["category"] for b in res["banned_abbreviations"]}
    assert "unit_u" in cats
    assert "frequency_qd" in cats


@pytest.mark.parametrize("dose_a,dose_b", [("5mg", "50mg"), ("0.5mg", "5mg"), ("100mcg", "1mg")])
def test_ten_x_dose_error_override(shared_engine: SafeDoseEngine, temp_db: Path, dose_a: str, dose_b: str):
    res = shared_engine.analyze(
        AnalyzeRequest(drug_a="Prednisone", drug_b="Prednisolone", dose_a=dose_a, dose_b=dose_b, route="PO"),
        db_path=temp_db,
    )
    assert res["final_score"] >= 90.0
    assert res["alert_tier"] == 4
    assert "OVR_TEN_X_DOSE" in {o["override_id"] for o in res["overrides"]}
    assert res["ten_x_dose_alert"] is not None


def test_all_ismp_banned_abbreviations_flagged():
    sample = "Insulin 10 U SC; Vitamin D 5000 IU; Levothyroxine 50 ug; Synthroid 50 µg QD; Warfarin QOD; MSO4 5.0mg; MgSO4 .5mg"
    hits = scan_ismp_banned_abbreviations(sample)
    cats = {h["category"] for h in hits}
    expected = {
        "unit_u",
        "international_units_iu",
        "microgram_ug",
        "frequency_qd",
        "frequency_qod",
        "sulfate_abbrev",
        "trailing_zero",
        "leading_decimal",
    }
    assert expected.issubset(cats)


def test_arabic_english_phonetic_confusion_classes():
    assert "P↔B" in detect_phonetic_confusions("Panadol", "Banadol")
    assert "V↔F" in detect_phonetic_confusions("Voltaren", "Foltaren")
    assert "C↔K↔Q" in detect_phonetic_confusions("Celebrex", "Kelebrex")
    assert "S↔Z" in detect_phonetic_confusions("Zyrtec", "Syrtec")
    assert "PH↔F" in detect_phonetic_confusions("Phoslo", "Foslo")
    assert "TH↔T" in detect_phonetic_confusions("Thiamine", "Tiamine")

    l2_pb = compute_layer2("Panadol", "Banadol")
    assert l2_pb["ar_en_phonetic_sim"] == 1.0
    # Cross-script Arabic vs English transliteration check
    l2_ar = compute_layer2("بانادول", "Panadol")
    assert l2_ar["ar_en_phonetic_sim"] >= 0.70


def test_sfda_stroke_fingerprint_and_layer1():
    fp = sfda_stroke_fingerprint("Prednisone")
    assert len(fp) == len("Prednisone")
    assert "U" in fp and "D" in fp and "I" in fp
    l1 = compute_layer1("Prednisone", "Prednisolone")
    assert l1["layer1_score"] >= 70.0
    assert l1["sfda_stroke_sim"] >= 0.70


def test_safe_control_low_risk_and_shap_reconciliation(shared_engine: SafeDoseEngine, temp_db: Path):
    res = shared_engine.analyze(
        AnalyzeRequest(
            drug_a="Amoxicillin",
            drug_b="Metformin",
            dose_a="500mg",
            dose_b="500mg",
            route="PO",
            icd10_code="J03",
            prescription_sig="Take 500 mg orally three times daily for 7 days",
        ),
        db_path=temp_db,
    )
    assert res["final_score"] < 50.0
    assert res["alert_tier"] == 1
    assert res["risk_level"] == "safe"
    assert res["overrides"] == []
    assert res["banned_abbreviations"] == []

    # Verify ML 5-fold CV quality on Python 3.14.5
    cv = res["ml_model_meta"]
    assert cv["folds"] == 5
    assert cv["cv_accuracy"] >= 85.0
    assert cv["cv_f1"] >= 85.0

    # Verify SHAP waterfall sums cleanly to final_score
    total = res["base_rate"] + sum(item["contribution_pct"] for item in res["shap_waterfall"])
    assert abs(total - res["final_score"]) <= 0.5


def test_override_shap_waterfall_reconciles_to_final_score(shared_engine: SafeDoseEngine, temp_db: Path):
    res = shared_engine.analyze(
        AnalyzeRequest(drug_a="Hydroxyzine", drug_b="Hydralazine", icd10_code="I10"),
        db_path=temp_db,
    )
    total = res["base_rate"] + sum(item["contribution_pct"] for item in res["shap_waterfall"])
    assert abs(total - res["final_score"]) <= 0.5
    assert len(res["overrides"]) >= 1
    if res["final_score"] > res["ml_probability"]:
        assert any(item["kind"] == "override" for item in res["shap_waterfall"])

    # Also verify explicit delta bar when override raises a lower-ML-score pair (e.g. Amoxicillin + 5mg vs 50mg)
    res_10x = shared_engine.analyze(
        AnalyzeRequest(drug_a="Amoxicillin", drug_b="Metformin", dose_a="5mg", dose_b="50mg", route="PO"),
        db_path=temp_db,
    )
    assert res_10x["final_score"] >= 92.0
    assert res_10x["final_score"] > res_10x["ml_probability"]
    assert any(item["kind"] == "override" for item in res_10x["shap_waterfall"])
    total_10x = res_10x["base_rate"] + sum(item["contribution_pct"] for item in res_10x["shap_waterfall"])
    assert abs(total_10x - res_10x["final_score"]) <= 0.5
