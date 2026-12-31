"""
Safe-Dose V5.0 + V3.4 Production Inference Engine
-------------------------------------------------
Lightweight singleton serving the pre-trained Safe-Dose V5.0 Deep Bilingual
Arabic-English + Saudi SFDA LightGBM Student (`v50_bilingual_lasa_lgbm.txt` +
`v50_calibrator.joblib`, 56 pure-Python features, Nested Zero-Leakage Student
ROC-AUC 0.93099 / 5-Teacher Ensemble ROC-AUC 0.93377) with graceful fallback
to V4.0 / V3.4 (`lasa_lgbm.txt`, ROC-AUC 0.93543), native C++ TreeSHAP 3-group
bilingual attributions, Neurosymbolic Tier-4 Hard-Stop Guardrail, and CBAHI
MM.62 batch formulary auditing.

Strictly uses ONLY: lightgbm, rapidfuzz, scikit-learn, scipy, numpy, joblib
(keeps Render 512 MB RAM footprint < 180 MB; zero PyTorch/Optuna/CatBoost/XGBoost).
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import lightgbm as lgb
import numpy as np
from rapidfuzz import fuzz
from scipy.special import expit

_ML_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _ML_DIR.parent

try:
    from ml.features import (
        FEATURE_LABELS_AR,
        FEATURE_LABELS_EN,
        FEATURE_NAMES,
        _consonant_skeleton,
        _metaphone_lite,
        _soundex,
        arabic_to_latin_phonetic,
        compute_tfidf_cosines,
        extract_pair_features,
        generate_tall_man_pair,
        is_high_alert,
        strip_strength_and_form,
    )
    from ml.bilingual_features_v50 import (
        STUDENT_FEATURE_NAMES,
        V50_FEATURE_LABELS_AR,
        V50_FEATURE_LABELS_EN,
        build_v50_feature_vector_and_texts,
        clean_drug_base,
        compute_v50_shap_groups,
        en_to_ar_phonetic,
        load_sfda_metadata,
        norm_arabic,
    )
except ImportError:
    if str(_ML_DIR) not in sys.path:
        sys.path.insert(0, str(_ML_DIR))
    from features import (  # type: ignore[no-redef]
        FEATURE_LABELS_AR,
        FEATURE_LABELS_EN,
        FEATURE_NAMES,
        _consonant_skeleton,
        _metaphone_lite,
        _soundex,
        arabic_to_latin_phonetic,
        compute_tfidf_cosines,
        extract_pair_features,
        generate_tall_man_pair,
        is_high_alert,
        strip_strength_and_form,
    )
    from bilingual_features_v50 import (  # type: ignore[no-redef]
        STUDENT_FEATURE_NAMES,
        V50_FEATURE_LABELS_AR,
        V50_FEATURE_LABELS_EN,
        build_v50_feature_vector_and_texts,
        clean_drug_base,
        compute_v50_shap_groups,
        en_to_ar_phonetic,
        load_sfda_metadata,
        norm_arabic,
    )

DEFAULT_MODELS_DIR = _BACKEND_DIR / "models"


def _classify_poca_tier(prob: float) -> str:
    """Map calibrated probability [0..1] to FDA POCA risk tier."""
    pct = prob * 100.0
    if pct >= 70.0:
        return "HIGH"
    if pct >= 55.0:
        return "MODERATE"
    return "LOW"


def _resolve_clinical_action(
    prob: float,
    either_high_alert: int,
    poca_combined_proxy: float,
    optimal_threshold: float,
) -> Tuple[str, bool, str, str]:
    """
    Apply Neurosymbolic Tier-4 Hard-Stop Guardrail and clinical action policy.
    Guardrail rule:
      if either_high_alert == 1 AND (prob >= 0.35 OR poca_combined_proxy >= 0.65)
      -> CRITICAL_HARD_STOP
    """
    guardrail = bool(either_high_alert == 1 and (prob >= 0.35 or poca_combined_proxy >= 0.65))
    if guardrail:
        return (
            "CRITICAL_HARD_STOP",
            True,
            "Tier 4 Hard Stop: High-alert LASA risk requires independent dual-pharmacist verification and GS1 scan.",
            "إيقاف حتمي (المستوى 4): دواء عالي الخطورة يتطلب مراجعة صيدلانية مزدوجة ومسح باركود GS1.",
        )
    if prob >= 0.70:
        return (
            "INTERRUPTIVE_DUAL_VERIFY",
            False,
            "High LASA similarity (>=70%): Confirm clinical indication, strength, and Tall Man label before dispensing.",
            "تشابه عالٍ (>=70%): طابق الاستطباب والتركيز وتمييز الحروف الفارقة قبل الصرف.",
        )
    if prob >= 0.55:
        return (
            "TALL_MAN_CAUTION_VERIFY",
            False,
            "Moderate LASA similarity (55-69%): Apply Tall Man visual check and non-adjacent bin placement.",
            "تشابه متوسط (55-69%): طبّق تمييز الحروف الفارقة وفصل مواقع التخزين.",
        )
    if prob >= optimal_threshold:
        return (
            "ADVISORY_SIMILARITY_CHECK",
            False,
            "Borderline lexical/phonetic overlap: Verify dosage form and strength on original prescription.",
            "تقارب لفظي احترازي: راجع الشكل الصيدلاني والتركيز في الوصفة الأصلية.",
        )
    return (
        "STANDARD_DISPENSE_CLEARED",
        False,
        "Low LASA collision probability: Proceed with standard dispensing verification.",
        "احتمال تشابه منخفض: استكمل إجراءات التحقق الصيدلاني المعتادة.",
    )


class SafeDoseMLEngine:
    """Thread-safe production singleton for Safe-Dose V3.4 pre-trained ML inference."""

    _instance: Optional["SafeDoseMLEngine"] = None
    _lock = threading.Lock()

    def __new__(cls, models_dir: Optional[Path] = None) -> "SafeDoseMLEngine":
        resolved = Path(models_dir).resolve() if models_dir is not None else DEFAULT_MODELS_DIR.resolve()
        if cls._instance is not None and getattr(cls._instance, "_models_dir", None) == resolved:
            return cls._instance
        with cls._lock:
            if cls._instance is not None and getattr(cls._instance, "_models_dir", None) == resolved:
                return cls._instance
            inst = super().__new__(cls)
            inst._init_artifacts(resolved)
            cls._instance = inst
            return inst

    def _init_artifacts(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        model_path = models_dir / "lasa_lgbm.txt"
        vec_path = models_dir / "tfidf_vectorizer.joblib"
        cal_path = models_dir / "calibrator.joblib"
        schema_path = models_dir / "feature_schema.json"
        report_path = models_dir / "ml_validation_report.json"

        for required in (model_path, vec_path, cal_path, schema_path, report_path):
            if not required.exists():
                raise FileNotFoundError(f"Required Safe-Dose V3.4 ML artifact missing: {required}")

        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)

        self.feature_names: List[str] = list(schema.get("feature_names", FEATURE_NAMES))
        self.labels_en: Dict[str, str] = {**FEATURE_LABELS_EN, **schema.get("labels_en", {})}
        self.labels_ar: Dict[str, str] = {**FEATURE_LABELS_AR, **schema.get("labels_ar", {})}

        if self.feature_names != list(FEATURE_NAMES):
            raise ValueError("Feature schema mismatch between feature_schema.json and features.FEATURE_NAMES")

        self._idx_poca_ortho = self.feature_names.index("poca_ortho_proxy")
        self._idx_poca_phonetic = self.feature_names.index("poca_phonetic_proxy")
        self._idx_poca_combined = self.feature_names.index("poca_combined_proxy")
        self._idx_either_ha = self.feature_names.index("either_high_alert")
        self._idx_both_ha = self.feature_names.index("both_high_alert")

        self.booster = lgb.Booster(model_file=str(model_path))
        self.vectorizer = joblib.load(vec_path)

        cal_bundle = joblib.load(cal_path)
        if isinstance(cal_bundle, dict):
            self.calibrator_type: str = str(cal_bundle.get("type", "isotonic")).lower()
            self.calibrator: Any = cal_bundle["model"]
            self.optimal_threshold: float = float(cal_bundle.get("threshold", 0.375))
        else:
            self.calibrator_type = "isotonic"
            self.calibrator = cal_bundle
            self.optimal_threshold = 0.375

        with open(report_path, "r", encoding="utf-8") as f:
            self._validation_report: Dict[str, Any] = json.load(f)

        # --- Safe-Dose V5.0 Deep Bilingual Arabic-English + SFDA Student ---
        # Primary scorer when `v50_bilingual_lasa_lgbm.txt` is present; graceful V4.0/V3.4 fallback if absent.
        self.v50_active: bool = False
        self.v50_booster: Optional[lgb.Booster] = None
        self.v50_calibrator: Any = None
        self.v50_optimal_threshold: float = 0.51
        self.v50_feature_names: List[str] = list(STUDENT_FEATURE_NAMES)
        self.sfda_index: Dict[str, List[Dict[str, Any]]] = {}
        self._v50_validation_report: Dict[str, Any] = {}

        v50_model_path = models_dir / "v50_bilingual_lasa_lgbm.txt"
        v50_cal_path = models_dir / "v50_calibrator.joblib"
        v50_feats_path = models_dir / "v50_feature_names.json"
        v50_report_path = models_dir / "v50_validation_report.json"
        v40_model_path = models_dir / "v40_saudi_contextual_lgbm.txt"
        sfda_csv_path = _BACKEND_DIR / "data" / "sfda_full_registry.csv"

        if v50_report_path.is_file():
            try:
                with open(v50_report_path, "r", encoding="utf-8") as f:
                    self._v50_validation_report = json.load(f)
            except Exception:
                self._v50_validation_report = {}

        if v50_model_path.is_file():
            try:
                if v50_feats_path.is_file():
                    with open(v50_feats_path, "r", encoding="utf-8") as f:
                        disk_feats = json.load(f)
                    if list(disk_feats) != self.v50_feature_names:
                        raise ValueError("V5.0 feature schema mismatch vs STUDENT_FEATURE_NAMES")

                self.v50_booster = lgb.Booster(model_file=str(v50_model_path))
                if v50_cal_path.is_file():
                    v50_cal_obj = joblib.load(v50_cal_path)
                    if isinstance(v50_cal_obj, dict):
                        self.v50_calibrator = v50_cal_obj.get("model")
                        self.v50_optimal_threshold = float(v50_cal_obj.get("threshold", 0.51))
                    else:
                        self.v50_calibrator = v50_cal_obj
                stu_rep = self._v50_validation_report.get("distilled_student_nested_oof") or {}
                if "best_threshold" in stu_rep:
                    self.v50_optimal_threshold = float(stu_rep["best_threshold"])

                self.sfda_index = load_sfda_metadata(sfda_csv_path)
                self.v50_active = True
                self.model_version = "v5.0-deep-bilingual-arabic-sfda"
            except Exception:
                self.v50_active = False
                self.v50_booster = None
                self.v50_calibrator = None
                self.model_version = (
                    "v4.0-saudi-contextual-lgbm"
                    if v40_model_path.is_file()
                    else "v3.4-distilled-lgbm-student"
                )
        else:
            self.model_version = (
                "v4.0-saudi-contextual-lgbm"
                if v40_model_path.is_file()
                else "v3.4-distilled-lgbm-student"
            )

    def _calibrate_raw_margins(self, raw_margins: np.ndarray) -> np.ndarray:
        margins = np.asarray(raw_margins, dtype=np.float64).ravel()
        if margins.size == 0:
            return np.zeros(0, dtype=np.float64)
        if self.calibrator_type == "platt":
            probs = self.calibrator.predict_proba(margins.reshape(-1, 1))[:, 1]
        else:
            probs = self.calibrator.predict(expit(margins))
        return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)

    def _format_top_shap(
        self,
        shap_row: np.ndarray,
        x_row: np.ndarray,
        top_k: int = 5,
        feature_names: Optional[Sequence[str]] = None,
        labels_en: Optional[Dict[str, str]] = None,
        labels_ar: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        fnames = list(feature_names) if feature_names is not None else self.feature_names
        map_en = labels_en if labels_en is not None else self.labels_en
        map_ar = labels_ar if labels_ar is not None else self.labels_ar
        top_indices = np.argsort(-np.abs(shap_row))[:top_k]
        total_abs = max(float(np.sum(np.abs(shap_row))), 1e-9)
        drivers: List[Dict[str, Any]] = []
        for idx in top_indices:
            i = int(idx)
            fname = fnames[i]
            sv = float(shap_row[i])
            drivers.append(
                {
                    "feature": fname,
                    "label_en": map_en.get(fname, fname),
                    "label_ar": map_ar.get(fname, fname),
                    "feature_value": round(float(x_row[i]), 4),
                    "shap_value": round(sv, 4),
                    "impact_pct": round((sv / total_abs) * 100.0, 2),
                    "direction": "increase_risk" if sv >= 0.0 else "decrease_risk",
                }
            )
        return drivers

    def _score_v50_pair(
        self,
        clean_a: str,
        clean_b: str,
        clean_a_ar: str = "",
        clean_b_ar: str = "",
    ) -> Dict[str, Any]:
        """
        Run V5.0 56-feature Bilingual LightGBM Student inference + Isotonic calibration
        + native C++ `pred_contrib=True` 3-group TreeSHAP attribution.
        """
        assert self.v50_booster is not None
        in_a = clean_a if clean_drug_base(clean_a) else arabic_to_latin_phonetic(clean_a)
        in_b = clean_b if clean_drug_base(clean_b) else arabic_to_latin_phonetic(clean_b)

        x_v50, texts_v50 = build_v50_feature_vector_and_texts(in_a, in_b, self.sfda_index)
        X_v50 = x_v50.reshape(1, -1)

        # V5.0 Student is LGBMRegressor(objective="regression") distilled on [0, 1] soft probabilities
        raw_pred = float(
            np.clip(np.asarray(self.v50_booster.predict(X_v50), dtype=np.float64).ravel()[0], 0.0, 1.0)
        )
        if self.v50_calibrator is not None:
            prob = float(
                np.clip(
                    np.asarray(
                        self.v50_calibrator.predict(np.array([raw_pred], dtype=np.float64)),
                        dtype=np.float64,
                    ).ravel()[0],
                    0.0,
                    1.0,
                )
            )
        else:
            prob = raw_pred

        contrib = np.asarray(self.v50_booster.predict(X_v50, pred_contrib=True))[0]
        shap_vals = contrib[:-1]
        shap_base_value = float(contrib[-1])
        shap_groups = compute_v50_shap_groups(shap_vals)
        top_shap_drivers = self._format_top_shap(
            shap_vals,
            x_v50,
            top_k=5,
            feature_names=self.v50_feature_names,
            labels_en=V50_FEATURE_LABELS_EN,
            labels_ar=V50_FEATURE_LABELS_AR,
        )

        ar_translit_a = (
            texts_v50.get("ar_raw_a")
            or norm_arabic(clean_a_ar or clean_a)
            or en_to_ar_phonetic(in_a)
        )
        ar_translit_b = (
            texts_v50.get("ar_raw_b")
            or norm_arabic(clean_b_ar or clean_b)
            or en_to_ar_phonetic(in_b)
        )

        return {
            "x_v50": x_v50,
            "prob": prob,
            "shap_base_value": shap_base_value,
            "shap_groups": shap_groups,
            "top_shap_drivers": top_shap_drivers,
            "arabic_translit_a": ar_translit_a,
            "arabic_translit_b": ar_translit_b,
        }

    def explain_v50_pair(
        self,
        drug_a: str,
        drug_b: str,
        drug_a_ar: str = "",
        drug_b_ar: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Lightweight V5.0 3-group TreeSHAP & Arabic transliteration helper for Barcode/SFDA top-K matches.
        Returns None if V5.0 artifacts are absent (graceful V4.0/V3.4 fallback).
        """
        if not self.v50_active or self.v50_booster is None:
            return None
        clean_a = str(drug_a or "").strip() or str(drug_a_ar or "").strip()
        clean_b = str(drug_b or "").strip() or str(drug_b_ar or "").strip()
        if not clean_a or not clean_b:
            return None
        clean_a_ar = str(drug_a_ar or "").strip()
        clean_b_ar = str(drug_b_ar or "").strip()
        scored = self._score_v50_pair(clean_a, clean_b, clean_a_ar, clean_b_ar)
        return {
            "model_version": self.model_version,
            "shap_groups": scored["shap_groups"],
            "arabic_translit_a": scored["arabic_translit_a"],
            "arabic_translit_b": scored["arabic_translit_b"],
        }

    def get_validation_report(self) -> Dict[str, Any]:
        """
        Return ML engineering validation benchmarks exposing the verified V5.0 nested
        zero-leakage bilingual benchmark while keeping V1.0 and V3.4 cleanly separated.
        """
        report = copy.deepcopy(self._validation_report)
        v50_raw = copy.deepcopy(self._v50_validation_report)
        ens_oof = v50_raw.get("nested_ensemble_oof") or {}
        stu_oof = v50_raw.get("distilled_student_nested_oof") or {}
        ar_gain_pct = float(stu_oof.get("arabic_phonetic_gain_share_pct", 34.82))

        v34_stu = (report.get("ablation_tier1_disjoint_cv") or {}).get(
            "safedose_v34_distilled_student", {}
        )

        report["active_model_version"] = self.model_version
        report["v50_model_active"] = self.v50_active
        report["benchmark_separation"] = {
            "v1_0_clinical_baseline": (
                "Immutable V1.0 Validated Clinical Baseline (n=250, Accuracy 97.6%, MCC 0.952) "
                "strictly isolated at /api/v1/governance/v1-baseline"
            ),
            "v3_4_distilled_benchmark": (
                "V3.4 34-Feature Distilled LightGBM Benchmark (10-Fold Drug-Disjoint CV, ROC-AUC 0.93543)"
            ),
            "v5_0_bilingual_benchmark": (
                "V5.0 56-Feature Deep Bilingual Arabic-English + Saudi SFDA LightGBM Benchmark "
                "(100% Nested Zero-Leakage 10-Fold Drug-Disjoint CV, Ensemble ROC-AUC 0.93377, Student ROC-AUC 0.93099)"
            ),
            "v1_v34_v50_conflated": False,
        }
        report["v3_4_benchmark"] = {
            "model_version": "v3.4-distilled-lgbm-student",
            "student_roc_auc": round(float(v34_stu.get("roc_auc", 0.93543)), 5),
            "student_pr_auc": round(float(v34_stu.get("pr_auc", 0.89625)), 5),
            "best_mcc": round(float(v34_stu.get("mcc", 0.7238)), 4),
            "brier": round(float(v34_stu.get("brier_score", 0.08795)), 5),
            "student_features": 34,
        }
        report["v5_0_bilingual_benchmark"] = {
            "model_version": "v5.0-deep-bilingual-arabic-sfda",
            "active": self.v50_active,
            "gpu_device": v50_raw.get("gpu_device", "NVIDIA GeForce RTX 4060"),
            "validation_protocol": v50_raw.get(
                "validation_protocol",
                "10-Fold Positive-Graph Connected-Components Drug-Disjoint CV (100% Nested Calibration & Blending, 0 Drug Overlap)",
            ),
            "dataset": v50_raw.get(
                "dataset",
                {
                    "tier1_gold_positives": 1140,
                    "hard_and_random_negatives": 2280,
                    "total_pairs": 3420,
                    "student_features": 56,
                    "teacher_features": 60,
                },
            ),
            "ensemble_roc_auc": float(ens_oof.get("roc_auc", 0.93377)),
            "ensemble_pr_auc": float(ens_oof.get("pr_auc", 0.87414)),
            "student_roc_auc": float(stu_oof.get("roc_auc", 0.93099)),
            "ci_95": list(stu_oof.get("roc_auc_ci95", [0.9217, 0.9404])),
            "student_pr_auc": float(stu_oof.get("pr_auc", 0.86651)),
            "best_mcc": float(stu_oof.get("best_mcc", 0.7178)),
            "best_threshold": float(stu_oof.get("best_threshold", 0.51)),
            "brier": float(stu_oof.get("brier", 0.09496)),
            "arabic_phonetic_gain_share": round(ar_gain_pct / 100.0, 4),
            "arabic_phonetic_gain_share_pct": ar_gain_pct,
            "model_size_kb": float(stu_oof.get("model_size_kb", 1061.3)),
            "latency_ms": float(stu_oof.get("inference_latency_ms", 0.0531)),
            "feature_groups": {
                "english_lexical": 20,
                "arabic_phonetic": 18,
                "saudi_sfda_context": 18,
            },
            "teachers_oof": v50_raw.get("teachers_oof", {}),
            "nested_ensemble_oof": ens_oof,
            "top_15_features": v50_raw.get("top_15_features", []),
        }
        return report

    def predict_pair(
        self,
        drug_a: str,
        drug_b: str,
        drug_a_ar: str = "",
        drug_b_ar: str = "",
    ) -> Dict[str, Any]:
        """
        Run calibrated LightGBM inference, native C++ TreeSHAP attribution,
        and Neurosymbolic Tier-4 Hard-Stop Guardrail for a medication pair.
        """
        t0 = time.perf_counter()
        clean_a = str(drug_a or "").strip() or str(drug_a_ar or "").strip()
        clean_b = str(drug_b or "").strip() or str(drug_b_ar or "").strip()
        clean_a_ar = str(drug_a_ar or "").strip()
        clean_b_ar = str(drug_b_ar or "").strip()

        if not clean_a or not clean_b:
            raise ValueError("Both drug_a and drug_b must be non-empty medication names.")

        tfidf_cos = float(compute_tfidf_cosines(self.vectorizer, [(clean_a, clean_b)])[0])
        x_vec = extract_pair_features(
            clean_a,
            clean_b,
            tfidf_cosine=tfidf_cos,
            drug_a_ar=clean_a_ar or None,
            drug_b_ar=clean_b_ar or None,
        )

        v34_either_ha = int(round(float(x_vec[self._idx_either_ha])))
        v34_both_ha = int(round(float(x_vec[self._idx_both_ha])))
        poca_ortho = float(x_vec[self._idx_poca_ortho])
        poca_phonetic = float(x_vec[self._idx_poca_phonetic])
        poca_combined = float(x_vec[self._idx_poca_combined])

        shap_groups: Optional[Dict[str, float]] = None
        if self.v50_active and self.v50_booster is not None:
            v50_out = self._score_v50_pair(clean_a, clean_b, clean_a_ar, clean_b_ar)
            prob = float(v50_out["prob"])
            shap_base_value = float(v50_out["shap_base_value"])
            top_shap_drivers = v50_out["top_shap_drivers"]
            shap_groups = v50_out["shap_groups"]
            arabic_translit_a = str(v50_out["arabic_translit_a"])
            arabic_translit_b = str(v50_out["arabic_translit_b"])
            x_v50 = v50_out["x_v50"]
            either_ha = 1 if (v34_either_ha == 1 or float(x_v50[42]) >= 0.5) else 0
            both_ha = 1 if (v34_both_ha == 1 or float(x_v50[43]) >= 0.5) else 0
            active_threshold = self.v50_optimal_threshold
        else:
            X = x_vec.reshape(1, -1)
            raw_margin = float(self.booster.predict(X, raw_score=True)[0])
            prob = float(self._calibrate_raw_margins(np.array([raw_margin], dtype=np.float64))[0])

            # Native C++ TreeSHAP directly via LightGBM Booster (zero shap/numba dependency)
            contrib = np.asarray(self.booster.predict(X, pred_contrib=True))[0]
            shap_vals = contrib[:-1]
            shap_base_value = float(contrib[-1])
            top_shap_drivers = self._format_top_shap(shap_vals, x_vec, top_k=5)
            arabic_translit_a = norm_arabic(clean_a_ar) or en_to_ar_phonetic(clean_a)
            arabic_translit_b = norm_arabic(clean_b_ar) or en_to_ar_phonetic(clean_b)
            either_ha = v34_either_ha
            both_ha = v34_both_ha
            active_threshold = self.optimal_threshold

        clinical_action, guardrail_triggered, guidance_en, guidance_ar = _resolve_clinical_action(
            prob=prob,
            either_high_alert=either_ha,
            poca_combined_proxy=poca_combined,
            optimal_threshold=active_threshold,
        )
        poca_tier = _classify_poca_tier(prob)

        tall_man_pair = generate_tall_man_pair(clean_a, clean_b)
        if clean_a_ar and clean_b_ar:
            ar_tml = generate_tall_man_pair(clean_a_ar, clean_b_ar)
            tall_man_pair["drug_a_ar_tml"] = ar_tml["drug_a_tml"]
            tall_man_pair["drug_b_ar_tml"] = ar_tml["drug_b_tml"]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        result: Dict[str, Any] = {
            "namespace": "v3_4_distilled_lgbm_student",
            "model_version": self.model_version,
            "drug_a": clean_a,
            "drug_b": clean_b,
            "drug_a_ar": clean_a_ar,
            "drug_b_ar": clean_b_ar,
            "arabic_translit_a": arabic_translit_a,
            "arabic_translit_b": arabic_translit_b,
            "calibrated_probability": round(prob, 6),
            "calibrated_probability_pct": round(prob * 100.0, 2),
            "poca_tier": poca_tier,
            "clinical_action": clinical_action,
            "guardrail_triggered": guardrail_triggered,
            "either_high_alert": bool(either_ha == 1),
            "both_high_alert": bool(both_ha == 1),
            "poca_scores": {
                "orthographic": round(poca_ortho, 4),
                "phonetic": round(poca_phonetic, 4),
                "combined": round(poca_combined, 4),
                "tfidf_char_cosine": round(tfidf_cos, 4),
            },
            "guidance_en": guidance_en,
            "guidance_ar": guidance_ar,
            "tall_man_pair": tall_man_pair,
            "shap_base_value": round(shap_base_value, 4),
            "top_shap_drivers": top_shap_drivers,
            "latency_ms": latency_ms,
        }
        if shap_groups is not None:
            result["shap_groups"] = shap_groups
        return result

    def run_cbahi_mm62_audit(
        self,
        drug_list: Sequence[Union[str, Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """
        CBAHI Standard MM.62 Hospital Formulary LASA Audit (up to 500 medications).
        Uses multi-key prefix/suffix/phonetic blocking + vectorized TF-IDF & batch
        LightGBM C++ inference + TreeSHAP attribution on flagged collisions.
        """
        t0 = time.perf_counter()
        if not drug_list:
            raise ValueError("drug_list must contain at least 1 medication.")

        # Normalize & deduplicate up to 500 unique medications
        entries: List[Dict[str, Any]] = []
        seen_keys = set()
        for raw_item in list(drug_list)[:500]:
            if isinstance(raw_item, dict):
                name = str(
                    raw_item.get("drug")
                    or raw_item.get("name")
                    or raw_item.get("drug_name")
                    or raw_item.get("generic_name")
                    or ""
                ).strip()
                name_ar = str(
                    raw_item.get("drug_ar")
                    or raw_item.get("name_ar")
                    or raw_item.get("arabic_name")
                    or ""
                ).strip()
            else:
                name = str(raw_item or "").strip()
                name_ar = ""

            eff_name = name or name_ar
            if not eff_name:
                continue
            core = strip_strength_and_form(eff_name)
            lat = arabic_to_latin_phonetic(core)
            if not lat:
                continue
            dedup_key = eff_name.lower()
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            tok = lat.split()[0]
            entries.append(
                {
                    "name": eff_name,
                    "name_ar": name_ar,
                    "core": core,
                    "lat": lat,
                    "tok": tok,
                    "meta": _metaphone_lite(tok),
                    "sdx": _soundex(tok),
                    "cons": _consonant_skeleton(tok),
                    "high_alert": bool(is_high_alert(eff_name) or (is_high_alert(name_ar) if name_ar else 0)),
                }
            )

        n_drugs = len(entries)
        total_possible_pairs = (n_drugs * (n_drugs - 1)) // 2

        if n_drugs < 2:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "standard": "CBAHI MM.62",
                "namespace": "v3_4_ml_cbahi_mm62_audit",
                "latency_ms": elapsed_ms,
                "kpi_summary": {
                    "formulary_drugs_audited": n_drugs,
                    "total_possible_pairs": 0,
                    "candidate_pairs_screened": 0,
                    "blocking_reduction_pct": 0.0,
                    "flagged_lasa_pairs": 0,
                    "critical_hard_stop_count": 0,
                    "high_poca_count": 0,
                    "moderate_poca_count": 0,
                    "high_alert_drugs_count": sum(1 for e in entries if e["high_alert"]),
                    "shelf_separation_actions_count": 0,
                    "tall_man_stickers_required": 0,
                    "compliance_status": "COMPLIANT_CLEAR",
                },
                "collisions": [],
                "tall_man_suggestions": [],
                "shelf_separation_plan": [],
            }

        # Multi-key orthographic + phonetic inverted blocking index
        candidate_idx_pairs: List[Tuple[int, int]] = []
        if n_drugs <= 45:
            # Small formulary: exact exhaustive screening is < 990 pairs (< 15ms)
            for i in range(n_drugs):
                for j in range(i + 1, n_drugs):
                    candidate_idx_pairs.append((i, j))
        else:
            buckets: Dict[str, List[int]] = defaultdict(list)
            for idx, e in enumerate(entries):
                lat = e["lat"]
                meta = e["meta"]
                sdx = e["sdx"]
                cons = e["cons"]
                if len(lat) >= 2:
                    buckets[f"p2:{lat[:2]}"].append(idx)
                if len(lat) >= 3:
                    buckets[f"s3:{lat[-3:]}"].append(idx)
                if len(meta) >= 2:
                    buckets[f"m2:{meta[:2]}"].append(idx)
                if len(sdx) >= 3:
                    buckets[f"sx:{sdx[:3]}"].append(idx)
                if len(cons) >= 3:
                    buckets[f"c3:{cons[:3]}"].append(idx)

            pair_set = set()
            for member_indices in buckets.values():
                m_len = len(member_indices)
                if m_len < 2:
                    continue
                for a_pos in range(m_len):
                    i = member_indices[a_pos]
                    lat_i = entries[i]["lat"]
                    meta_i = entries[i]["meta"]
                    for b_pos in range(a_pos + 1, m_len):
                        j = member_indices[b_pos]
                        pair_key = (i, j) if i < j else (j, i)
                        if pair_key in pair_set:
                            continue
                        # Fast C++ RapidFuzz pre-gate retains all true orthographic/phonetic LASA candidates
                        if (
                            fuzz.ratio(lat_i, entries[j]["lat"]) >= 36.0
                            or (meta_i and fuzz.ratio(meta_i, entries[j]["meta"]) >= 55.0)
                        ):
                            pair_set.add(pair_key)
            candidate_idx_pairs = sorted(pair_set)

        n_candidates = len(candidate_idx_pairs)
        blocking_reduction_pct = (
            round((1.0 - (n_candidates / max(total_possible_pairs, 1))) * 100.0, 1)
            if total_possible_pairs > 0
            else 0.0
        )

        collisions: List[Dict[str, Any]] = []
        if n_candidates > 0:
            raw_pairs = [(entries[i]["name"], entries[j]["name"]) for i, j in candidate_idx_pairs]
            cosines = compute_tfidf_cosines(self.vectorizer, raw_pairs)

            X_batch = np.zeros((n_candidates, len(self.feature_names)), dtype=np.float32)
            for k, (i, j) in enumerate(candidate_idx_pairs):
                ei, ej = entries[i], entries[j]
                X_batch[k] = extract_pair_features(
                    ei["name"],
                    ej["name"],
                    tfidf_cosine=float(cosines[k]),
                    drug_a_ar=ei["name_ar"] or None,
                    drug_b_ar=ej["name_ar"] or None,
                )

            raw_margins = np.asarray(self.booster.predict(X_batch, raw_score=True)).ravel()
            probs = self._calibrate_raw_margins(raw_margins)

            # Identify all pairs triggering Hard-Stop Guardrail, POCA Moderate/High, or Student threshold
            flagged_rows: List[Tuple[int, float, str, bool, str, str, str]] = []
            for k in range(n_candidates):
                prob = float(probs[k])
                either_ha = int(round(float(X_batch[k, self._idx_either_ha])))
                poca_comb = float(X_batch[k, self._idx_poca_combined])
                action, guardrail, guid_en, guid_ar = _resolve_clinical_action(
                    prob=prob,
                    either_high_alert=either_ha,
                    poca_combined_proxy=poca_comb,
                    optimal_threshold=self.optimal_threshold,
                )
                tier = _classify_poca_tier(prob)
                if guardrail or prob >= self.optimal_threshold or tier in ("HIGH", "MODERATE"):
                    flagged_rows.append((k, prob, tier, guardrail, action, guid_en, guid_ar))

            # Sort prioritized collisions: Hard-Stop first, then HIGH/MODERATE, then probability descending
            action_priority = {
                "CRITICAL_HARD_STOP": 0,
                "INTERRUPTIVE_DUAL_VERIFY": 1,
                "TALL_MAN_CAUTION_VERIFY": 2,
                "ADVISORY_SIMILARITY_CHECK": 3,
                "STANDARD_DISPENSE_CLEARED": 4,
            }
            flagged_rows.sort(key=lambda r: (action_priority.get(r[4], 9), -r[1]))

            # Compute native C++ TreeSHAP in one batch call for top 75 prioritized collisions
            shap_limit = min(len(flagged_rows), 75)
            shap_map: Dict[int, List[Dict[str, Any]]] = {}
            if shap_limit > 0:
                top_k_indices = [flagged_rows[m][0] for m in range(shap_limit)]
                X_top = X_batch[top_k_indices]
                contribs_top = np.asarray(self.booster.predict(X_top, pred_contrib=True))[:, :-1]
                for m, batch_k in enumerate(top_k_indices):
                    shap_map[batch_k] = self._format_top_shap(contribs_top[m], X_batch[batch_k], top_k=5)

            for rank_idx, (k, prob, tier, guardrail, action, guid_en, guid_ar) in enumerate(
                flagged_rows[:150], start=1
            ):
                i, j = candidate_idx_pairs[k]
                ei, ej = entries[i], entries[j]
                x_row = X_batch[k]
                either_ha = bool(int(round(float(x_row[self._idx_either_ha]))) == 1)
                both_ha = bool(int(round(float(x_row[self._idx_both_ha]))) == 1)
                poca_comb = float(x_row[self._idx_poca_combined])

                tml = generate_tall_man_pair(ei["name"], ej["name"])
                if ei["name_ar"] and ej["name_ar"]:
                    ar_tml = generate_tall_man_pair(ei["name_ar"], ej["name_ar"])
                    tml["drug_a_ar_tml"] = ar_tml["drug_a_tml"]
                    tml["drug_b_ar_tml"] = ar_tml["drug_b_tml"]

                if action == "CRITICAL_HARD_STOP":
                    shelf_priority = "P1_IMMEDIATE_SEGREGATION"
                    shelf_en = "Isolate in separate locked high-alert bin/ADC pocket + red Tall Man auxiliary sticker."
                    shelf_ar = "عزل فوري في درج مستقل للأدوية عالية الخطورة مع ملصق Tall Man تحذيري."
                elif tier == "HIGH":
                    shelf_priority = "P1_IMMEDIATE_SEGREGATION"
                    shelf_en = "Separate across non-adjacent shelf bays (>=2 bins apart) + Tall Man bin label."
                    shelf_ar = "فصل في رفوف غير متجاورة (بمسافة درجين على الأقل) مع ملصق الحروف الفارقة."
                elif tier == "MODERATE":
                    shelf_priority = "P2_NON_ADJACENT_BIN_TML"
                    shelf_en = "Prohibit side-by-side alphabetical placement and apply Tall Man shelf tags."
                    shelf_ar = "منع التجاور الأبجدي المباشر وتثبيت بطاقة الحروف الفارقة على الرف."
                else:
                    shelf_priority = "P3_AUXILIARY_LABEL"
                    shelf_en = "Attach LASA caution shelf marker and verify barcode at dispensing."
                    shelf_ar = "إضافة علامة تنبيه تشابه على الرف ومسح الباركود عند الصرف."

                drivers = shap_map.get(k, [])
                collisions.append(
                    {
                        "rank": rank_idx,
                        "drug_a": ei["name"],
                        "drug_b": ej["name"],
                        "drug_a_ar": ei["name_ar"],
                        "drug_b_ar": ej["name_ar"],
                        "calibrated_probability": round(prob, 6),
                        "calibrated_probability_pct": round(prob * 100.0, 2),
                        "poca_combined_proxy": round(poca_comb, 4),
                        "poca_tier": tier,
                        "clinical_action": action,
                        "guardrail_triggered": guardrail,
                        "either_high_alert": either_ha,
                        "both_high_alert": both_ha,
                        "tall_man_pair": tml,
                        "shelf_separation_priority": shelf_priority,
                        "shelf_recommendation_en": shelf_en,
                        "shelf_recommendation_ar": shelf_ar,
                        "guidance_en": guid_en,
                        "guidance_ar": guid_ar,
                        "top_shap_driver": drivers[0] if drivers else None,
                        "top_shap_drivers": drivers,
                    }
                )

        # Build deduplicated Tall Man Lettering sticker suggestions & Shelf-Separation Priority plan
        tall_man_suggestions: List[Dict[str, Any]] = []
        seen_tml_drugs = set()
        shelf_separation_plan: List[Dict[str, Any]] = []

        for col in collisions:
            if col["shelf_separation_priority"] in ("P1_IMMEDIATE_SEGREGATION", "P2_NON_ADJACENT_BIN_TML"):
                shelf_separation_plan.append(
                    {
                        "priority": col["shelf_separation_priority"],
                        "drug_a": col["drug_a"],
                        "drug_b": col["drug_b"],
                        "tall_man_a": col["tall_man_pair"]["drug_a_tml"],
                        "tall_man_b": col["tall_man_pair"]["drug_b_tml"],
                        "calibrated_probability_pct": col["calibrated_probability_pct"],
                        "clinical_action": col["clinical_action"],
                        "action_en": col["shelf_recommendation_en"],
                        "action_ar": col["shelf_recommendation_ar"],
                    }
                )

            for raw_key, tml_key, partner_key in (
                ("drug_a", "drug_a_tml", "drug_b"),
                ("drug_b", "drug_b_tml", "drug_a"),
            ):
                d_name = col[raw_key]
                if d_name.lower() in seen_tml_drugs:
                    continue
                seen_tml_drugs.add(d_name.lower())
                tall_man_suggestions.append(
                    {
                        "drug": d_name,
                        "tall_man": col["tall_man_pair"][tml_key],
                        "confusable_with": col[partner_key],
                        "poca_tier": col["poca_tier"],
                        "high_alert": col["either_high_alert"],
                    }
                )

        critical_count = sum(1 for c in collisions if c["clinical_action"] == "CRITICAL_HARD_STOP")
        high_count = sum(1 for c in collisions if c["poca_tier"] == "HIGH")
        moderate_count = sum(1 for c in collisions if c["poca_tier"] == "MODERATE")
        high_alert_drugs_count = sum(1 for e in entries if e["high_alert"])

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "standard": "CBAHI MM.62",
            "namespace": "v3_4_ml_cbahi_mm62_audit",
            "latency_ms": elapsed_ms,
            "kpi_summary": {
                "formulary_drugs_audited": n_drugs,
                "total_possible_pairs": total_possible_pairs,
                "candidate_pairs_screened": n_candidates,
                "blocking_reduction_pct": blocking_reduction_pct,
                "flagged_lasa_pairs": len(collisions),
                "critical_hard_stop_count": critical_count,
                "high_poca_count": high_count,
                "moderate_poca_count": moderate_count,
                "high_alert_drugs_count": high_alert_drugs_count,
                "shelf_separation_actions_count": len(shelf_separation_plan),
                "tall_man_stickers_required": len(tall_man_suggestions),
                "compliance_status": (
                    "ACTION_REQUIRED_CRITICAL"
                    if critical_count > 0
                    else ("REVIEW_RECOMMENDED" if len(collisions) > 0 else "COMPLIANT_CLEAR")
                ),
            },
            "collisions": collisions,
            "tall_man_suggestions": tall_man_suggestions,
            "shelf_separation_plan": shelf_separation_plan,
        }


def get_ml_engine(models_dir: Optional[Path] = None) -> SafeDoseMLEngine:
    """Return the process-wide SafeDoseMLEngine singleton."""
    return SafeDoseMLEngine(models_dir=models_dir)
