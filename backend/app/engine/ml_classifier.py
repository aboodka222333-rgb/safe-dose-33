"""Supervised scikit-learn ML Meta-Classifier with 5-Fold Stratified CV & SHAP-style Attribution."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import EVIDENCE_BADGE_V3
from app.engine.clinical_reasoning import LasaRegistryIndex, compute_atc_proximity
from app.engine.context_radar import compute_layer3
from app.engine.orthographic import build_idf_map, compute_layer1
from app.engine.phonetic import compute_layer2

FEATURE_NAMES: list[str] = [
    "levenshtein",
    "damerau_levenshtein",
    "jaro_winkler",
    "char_ngram_tfidf",
    "sfda_stroke_sim",
    "double_metaphone_sim",
    "ar_en_phonetic_sim",
    "prefix_suffix_overlap",
    "length_ratio",
    "route_match",
    "ten_x_dose_risk",
    "release_suffix_conflict",
    "high_alert_flag",
    "atc_proximity",
    "icd10_mismatch_score",
]

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "levenshtein": ("Levenshtein Similarity", "تشابه ليفنشتاين"),
    "damerau_levenshtein": ("Damerau-Levenshtein", "ليفنشتاين-داميرو"),
    "jaro_winkler": ("Jaro-Winkler Similarity", "تشابه جارو-وينكلر"),
    "char_ngram_tfidf": ("Char N-gram TF-IDF", "تشابه المقاطع TF-IDF"),
    "sfda_stroke_sim": ("SFDA Stroke Fingerprint", "بصمة الحروف SFDA"),
    "double_metaphone_sim": ("Double Metaphone", "التشابه الصوتي المزدوج"),
    "ar_en_phonetic_sim": ("AR–EN Phonetic G2P", "الصوتيات عربي–إنجليزي"),
    "prefix_suffix_overlap": ("Prefix/Suffix Overlap", "تداخل البداية والنهاية"),
    "length_ratio": ("Length Ratio", "نسبة الطول"),
    "route_match": ("Route Compatibility", "تطابق طريق الإعطاء"),
    "ten_x_dose_risk": ("10x Dose Error Risk", "خطر جرعة 10 أضعاف"),
    "release_suffix_conflict": ("Release Suffix Conflict", "تعارض شكل التحرر"),
    "high_alert_flag": ("ISMP High-Alert Class", "دواء عالي الخطورة ISMP"),
    "atc_proximity": ("ATC Class Proximity", "تقارب التصنيف الدوائي ATC"),
    "icd10_mismatch_score": ("ICD-10 Mismatch Signal", "تعارض الاستطباب ICD-10"),
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 50.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -50.0))
    return z / (1.0 + z)


def build_feature_vector(l1: dict, l2: dict, l3: dict, l4: dict) -> dict[str, float]:
    return {
        "levenshtein": float(l1["levenshtein"]),
        "damerau_levenshtein": float(l1["damerau_levenshtein"]),
        "jaro_winkler": float(l1["jaro_winkler"]),
        "char_ngram_tfidf": float(l1["char_ngram_tfidf"]),
        "sfda_stroke_sim": float(l1["sfda_stroke_sim"]),
        "double_metaphone_sim": float(l2["double_metaphone_sim"]),
        "ar_en_phonetic_sim": float(l2["ar_en_phonetic_sim"]),
        "prefix_suffix_overlap": float(l1["prefix_suffix_overlap"]),
        "length_ratio": float(l1["length_ratio"]),
        "route_match": float(l3["route_match"]),
        "ten_x_dose_risk": float(l3["ten_x_dose_risk"]),
        "release_suffix_conflict": float(l3["release_suffix_conflict"]),
        "high_alert_flag": float(l4["high_alert_flag"]),
        "atc_proximity": float(l4["atc_proximity"]),
        "icd10_mismatch_score": float(l4["icd10_mismatch"]),
    }


class LasaMetaClassifier:
    """Leak-free scikit-learn meta-classifier with 5-Fold CV and additive SHAP attribution."""

    def __init__(self, registry: LasaRegistryIndex) -> None:
        self.registry = registry
        self.idf_map = build_idf_map(registry.all_drug_names())
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            # L2 regularization prevents overconfident 100% logits on linearly separable KB pairs
            ("clf", LogisticRegression(alpha=25.0, class_weight="balanced", max_iter=1000, random_state=42)),
        ])
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.cv_metrics: dict[str, Any] = {}
        self.rf_cv_metrics: dict[str, Any] = {}
        self.n_samples: int = 0
        self.n_positives: int = 0
        self.n_negatives: int = 0
        self._train()

    def _featurize_sample(
        self,
        drug_a: str,
        drug_b: str,
        routes_a: list[str],
        routes_b: list[str],
        atc_a: str,
        atc_b: str,
        high_alert: bool,
        dose_a: str = "",
        dose_b: str = "",
        icd10_mismatch: float = 0.0,
    ) -> list[float]:
        l1 = compute_layer1(drug_a, drug_b, idf_map=self.idf_map)
        l2 = compute_layer2(drug_a, drug_b)
        l3 = compute_layer3(
            drug_a=drug_a,
            drug_b=drug_b,
            dose_a=dose_a,
            dose_b=dose_b,
            route="",
            routes_a=routes_a,
            routes_b=routes_b,
            prescription_sig="",
        )
        l4 = {
            "atc_proximity": compute_atc_proximity(atc_a, atc_b),
            "high_alert_flag": 1.0 if high_alert else 0.0,
            "icd10_mismatch": icd10_mismatch,
        }
        vec = build_feature_vector(l1, l2, l3, l4)
        return [vec[name] for name in FEATURE_NAMES]

    def _build_training_data(self) -> tuple[np.ndarray, np.ndarray]:
        X_rows: list[list[float]] = []
        y_rows: list[int] = []
        pairs = self.registry.pairs

        # Positive samples: all 158 real LASA pairs
        for p in pairs:
            X_rows.append(
                self._featurize_sample(
                    p["drug_a"],
                    p["drug_b"],
                    p.get("routes_a", []),
                    p.get("routes_b", []),
                    p.get("atc_a", ""),
                    p.get("atc_b", ""),
                    bool(p.get("high_alert", False)),
                )
            )
            y_rows.append(1)

        # Clinical high-risk augmented positive cases (typos, 10x dose, release conflict, ICD mismatch)
        augmented_positives = [
            ("Vncristine", "Vnblastine", ["IV"], ["IV"], "L01CA02", "L01CA01", True, "1mg", "1mg", 0.0),
            ("Vincristine", "Vinblastine", ["IV"], ["IV"], "L01CA02", "L01CA01", True, "1mg", "10mg", 0.0),
            ("Hydroxyzine", "Hydralazine", ["PO"], ["PO"], "N05BB01", "C02DB02", False, "25mg", "25mg", 1.0),
            ("Metoprolol ER", "Metoprolol IR", ["PO"], ["PO"], "C07AB02", "C07AB02", False, "50mg", "50mg", 0.0),
            ("Diltiazem ER", "Diltiazem IR", ["PO"], ["PO"], "C08DB01", "C08DB01", False, "120mg", "30mg", 0.0),
            ("Insulin Lispro", "Insulin Glargine", ["SC"], ["SC"], "A10AB04", "A10AE04", True, "5 units", "50 units", 0.0),
            ("Morphine", "Hydromorphone", ["IV"], ["IV"], "N02AA01", "N02AA03", True, "2mg", "20mg", 0.0),
            ("Warfarin", "Heparin", ["PO"], ["IV"], "B01AA03", "B01AB01", True, "5mg", "50mg", 0.0),
            ("Levothyroxine", "Liothyronine", ["PO"], ["PO"], "H03AA01", "H03AA02", False, "50mcg", "500mcg", 0.0),
            ("Digoxin", "Digitoxin", ["PO"], ["PO"], "C01AA05", "C01AA04", True, "0.25mg", "2.5mg", 0.0),
            ("Prednisone", "Prednisolone", ["PO"], ["PO"], "H02AB07", "H02AB06", False, "5mg", "50mg", 0.0),
            ("Oxycodone ER", "Oxycodone IR", ["PO"], ["PO"], "N02AA05", "N02AA05", True, "20mg", "20mg", 0.0),
            ("Nifedipine XL", "Nifedipine IR", ["PO"], ["PO"], "C08CA05", "C08CA05", False, "30mg", "30mg", 0.0),
            ("Verapamil SR", "Verapamil IR", ["PO"], ["PO"], "C08DA01", "C08DA01", False, "240mg", "40mg", 0.0),
            ("Panadol", "Banadol", ["PO"], ["PO"], "N02BE01", "N02BE01", False, "500mg", "500mg", 0.0),
            ("Voltaren", "Foltaren", ["PO"], ["PO"], "M01AB05", "M01AB05", False, "50mg", "50mg", 0.0),
        ]
        for args in augmented_positives:
            X_rows.append(self._featurize_sample(*args))
            y_rows.append(1)

        # Deterministic negative samples: unrelated cross-class drugs (same count as positives)
        known_pairs = set(self.registry.pair_by_keys.keys())
        drugs = list(self.registry.drugs.values())
        target_neg = len(y_rows)
        n_drugs = len(drugs)
        step = 17
        neg_added = 0
        seen_neg: set[tuple[str, str]] = set()
        for i in range(n_drugs):
            if neg_added >= target_neg:
                break
            d1 = drugs[i]
            for offset in range(1, n_drugs):
                j = (i + offset * step) % n_drugs
                d2 = drugs[j]
                if i == j:
                    continue
                k1, k2 = d1["name"].lower(), d2["name"].lower()
                pair_key = (min(k1, k2), max(k1, k2))
                if pair_key in seen_neg:
                    continue
                # Ensure unrelated ATC L1 class & not a known LASA pair
                atc1 = (d1["atc"] or "X")[:1]
                atc2 = (d2["atc"] or "Y")[:1]
                if atc1 == atc2:
                    continue
                norm_k = ("".join(c for c in k1 if c.isalnum()), "".join(c for c in k2 if c.isalnum()))
                if norm_k in known_pairs:
                    continue
                # Keep negatives genuinely non-confusable in spelling
                l1_check = compute_layer1(d1["name"], d2["name"], idf_map=self.idf_map)
                if l1_check["levenshtein"] >= 0.58:
                    continue
                X_rows.append(
                    self._featurize_sample(
                        d1["name"],
                        d2["name"],
                        d1["routes"],
                        d2["routes"],
                        d1["atc"],
                        d2["atc"],
                        False,
                    )
                )
                y_rows.append(0)
                seen_neg.add(pair_key)
                neg_added += 1
                break

        # Top up with extra deterministic cross-class pairs if needed
        idx = 0
        while neg_added < target_neg and idx < n_drugs * 4:
            d1 = drugs[idx % n_drugs]
            d2 = drugs[(idx * 7 + 23) % n_drugs]
            idx += 1
            k1, k2 = d1["name"].lower(), d2["name"].lower()
            if k1 == k2 or (min(k1, k2), max(k1, k2)) in seen_neg:
                continue
            if (d1["atc"] or "X")[:1] == (d2["atc"] or "Y")[:1]:
                continue
            l1_check = compute_layer1(d1["name"], d2["name"], idf_map=self.idf_map)
            if l1_check["levenshtein"] >= 0.55:
                continue
            X_rows.append(
                self._featurize_sample(
                    d1["name"], d2["name"], d1["routes"], d2["routes"], d1["atc"], d2["atc"], False
                )
            )
            y_rows.append(0)
            seen_neg.add((min(k1, k2), max(k1, k2)))
            neg_added += 1

        X = np.array(X_rows, dtype=np.float64)
        y = np.array(y_rows, dtype=np.int32)
        return X, y

    def _train(self) -> None:
        X, y = self._build_training_data()
        self.n_samples = int(len(y))
        self.n_positives = int(np.sum(y == 1))
        self.n_negatives = int(np.sum(y == 0))

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

        lr_cv = cross_validate(self.pipeline, X, y, cv=cv, scoring=scoring)
        rf_cv = cross_validate(self.rf_model, X, y, cv=cv, scoring=scoring)

        self.cv_metrics = {
            "model": "LogisticRegression (StandardScaler Pipeline)",
            "folds": 5,
            "samples": self.n_samples,
            "positives": self.n_positives,
            "negatives": self.n_negatives,
            "cv_accuracy": round(float(np.mean(lr_cv["test_accuracy"])) * 100.0, 2),
            "cv_precision": round(float(np.mean(lr_cv["test_precision"])) * 100.0, 2),
            "cv_recall": round(float(np.mean(lr_cv["test_recall"])) * 100.0, 2),
            "cv_f1": round(float(np.mean(lr_cv["test_f1"])) * 100.0, 2),
            "cv_roc_auc": round(float(np.mean(lr_cv["test_roc_auc"])), 4),
            "evidence_badge": EVIDENCE_BADGE_V3,
        }
        self.rf_cv_metrics = {
            "model": "RandomForestClassifier (100 trees, benchmark)",
            "folds": 5,
            "cv_accuracy": round(float(np.mean(rf_cv["test_accuracy"])) * 100.0, 2),
            "cv_f1": round(float(np.mean(rf_cv["test_f1"])) * 100.0, 2),
            "cv_roc_auc": round(float(np.mean(rf_cv["test_roc_auc"])), 4),
        }

        self.pipeline.fit(X, y)
        self.rf_model.fit(X, y)

    def predict_with_shap(self, feature_vector: dict[str, float]) -> dict[str, Any]:
        x_raw = np.array([[float(feature_vector.get(f, 0.0)) for f in FEATURE_NAMES]], dtype=np.float64)
        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]

        z = scaler.transform(x_raw)[0]
        coefs = clf.coef_[0]
        base_logit = float(clf.intercept_[0])
        logit_contribs = coefs * z
        total_logit = base_logit + float(np.sum(logit_contribs))

        base_rate_pct = _sigmoid(base_logit) * 100.0
        ml_prob_pct = _sigmoid(total_logit) * 100.0

        # Exact proportional projection of log-odds contributions onto probability delta
        # so base_rate_pct + sum(contribution_pct) == ml_prob_pct.
        delta_logit = total_logit - base_logit
        delta_prob = ml_prob_pct - base_rate_pct

        items: list[dict[str, Any]] = []
        for i, name in enumerate(FEATURE_NAMES):
            if abs(delta_logit) > 1e-9:
                contrib_pct = float(logit_contribs[i]) * (delta_prob / delta_logit)
            else:
                contrib_pct = 0.0
            en_label, ar_label = FEATURE_LABELS[name]
            items.append(
                {
                    "feature": name,
                    "label_en": en_label,
                    "label_ar": ar_label,
                    "raw_value": round(float(x_raw[0, i]), 4),
                    "contribution_pct": round(contrib_pct, 2),
                    "kind": "feature",
                }
            )

        # Keep most impactful contributions first for clean waterfall readability
        items.sort(key=lambda item: abs(item["contribution_pct"]), reverse=True)

        return {
            "base_rate_pct": round(base_rate_pct, 2),
            "ml_probability_pct": round(ml_prob_pct, 2),
            "shap_contributions": items,
            "model_meta": {
                **self.cv_metrics,
                "rf_benchmark": self.rf_cv_metrics,
                "feature_count": len(FEATURE_NAMES),
            },
        }
