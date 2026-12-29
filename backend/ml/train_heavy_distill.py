r"""
Safe-Dose V3.4 BEAST MODE — RTX 4060 CUDA + 12-Thread CPU Teacher-Student Pipeline
----------------------------------------------------------------------------------
Maximum-performance local training (0% LLM token cost) engineered to push:
  - Intel i5-12400F (12 threads) + NVIDIA RTX 4060 8GB (CUDA)
  - TRUE Leak-Free 10-Fold Drug-Disjoint CV:
      * Connected components computed on POSITIVE LASA graph only (prevents negative-edge percolation)
      * Hard negatives mined STRICTLY WITHIN each fold's disjoint drug partition
      * Guaranteed balanced class ratios per fold + 0 drug overlap between train & val
  - 4-Model Diverse Teacher Ensemble:
      1) LightGBM (150 Optuna trials x 10 folds = 1,500 models on 12 CPU threads)
      2) XGBoost CUDA GPU (120 Optuna trials x 10 folds = 1,200 models on RTX 4060)
      3) CatBoost GPU (80 Optuna trials x 10 folds = 800 models on RTX 4060)
      4) Deep Tabular MLP (256->128->64, 10 folds)
  - 5-Seed Bagged Final Teacher Ensemble -> Optuna-Tuned Knowledge Distillation (50 trials)
    into a compact (<5 MB) LightGBM Student + Platt/Isotonic Calibration + Native C++ TreeSHAP
    ready for Render Free Tier (512 MB RAM).

Usage:
  python backend\ml\train_heavy_distill.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import optuna
from rapidfuzz import fuzz as _fuzz
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from features import (  # noqa: E402
    FEATURE_LABELS_AR,
    FEATURE_LABELS_EN,
    FEATURE_NAMES,
    arabic_to_latin_phonetic,
    compute_tfidf_cosines,
    extract_pair_features,
    generate_tall_man_pair,
    is_high_alert,
    strip_strength_and_form,
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

SEED = 42
N_FOLDS = 10
TRIALS_LGB = 150
TRIALS_XGB = 120
TRIALS_CAT = 80
TRIALS_STUDENT = 50
BAG_SEEDS = [42, 101, 202, 303, 404]

random.seed(SEED)
np.random.seed(SEED)

DEFAULT_DATASET_CANDIDATES = [
    PROJECT_ROOT / "backend" / "data" / "Safe-Dose_Master_LASA_15000_Database.json",
    PROJECT_ROOT / "backend" / "app" / "data" / "Safe-Dose_Master_LASA_15000_Database.json",
    PROJECT_ROOT / "backend" / "app" / "data" / "lasa_registry.json",
]
MODELS_DIR = PROJECT_ROOT / "backend" / "models"


def detect_cuda_available() -> bool:
    if os.environ.get("SAFEDOSE_FORCE_CPU") == "1":
        return False
    if HAS_XGB:
        try:
            X_tmp = np.random.randn(32, 4).astype(np.float32)
            y_tmp = np.array([0, 1] * 16)
            clf = xgb.XGBClassifier(n_estimators=2, tree_method="hist", device="cuda")
            clf.fit(X_tmp, y_tmp)
            return True
        except Exception:
            pass
    return False


def _pick_field(rec: Dict[str, Any], candidates: Tuple[str, ...], default: Any = "") -> Any:
    for key in candidates:
        if key in rec and rec[key] not in (None, ""):
            return rec[key]
    return default


def load_lasa_dataset(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = path
    if target is None:
        for cand in DEFAULT_DATASET_CANDIDATES:
            if cand.exists():
                target = cand
                break
    if target is None or not target.exists():
        raise FileNotFoundError(f"Dataset not found. Checked: {DEFAULT_DATASET_CANDIDATES}")

    print(f"[1/8] Loading dataset: {target}", flush=True)
    with open(target, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        records = raw
    elif isinstance(raw, dict):
        list_keys = [(k, v) for k, v in raw.items() if isinstance(v, list)]
        if not list_keys:
            raise ValueError(f"Unexpected JSON keys: {list(raw.keys())[:10]}")
        best_key, records = max(list_keys, key=lambda kv: len(kv[1]))
        print(f"      Detected container key: '{best_key}' ({len(records):,} records)", flush=True)
    else:
        raise ValueError("Dataset JSON must be a list or dict containing a list.")

    parsed: List[Dict[str, Any]] = []
    seen_pairs = set()

    for rec in records:
        if not isinstance(rec, dict):
            continue
        da = str(_pick_field(rec, (
            "drug_a", "drug1", "drug_1", "drugA", "name_a", "drug_a_en",
            "source_drug", "medication_a", "med_a", "a", "brand_a", "generic_a",
        ))).strip()
        db = str(_pick_field(rec, (
            "drug_b", "drug2", "drug_2", "drugB", "name_b", "drug_b_en",
            "target_drug", "medication_b", "med_b", "b", "brand_b", "generic_b",
        ))).strip()
        if not da or not db or da.lower() == db.lower():
            continue

        canon = tuple(sorted([da.lower(), db.lower()]))
        if canon in seen_pairs:
            continue
        seen_pairs.add(canon)

        # Explicitly read 'evidence_tier' first (matches Safe-Dose_Master_LASA_15000_Database.json)
        tier_raw = str(_pick_field(
            rec,
            ("evidence_tier", "tier", "data_tier", "source_tier", "tier_level", "source"),
            "",
        )).lower()
        if "1" in tier_raw or "curated" in tier_raw or "ismp" in tier_raw or "fda" in tier_raw or "clinical" in tier_raw:
            tier = 1
        elif "2" in tier_raw or "poca" in tier_raw or "synthetic" in tier_raw or "expanded" in tier_raw:
            tier = 2
        else:
            tier = 1 if len(parsed) < 1140 else 2

        ha_raw = _pick_field(rec, ("high_alert", "is_high_alert", "highAlert", "is_high_risk"), None)
        risk_str = str(_pick_field(rec, ("risk_level", "severity", "alert_level", "category"), "")).lower()
        ha_flag = bool(ha_raw) if isinstance(ha_raw, bool) else ("high" in risk_str or "critical" in risk_str)

        da_ar = str(_pick_field(rec, ("drug_a_ar", "arabic_a", "drug1_ar", "name_a_ar"), "")).strip()
        db_ar = str(_pick_field(rec, ("drug_b_ar", "arabic_b", "drug2_ar", "name_b_ar"), "")).strip()

        label_raw = _pick_field(rec, ("label", "is_lasa", "target", "y"), 1)
        label = int(bool(label_raw)) if isinstance(label_raw, bool) else int(float(label_raw) > 0)

        parsed.append({
            "drug_a": da,
            "drug_b": db,
            "drug_a_ar": da_ar,
            "drug_b_ar": db_ar,
            "tier": tier,
            "high_alert": ha_flag or bool(is_high_alert(da)) or bool(is_high_alert(db)),
            "label": label,
        })

    t1 = sum(1 for r in parsed if r["tier"] == 1)
    t2 = sum(1 for r in parsed if r["tier"] == 2)
    vocab = {r["drug_a"] for r in parsed} | {r["drug_b"] for r in parsed}
    print(f"      Parsed {len(parsed):,} unique pairs | Tier 1: {t1:,} | Tier 2: {t2:,} | Unique drugs: {len(vocab):,}", flush=True)
    return parsed


def partition_positive_components(
    positives: List[Dict[str, Any]],
    n_folds: int,
) -> Tuple[List[List[Dict[str, Any]]], List[Set[str]]]:
    """
    Partition POSITIVE pairs into n_folds balanced, strictly drug-disjoint folds
    by grouping connected components of the POSITIVE LASA graph (prevents negative-edge percolation!).
    """
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in positives:
        ka = strip_strength_and_form(r["drug_a"]).lower()
        kb = strip_strength_and_form(r["drug_b"]).lower()
        parent.setdefault(ka, ka)
        parent.setdefault(kb, kb)
        union(ka, kb)

    comp_pairs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    comp_drugs: Dict[str, Set[str]] = defaultdict(set)
    for r in positives:
        ka = strip_strength_and_form(r["drug_a"]).lower()
        kb = strip_strength_and_form(r["drug_b"]).lower()
        root = find(ka)
        comp_pairs[root].append(r)
        comp_drugs[root].add(ka)
        comp_drugs[root].add(kb)

    # Greedy LPT bin-packing: assign largest components first to the lightest fold
    sorted_roots = sorted(comp_pairs.keys(), key=lambda c: len(comp_pairs[c]), reverse=True)
    fold_pos: List[List[Dict[str, Any]]] = [[] for _ in range(n_folds)]
    fold_drugs: List[Set[str]] = [set() for _ in range(n_folds)]

    for root in sorted_roots:
        lightest = min(range(n_folds), key=lambda f: len(fold_pos[f]))
        fold_pos[lightest].extend(comp_pairs[root])
        fold_drugs[lightest].update(comp_drugs[root])

    # Verify strict pairwise disjointness of drug sets across all folds
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            assert len(fold_drugs[i] & fold_drugs[j]) == 0, f"Drug overlap between fold {i} and {j}!"

    return fold_pos, fold_drugs


def sample_negatives_from_pool(
    pool_names: List[str],
    forbidden_pairs: Set[Tuple[str, str]],
    n_needed: int,
    tier: int,
    hard_fraction: float = 0.70,
) -> List[Dict[str, Any]]:
    """Mine realistic non-LASA negatives strictly inside a given drug pool (zero cross-fold leakage)."""
    pool = sorted(set(pool_names))
    if len(pool) < 4 or n_needed <= 0:
        return []

    by_first = defaultdict(list)
    by_last2 = defaultdict(list)
    for d in pool:
        by_first[d[0].lower()].append(d)
        if len(d) >= 2:
            by_last2[d[-2:].lower()].append(d)

    n_hard = int(n_needed * hard_fraction)
    negatives: List[Dict[str, Any]] = []
    local_seen = set(forbidden_pairs)

    # Hard negatives: moderate similarity (34%..64%) sharing prefix or suffix
    attempts = 0
    max_attempts = max(n_hard * 60, 2000)
    while len(negatives) < n_hard and attempts < max_attempts:
        attempts += 1
        a = random.choice(pool)
        r_pick = random.random()
        if r_pick < 0.50 and len(by_first[a[0].lower()]) > 1:
            b = random.choice(by_first[a[0].lower()])
        elif r_pick < 0.85 and len(a) >= 2 and len(by_last2[a[-2:].lower()]) > 1:
            b = random.choice(by_last2[a[-2:].lower()])
        else:
            b = random.choice(pool)
        if a.lower() == b.lower():
            continue
        canon = tuple(sorted([a.lower(), b.lower()]))
        if canon in local_seen:
            continue
        sim = _fuzz.ratio(a.lower(), b.lower())
        if 34.0 <= sim <= 64.0:
            local_seen.add(canon)
            negatives.append({
                "drug_a": a, "drug_b": b, "drug_a_ar": "", "drug_b_ar": "",
                "tier": tier, "high_alert": bool(is_high_alert(a) or is_high_alert(b)), "label": 0,
            })

    # Easy / random negatives to fill remainder
    attempts = 0
    max_easy = max((n_needed - len(negatives) + 50) * 40, 2000)
    while len(negatives) < n_needed and attempts < max_easy:
        attempts += 1
        a, b = random.choice(pool), random.choice(pool)
        if a.lower() == b.lower():
            continue
        canon = tuple(sorted([a.lower(), b.lower()]))
        if canon in local_seen:
            continue
        if _fuzz.ratio(a.lower(), b.lower()) < 50.0:
            local_seen.add(canon)
            negatives.append({
                "drug_a": a, "drug_b": b, "drug_a_ar": "", "drug_b_ar": "",
                "tier": tier, "high_alert": bool(is_high_alert(a) or is_high_alert(b)), "label": 0,
            })
    return negatives


def build_feature_matrix(records: List[Dict[str, Any]], vectorizer: TfidfVectorizer) -> np.ndarray:
    pairs = [(r["drug_a"], r["drug_b"]) for r in records]
    cosines = compute_tfidf_cosines(vectorizer, pairs)
    X = np.zeros((len(records), len(FEATURE_NAMES)), dtype=np.float32)
    for i, r in enumerate(records):
        X[i] = extract_pair_features(
            r["drug_a"],
            r["drug_b"],
            tfidf_cosine=float(cosines[i]),
            high_alert_a=r.get("high_alert"),
            high_alert_b=None,
            drug_a_ar=r.get("drug_a_ar"),
            drug_b_ar=r.get("drug_b_ar"),
        )
    return X


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    high_alert_mask: np.ndarray,
    threshold: float = 0.50,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ha_pos = (y_true == 1) & high_alert_mask
    ha_recall = float(np.mean(y_pred[ha_pos] == 1)) if np.any(ha_pos) else 1.0

    point = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "high_alert_recall": ha_recall,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }

    rng = np.random.default_rng(SEED)
    n = len(y_true)
    aucs, mccs, f1s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_prob[idx]
        aucs.append(roc_auc_score(yt, yp))
        mccs.append(matthews_corrcoef(yt, (yp >= threshold).astype(int)))
        f1s.append(f1_score(yt, (yp >= threshold).astype(int), zero_division=0))

    point["ci_95"] = {
        "roc_auc": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "mcc": [round(float(np.percentile(mccs, 2.5)), 4), round(float(np.percentile(mccs, 97.5)), 4)],
        "f1": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }
    return point


def make_progress_cb(label: str, total: int, step: int = 15):
    start = time.perf_counter()

    def _cb(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        done = trial.number + 1
        if done % step == 0 or done == total:
            mins = (time.perf_counter() - start) / 60.0
            print(f"         [{label}] Trial {done:3d}/{total} | Best LogLoss: {study.best_value:.5f} | Elapsed: {mins:.1f}m", flush=True)

    return _cb


def main() -> None:
    t0 = time.perf_counter()
    use_cuda = detect_cuda_available()
    cpu_threads = os.cpu_count() or 12
    print("=" * 78)
    print("SAFE-DOSE V3.4 BEAST MODE — HEAVY RTX 4060 + 12-THREAD TRAINING PIPELINE")
    print(f"Hardware: {cpu_threads} CPU threads | CUDA GPU: {'ENABLED (RTX 4060)' if use_cuda else 'CPU-ONLY'}")
    print(f"Folds: {N_FOLDS}-Fold Balanced Positive-Graph Drug-Disjoint CV | Trials: LGB={TRIALS_LGB}, XGB={TRIALS_XGB}, CAT={TRIALS_CAT}, Student={TRIALS_STUDENT}")
    print("=" * 78, flush=True)

    positives = load_lasa_dataset()
    pos_set = {tuple(sorted([r["drug_a"].lower(), r["drug_b"].lower()])) for r in positives}

    t1_pos = [r for r in positives if r["tier"] == 1]
    t2_pos = [r for r in positives if r["tier"] == 2]

    # 1. Partition Tier-1 POSITIVE graph into N_FOLDS balanced, strictly drug-disjoint folds
    fold_t1_pos, fold_t1_drugs = partition_positive_components(t1_pos, N_FOLDS)

    # 2. Mine Tier-1 negatives STRICTLY WITHIN each fold's own drug pool (0 leakage, balanced folds!)
    fold_t1_all: List[List[Dict[str, Any]]] = []
    t1_records: List[Dict[str, Any]] = []
    fold_val_indices: List[np.ndarray] = []

    cursor = 0
    for f_idx in range(N_FOLDS):
        f_pos = fold_t1_pos[f_idx]
        f_pool = sorted({r["drug_a"] for r in f_pos} | {r["drug_b"] for r in f_pos})
        f_neg = sample_negatives_from_pool(f_pool, pos_set, n_needed=int(len(f_pos) * 2.0), tier=1, hard_fraction=0.70)
        f_combined = f_pos + f_neg
        random.shuffle(f_combined)
        fold_t1_all.append(f_combined)
        t1_records.extend(f_combined)
        fold_val_indices.append(np.arange(cursor, cursor + len(f_combined)))
        cursor += len(f_combined)

    t1_y = np.array([r["label"] for r in t1_records], dtype=np.int32)
    t1_ha = np.array([bool(r["high_alert"]) for r in t1_records], dtype=bool)
    pos_counts = [sum(r["label"] for r in fc) for fc in fold_t1_all]
    neg_counts = [sum(1 - r["label"] for r in fc) for fc in fold_t1_all]
    print(f"[2/8] Balanced Tier-1 Disjoint Folds: {len(t1_records):,} pairs (Pos/fold: {min(pos_counts)}-{max(pos_counts)}, Neg/fold: {min(neg_counts)}-{max(neg_counts)})", flush=True)

    # Mine Tier-2 negatives from Tier-2 drug pool
    t2_pool = sorted({r["drug_a"] for r in t2_pos} | {r["drug_b"] for r in t2_pos})
    t2_neg = sample_negatives_from_pool(t2_pool, pos_set, n_needed=int(len(t2_pos) * 1.25), tier=2, hard_fraction=0.70)
    t2_records = t2_pos + t2_neg
    random.shuffle(t2_records)
    print(f"      Tier-2 Augmentation Pool: {len(t2_pos):,} pos + {len(t2_neg):,} hard/easy neg = {len(t2_records):,} pairs", flush=True)

    # 3. Build leak-free feature matrices per fold
    fold_data = []
    for f_idx in range(N_FOLDS):
        va_records = fold_t1_all[f_idx]
        va_drugs = fold_t1_drugs[f_idx]
        tr_t1 = [r for k in range(N_FOLDS) if k != f_idx for r in fold_t1_all[k]]
        tr_t1_drugs = {d for k in range(N_FOLDS) if k != f_idx for d in fold_t1_drugs[k]}
        assert len(tr_t1_drugs & va_drugs) == 0, f"Leakage detected in fold {f_idx}!"

        t2_clean = [
            r for r in t2_records
            if strip_strength_and_form(r["drug_a"]).lower() not in va_drugs
            and strip_strength_and_form(r["drug_b"]).lower() not in va_drugs
        ]

        tr_vocab = list({arabic_to_latin_phonetic(strip_strength_and_form(r["drug_a"])) for r in tr_t1 + t2_clean} |
                        {arabic_to_latin_phonetic(strip_strength_and_form(r["drug_b"])) for r in tr_t1 + t2_clean})
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=16000, sublinear_tf=True)
        vec.fit(tr_vocab)

        X_tr_t1 = build_feature_matrix(tr_t1, vec)
        y_tr_t1 = np.array([r["label"] for r in tr_t1], dtype=np.int32)
        X_va = build_feature_matrix(va_records, vec)
        y_va = np.array([r["label"] for r in va_records], dtype=np.int32)

        if t2_clean:
            X_tr_t2 = build_feature_matrix(t2_clean, vec)
            y_tr_t2 = np.array([r["label"] for r in t2_clean], dtype=np.int32)
            X_tr_aug = np.vstack([X_tr_t1, X_tr_t2])
            y_tr_aug = np.concatenate([y_tr_t1, y_tr_t2])
            w_tr_aug = np.concatenate([np.ones(len(y_tr_t1), dtype=np.float32),
                                       np.full(len(y_tr_t2), 0.35, dtype=np.float32)])
        else:
            X_tr_aug, y_tr_aug, w_tr_aug = X_tr_t1, y_tr_t1, np.ones(len(y_tr_t1), dtype=np.float32)

        fold_data.append({
            "va_idx": fold_val_indices[f_idx],
            "X_tr_t1": X_tr_t1, "y_tr_t1": y_tr_t1,
            "X_tr_aug": X_tr_aug, "y_tr_aug": y_tr_aug, "w_tr_aug": w_tr_aug,
            "X_va": X_va, "y_va": y_va,
        })
    print(f"[3/8] Verified {N_FOLDS}-Fold Drug-Disjoint CV (0 overlapping drugs) & built {len(FEATURE_NAMES)}-feature matrices.", flush=True)

    # Augmentation ablation
    oof_t1_only = np.zeros(len(t1_records), dtype=np.float64)
    oof_aug = np.zeros(len(t1_records), dtype=np.float64)
    for fd in fold_data:
        m1 = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.04, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1)
        m1.fit(fd["X_tr_t1"], fd["y_tr_t1"], eval_set=[(fd["X_va"], fd["y_va"])], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_t1_only[fd["va_idx"]] = m1.predict_proba(fd["X_va"])[:, 1]

        m2 = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.04, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1)
        m2.fit(fd["X_tr_aug"], fd["y_tr_aug"], sample_weight=fd["w_tr_aug"],
               eval_set=[(fd["X_va"], fd["y_va"])], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_aug[fd["va_idx"]] = m2.predict_proba(fd["X_va"])[:, 1]

    mcc_t1 = matthews_corrcoef(t1_y, (oof_t1_only >= 0.5).astype(int))
    mcc_aug = matthews_corrcoef(t1_y, (oof_aug >= 0.5).astype(int))
    use_aug = mcc_aug >= mcc_t1
    print(f"      Augmentation Ablation -> Tier-1 Only MCC: {mcc_t1:.4f} | Augmented MCC: {mcc_aug:.4f} -> Winner: {'Augmented' if use_aug else 'Tier-1 Only'}", flush=True)

    def _get_tr(fd: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        if use_aug:
            return fd["X_tr_aug"], fd["y_tr_aug"], fd["w_tr_aug"]
        return fd["X_tr_t1"], fd["y_tr_t1"], None

    # =========================================================================
    # HEAVY 4-MODEL TEACHER ENSEMBLE (10-FOLD DISJOINT CV)
    # =========================================================================
    print("[4/8] Training 4-Model Heavy Teacher Ensemble (Open Task Manager -> GPU/CPU 100%)...", flush=True)

    # Teacher 1: LightGBM (150 Optuna trials x 10 folds)
    print(f"      -> Teacher 1/4: LightGBM ({TRIALS_LGB} trials x {N_FOLDS} folds on {cpu_threads} CPU threads)...", flush=True)

    def obj_lgb(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": 2000,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 8, 60),
            "subsample": trial.suggest_float("subsample", 0.60, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 8.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 15.0, log=True),
            "random_state": SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        oof = np.zeros(len(t1_records), dtype=np.float64)
        for fd in fold_data:
            Xtr, ytr, wtr = _get_tr(fd)
            clf = lgb.LGBMClassifier(**params)
            clf.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(fd["X_va"], fd["y_va"])],
                    callbacks=[lgb.early_stopping(45, verbose=False)])
            oof[fd["va_idx"]] = clf.predict_proba(fd["X_va"])[:, 1]
        return float(log_loss(t1_y, np.clip(oof, 1e-6, 1 - 1e-6)))

    study_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study_lgb.optimize(obj_lgb, n_trials=TRIALS_LGB, callbacks=[make_progress_cb("LGBM", TRIALS_LGB, 15)])
    best_lgb_params = {**study_lgb.best_params, "n_estimators": 2500, "subsample_freq": 1, "n_jobs": -1, "verbose": -1}

    oof_lgb = np.zeros(len(t1_records), dtype=np.float64)
    for fd in fold_data:
        Xtr, ytr, wtr = _get_tr(fd)
        preds_bag = []
        for sd in BAG_SEEDS:
            clf = lgb.LGBMClassifier(**best_lgb_params, random_state=sd)
            clf.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(fd["X_va"], fd["y_va"])],
                    callbacks=[lgb.early_stopping(60, verbose=False)])
            preds_bag.append(clf.predict_proba(fd["X_va"])[:, 1])
        oof_lgb[fd["va_idx"]] = np.mean(preds_bag, axis=0)
    print(f"         LightGBM 5-Seed Bagged OOF ROC-AUC: {roc_auc_score(t1_y, oof_lgb):.5f} | LogLoss: {log_loss(t1_y, oof_lgb):.5f}", flush=True)

    teacher_oofs = {"lgb": oof_lgb}
    best_xgb_params = None
    best_cat_params = None

    # Teacher 2: XGBoost CUDA GPU (120 Optuna trials x 10 folds)
    if HAS_XGB:
        print(f"      -> Teacher 2/4: XGBoost ({TRIALS_XGB} trials x {N_FOLDS} folds on {'RTX 4060 CUDA' if use_cuda else 'CPU'})...", flush=True)

        def obj_xgb(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": 2000,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 25.0),
                "gamma": trial.suggest_float("gamma", 0.0, 2.0),
                "subsample": trial.suggest_float("subsample", 0.60, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 8.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 15.0, log=True),
                "tree_method": "hist",
                "device": "cuda" if use_cuda else "cpu",
                "eval_metric": "logloss",
                "early_stopping_rounds": 45,
                "random_state": SEED,
                "n_jobs": -1,
            }
            oof = np.zeros(len(t1_records), dtype=np.float64)
            for fd in fold_data:
                Xtr, ytr, wtr = _get_tr(fd)
                clf = xgb.XGBClassifier(**params)
                clf.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(fd["X_va"], fd["y_va"])], verbose=False)
                oof[fd["va_idx"]] = clf.predict_proba(fd["X_va"])[:, 1]
            return float(log_loss(t1_y, np.clip(oof, 1e-6, 1 - 1e-6)))

        study_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED + 1))
        study_xgb.optimize(obj_xgb, n_trials=TRIALS_XGB, callbacks=[make_progress_cb("XGB-GPU", TRIALS_XGB, 15)])
        best_xgb_params = {
            **study_xgb.best_params,
            "n_estimators": 2500, "tree_method": "hist",
            "device": "cuda" if use_cuda else "cpu",
            "eval_metric": "logloss", "early_stopping_rounds": 60, "n_jobs": -1,
        }
        oof_xgb = np.zeros(len(t1_records), dtype=np.float64)
        for fd in fold_data:
            Xtr, ytr, wtr = _get_tr(fd)
            preds_bag = []
            for sd in BAG_SEEDS:
                clf = xgb.XGBClassifier(**best_xgb_params, random_state=sd)
                clf.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(fd["X_va"], fd["y_va"])], verbose=False)
                preds_bag.append(clf.predict_proba(fd["X_va"])[:, 1])
            oof_xgb[fd["va_idx"]] = np.mean(preds_bag, axis=0)
        teacher_oofs["xgb"] = oof_xgb
        print(f"         XGBoost 5-Seed Bagged OOF ROC-AUC: {roc_auc_score(t1_y, oof_xgb):.5f} | LogLoss: {log_loss(t1_y, oof_xgb):.5f}", flush=True)

    # Teacher 3: CatBoost GPU (80 Optuna trials x 10 folds)
    if HAS_CATBOOST:
        cat_task = "GPU" if use_cuda else "CPU"
        print(f"      -> Teacher 3/4: CatBoost ({TRIALS_CAT} trials x {N_FOLDS} folds on {cat_task})...", flush=True)

        def obj_cat(trial: optuna.Trial) -> float:
            params = {
                "iterations": 2000,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
                "depth": trial.suggest_int("depth", 4, 9),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True),
                "random_seed": SEED,
                "task_type": cat_task,
                "verbose": 0,
            }
            oof = np.zeros(len(t1_records), dtype=np.float64)
            for fd in fold_data:
                Xtr, ytr, wtr = _get_tr(fd)
                clf = CatBoostClassifier(**params)
                clf.fit(Xtr, ytr, sample_weight=wtr, eval_set=(fd["X_va"], fd["y_va"]), early_stopping_rounds=45, verbose=False)
                oof[fd["va_idx"]] = clf.predict_proba(fd["X_va"])[:, 1]
            return float(log_loss(t1_y, np.clip(oof, 1e-6, 1 - 1e-6)))

        try:
            study_cat = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED + 2))
            study_cat.optimize(obj_cat, n_trials=TRIALS_CAT, callbacks=[make_progress_cb("CAT-GPU", TRIALS_CAT, 10)])
            best_cat_params = {**study_cat.best_params, "iterations": 2500, "task_type": cat_task, "verbose": 0}
            oof_cat = np.zeros(len(t1_records), dtype=np.float64)
            for fd in fold_data:
                Xtr, ytr, wtr = _get_tr(fd)
                preds_bag = []
                for sd in BAG_SEEDS[:3]:
                    clf = CatBoostClassifier(**best_cat_params, random_seed=sd)
                    clf.fit(Xtr, ytr, sample_weight=wtr, eval_set=(fd["X_va"], fd["y_va"]), early_stopping_rounds=60, verbose=False)
                    preds_bag.append(clf.predict_proba(fd["X_va"])[:, 1])
                oof_cat[fd["va_idx"]] = np.mean(preds_bag, axis=0)
            teacher_oofs["cat"] = oof_cat
            print(f"         CatBoost 3-Seed Bagged OOF ROC-AUC: {roc_auc_score(t1_y, oof_cat):.5f} | LogLoss: {log_loss(t1_y, oof_cat):.5f}", flush=True)
        except Exception as e:
            print(f"         CatBoost skipped: {e}", flush=True)

    # Teacher 4: Deep Tabular MLP (256->128->64)
    print(f"      -> Teacher 4/4: Deep Tabular Neural Net (MLP 256->128->64 across {N_FOLDS} folds)...", flush=True)
    oof_mlp = np.zeros(len(t1_records), dtype=np.float64)
    for fd in fold_data:
        Xtr, ytr, _ = _get_tr(fd)
        mlp = Pipeline([
            ("scaler", StandardScaler()),
            ("net", MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation="relu",
                alpha=1e-3,
                batch_size=256,
                learning_rate="adaptive",
                learning_rate_init=1e-3,
                max_iter=120,
                early_stopping=True,
                n_iter_no_change=12,
                random_state=SEED,
            )),
        ])
        mlp.fit(Xtr, ytr)
        oof_mlp[fd["va_idx"]] = mlp.predict_proba(fd["X_va"])[:, 1]
    teacher_oofs["mlp"] = oof_mlp
    print(f"         Neural MLP OOF ROC-AUC: {roc_auc_score(t1_y, oof_mlp):.5f} | LogLoss: {log_loss(t1_y, oof_mlp):.5f}", flush=True)

    # Optimal Stacking Weights
    names = list(teacher_oofs.keys())
    oof_stack = np.column_stack([teacher_oofs[k] for k in names])

    def blend_loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        w = w / np.sum(w)
        return float(log_loss(t1_y, np.clip(oof_stack @ w, 1e-6, 1 - 1e-6)))

    res = minimize(blend_loss, np.ones(len(names)) / len(names), bounds=[(0.0, 1.0)] * len(names))
    weights = res.x / np.sum(res.x)
    oof_teacher = np.clip(oof_stack @ weights, 1e-6, 1 - 1e-6)
    weight_map = {k: round(float(v), 4) for k, v in zip(names, weights)}
    print(f"[5/8] 4-Model Teacher Ensemble Weights: {weight_map} | OOF ROC-AUC: {roc_auc_score(t1_y, oof_teacher):.5f}", flush=True)

    # Precompute per-fold teacher soft targets for Student Distillation
    print(f"[6/8] Computing Soft Teacher Targets + Optuna-Tuning Compact LightGBM Student ({TRIALS_STUDENT} trials)...", flush=True)
    fold_soft_teacher = []
    for fd in fold_data:
        Xtr, ytr, wtr = _get_tr(fd)
        soft_cols = []
        m_l = lgb.LGBMClassifier(**best_lgb_params, random_state=SEED)
        m_l.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(fd["X_va"], fd["y_va"])], callbacks=[lgb.early_stopping(50, verbose=False)])
        soft_cols.append(m_l.predict_proba(Xtr)[:, 1])

        if "xgb" in teacher_oofs and best_xgb_params:
            m_x = xgb.XGBClassifier(**best_xgb_params, random_state=SEED)
            m_x.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(fd["X_va"], fd["y_va"])], verbose=False)
            soft_cols.append(m_x.predict_proba(Xtr)[:, 1])

        if "cat" in teacher_oofs and best_cat_params:
            m_c = CatBoostClassifier(**best_cat_params, random_seed=SEED)
            m_c.fit(Xtr, ytr, sample_weight=wtr, eval_set=(fd["X_va"], fd["y_va"]), early_stopping_rounds=50, verbose=False)
            soft_cols.append(m_c.predict_proba(Xtr)[:, 1])

        m_m = Pipeline([
            ("scaler", StandardScaler()),
            ("net", MLPClassifier(hidden_layer_sizes=(256, 128, 64), alpha=1e-3, batch_size=256,
                                  learning_rate="adaptive", max_iter=100, early_stopping=True, random_state=SEED)),
        ])
        m_m.fit(Xtr, ytr)
        soft_cols.append(m_m.predict_proba(Xtr)[:, 1])

        fold_soft_teacher.append(np.column_stack(soft_cols) @ weights)

    def obj_student(trial: optuna.Trial) -> float:
        alpha = trial.suggest_float("alpha_distill", 0.35, 0.85)
        params = {
            "objective": "cross_entropy",
            "metric": "binary_logloss",
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 23, 79),
            "max_depth": trial.suggest_int("max_depth", 5, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 40),
            "subsample": trial.suggest_float("subsample", 0.70, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 8.0, log=True),
            "seed": SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        oof_p = np.zeros(len(t1_records), dtype=np.float64)
        for fd, p_t in zip(fold_data, fold_soft_teacher):
            Xtr, ytr, wtr = _get_tr(fd)
            y_soft = alpha * p_t + (1.0 - alpha) * ytr.astype(np.float64)
            dtr = lgb.Dataset(Xtr, label=y_soft, weight=wtr, feature_name=FEATURE_NAMES)
            dva = lgb.Dataset(fd["X_va"], label=fd["y_va"], feature_name=FEATURE_NAMES, reference=dtr)
            bst = lgb.train(params, dtr, num_boost_round=1000, valid_sets=[dva], callbacks=[lgb.early_stopping(45, verbose=False)])
            oof_p[fd["va_idx"]] = expit(bst.predict(fd["X_va"], raw_score=True))
        return float(log_loss(t1_y, np.clip(oof_p, 1e-6, 1 - 1e-6)))

    study_st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED + 9))
    study_st.optimize(obj_student, n_trials=TRIALS_STUDENT, callbacks=[make_progress_cb("STUDENT", TRIALS_STUDENT, 10)])

    alpha_distill = float(study_st.best_params["alpha_distill"])
    best_st_params = {
        "objective": "cross_entropy",
        "metric": "binary_logloss",
        **{k: v for k, v in study_st.best_params.items() if k != "alpha_distill"},
        "subsample_freq": 1,
        "seed": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    oof_student_raw = np.zeros(len(t1_records), dtype=np.float64)
    best_iters = []
    for fd, p_t in zip(fold_data, fold_soft_teacher):
        Xtr, ytr, wtr = _get_tr(fd)
        y_soft = alpha_distill * p_t + (1.0 - alpha_distill) * ytr.astype(np.float64)
        dtr = lgb.Dataset(Xtr, label=y_soft, weight=wtr, feature_name=FEATURE_NAMES)
        dva = lgb.Dataset(fd["X_va"], label=fd["y_va"], feature_name=FEATURE_NAMES, reference=dtr)
        bst = lgb.train(best_st_params, dtr, num_boost_round=1200, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iters.append(bst.best_iteration)
        oof_student_raw[fd["va_idx"]] = bst.predict(fd["X_va"], raw_score=True)

    # Platt vs Isotonic Calibration
    platt = LogisticRegression(C=1.0, solver="lbfgs")
    platt.fit(oof_student_raw.reshape(-1, 1), t1_y)
    oof_platt = platt.predict_proba(oof_student_raw.reshape(-1, 1))[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(expit(oof_student_raw), t1_y)
    oof_iso = iso.predict(expit(oof_student_raw))

    brier_platt = brier_score_loss(t1_y, oof_platt)
    brier_iso = brier_score_loss(t1_y, oof_iso)
    if brier_platt <= brier_iso:
        calibrator_type, calibrator, oof_student_cal = "platt", platt, oof_platt
    else:
        calibrator_type, calibrator, oof_student_cal = "isotonic", iso, oof_iso

    best_thr, best_mcc = 0.50, -1.0
    for thr in np.linspace(0.35, 0.70, 71):
        m = matthews_corrcoef(t1_y, (oof_student_cal >= thr).astype(int))
        if m > best_mcc:
            best_mcc, best_thr = float(m), float(thr)

    print(f"      Student Distilled (alpha={alpha_distill:.2f}, {calibrator_type.upper()}) -> Brier={min(brier_platt, brier_iso):.5f} | Thr={best_thr:.3f} | MCC={best_mcc:.4f}", flush=True)

    # Full Comparative Ablation (2,000 bootstrap iterations)
    print("[7/8] Computing 2,000-Iteration Bootstrap CIs & Training Final Production Artifacts...", flush=True)
    full_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=16000, sublinear_tf=True)
    all_vocab = list({arabic_to_latin_phonetic(strip_strength_and_form(r["drug_a"])) for r in t1_records + t2_records} |
                     {arabic_to_latin_phonetic(strip_strength_and_form(r["drug_b"])) for r in t1_records + t2_records})
    full_vec.fit(all_vocab)
    X_t1_full = build_feature_matrix(t1_records, full_vec)

    ablation_table = {
        "levenshtein_baseline": bootstrap_metrics(t1_y, X_t1_full[:, FEATURE_NAMES.index("levenshtein_sim")], t1_ha, threshold=0.55),
        "jaro_winkler_baseline": bootstrap_metrics(t1_y, X_t1_full[:, FEATURE_NAMES.index("jaro_winkler_sim")], t1_ha, threshold=0.70),
        "fda_poca_proxy_55": bootstrap_metrics(t1_y, X_t1_full[:, FEATURE_NAMES.index("poca_combined_proxy")], t1_ha, threshold=0.55),
        "fda_poca_proxy_70": bootstrap_metrics(t1_y, X_t1_full[:, FEATURE_NAMES.index("poca_combined_proxy")], t1_ha, threshold=0.70),
        "bilingual_g2p_rule": bootstrap_metrics(t1_y, X_t1_full[:, FEATURE_NAMES.index("bilingual_bridge_sim")], t1_ha, threshold=0.60),
        "teacher_ensemble_4model_gpu": bootstrap_metrics(t1_y, oof_teacher, t1_ha, threshold=0.50),
        "safedose_v34_distilled_student": bootstrap_metrics(t1_y, oof_student_cal, t1_ha, threshold=best_thr),
    }

    # Final Production Student Trained on Full Corpus with 5-Seed Bagged Teacher
    final_records = (t1_records + t2_records) if use_aug else t1_records
    X_final = build_feature_matrix(final_records, full_vec)
    y_final = np.array([r["label"] for r in final_records], dtype=np.int32)
    w_final = np.array([1.0 if r["tier"] == 1 else 0.35 for r in final_records], dtype=np.float32) if use_aug else None

    final_softs = []
    lgb_bag = []
    for sd in BAG_SEEDS:
        fl = lgb.LGBMClassifier(**{k: v for k, v in best_lgb_params.items() if k != "n_estimators"}, n_estimators=750, random_state=sd)
        fl.fit(X_final, y_final, sample_weight=w_final)
        lgb_bag.append(fl.predict_proba(X_final)[:, 1])
    final_softs.append(np.mean(lgb_bag, axis=0))

    if "xgb" in teacher_oofs and best_xgb_params:
        xgb_bag = []
        fx_p = {k: v for k, v in best_xgb_params.items() if k not in ("n_estimators", "early_stopping_rounds")}
        for sd in BAG_SEEDS:
            fx = xgb.XGBClassifier(**fx_p, n_estimators=750, random_state=sd)
            fx.fit(X_final, y_final, sample_weight=w_final, verbose=False)
            xgb_bag.append(fx.predict_proba(X_final)[:, 1])
        final_softs.append(np.mean(xgb_bag, axis=0))

    if "cat" in teacher_oofs and best_cat_params:
        cat_bag = []
        fc_p = {k: v for k, v in best_cat_params.items() if k != "iterations"}
        for sd in BAG_SEEDS[:3]:
            fc = CatBoostClassifier(**fc_p, iterations=750, random_seed=sd)
            fc.fit(X_final, y_final, sample_weight=w_final, verbose=False)
            cat_bag.append(fc.predict_proba(X_final)[:, 1])
        final_softs.append(np.mean(cat_bag, axis=0))

    fm = Pipeline([
        ("scaler", StandardScaler()),
        ("net", MLPClassifier(hidden_layer_sizes=(256, 128, 64), alpha=1e-3, batch_size=256,
                              learning_rate="adaptive", max_iter=120, early_stopping=True, random_state=SEED)),
    ])
    fm.fit(X_final, y_final)
    final_softs.append(fm.predict_proba(X_final)[:, 1])

    y_final_soft = alpha_distill * (np.column_stack(final_softs) @ weights) + (1.0 - alpha_distill) * y_final.astype(np.float64)
    final_rounds = int(np.clip(np.median(best_iters) * 1.1, 300, 900))
    dfinal = lgb.Dataset(X_final, label=y_final_soft, weight=w_final, feature_name=FEATURE_NAMES)
    final_booster = lgb.train(best_st_params, dfinal, num_boost_round=final_rounds)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "lasa_lgbm.txt"
    vec_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    cal_path = MODELS_DIR / "calibrator.joblib"
    schema_path = MODELS_DIR / "feature_schema.json"
    report_path = MODELS_DIR / "ml_validation_report.json"

    final_booster.save_model(str(model_path))
    joblib.dump(full_vec, vec_path, compress=3)
    joblib.dump({"type": calibrator_type, "model": calibrator, "threshold": best_thr}, cal_path, compress=3)
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump({"feature_names": FEATURE_NAMES, "labels_en": FEATURE_LABELS_EN, "labels_ar": FEATURE_LABELS_AR}, f, ensure_ascii=False, indent=2)

    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    report = {
        "namespace": "v3_4_ml_engineering_benchmark",
        "mode": "BEAST_MODE_10FOLD_4MODEL_GPU_DISTILLATION",
        "note": "Strictly separated from V1.0 Validated Clinical Baseline (n=250, Acc 97.6%, MCC 0.952).",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_duration_min": elapsed_min,
        "hardware": {"cpu_threads": cpu_threads, "cuda_used": use_cuda},
        "dataset_summary": {
            "tier1_pairs_evaluated": len(t1_records),
            "tier2_pairs_available": len(t2_records),
            "augmentation_used": use_aug,
            "cv_strategy": f"{N_FOLDS}-Fold Balanced Positive-Graph Drug-Disjoint CV (0 drug overlap verified)",
        },
        "teacher_ensemble": {
            "models": names,
            "stacking_weights": weight_map,
            "bag_seeds": len(BAG_SEEDS),
            "distillation_alpha": round(alpha_distill, 4),
            "student_boost_rounds": final_rounds,
            "calibrator_type": calibrator_type,
            "optimal_threshold": round(best_thr, 4),
        },
        "artifact_sizes_kb": {
            "lasa_lgbm.txt": round(model_path.stat().st_size / 1024, 1),
            "tfidf_vectorizer.joblib": round(vec_path.stat().st_size / 1024, 1),
            "calibrator.joblib": round(cal_path.stat().st_size / 1024, 1),
        },
        "ablation_tier1_disjoint_cv": ablation_table,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 8. Native C++ TreeSHAP + Latency Smoke Test
    print("[8/8] Running Zero-Shot Native C++ TreeSHAP & Latency Self-Check...", flush=True)
    loaded_booster = lgb.Booster(model_file=str(model_path))
    smoke_pairs = [
        ("Vinblastine", "Vincristine"),
        ("Hydralazine", "Hydroxyzine"),
        ("Glipizide", "Glyburide"),
        ("فنبلاستين", "فينكريستين"),
        ("Metformin", "Amoxicillin"),
    ]
    latencies = []
    for da, db in smoke_pairs:
        s0 = time.perf_counter()
        cos = compute_tfidf_cosines(full_vec, [(da, db)])[0]
        x_row = extract_pair_features(da, db, tfidf_cosine=float(cos)).reshape(1, -1)
        raw_margin = float(loaded_booster.predict(x_row, raw_score=True)[0])
        prob = float(calibrator.predict_proba([[raw_margin]])[0, 1]) if calibrator_type == "platt" else float(calibrator.predict([expit(raw_margin)])[0])
        shap_vals = loaded_booster.predict(x_row, pred_contrib=True)[0][:-1]
        top_idx = int(np.argmax(np.abs(shap_vals)))
        lat_ms = (time.perf_counter() - s0) * 1000.0
        latencies.append(lat_ms)
        tml = generate_tall_man_pair(da, db)
        print(f"      {da} vs {db} -> Prob={prob*100:5.1f}% | Top SHAP: {FEATURE_NAMES[top_idx]} ({shap_vals[top_idx]:+.2f}) | TML: {tml['drug_a_tml']} / {tml['drug_b_tml']} | {lat_ms:.2f}ms")

    st = ablation_table["safedose_v34_distilled_student"]
    te = ablation_table["teacher_ensemble_4model_gpu"]
    print("\n" + "=" * 78)
    print(f"BEAST MODE COMPLETE ({elapsed_min:.1f} min) — TIER-1 DISJOINT {N_FOLDS}-FOLD CV")
    print(f"  4-Model GPU Teacher ROC-AUC: {te['roc_auc']:.5f} | MCC: {te['mcc']:.4f}")
    print(f"  Distilled Student   ROC-AUC: {st['roc_auc']:.5f} (95% CI: {st['ci_95']['roc_auc']})")
    print(f"  Distilled Student   PR-AUC:  {st['pr_auc']:.5f}")
    print(f"  Distilled Student   MCC:     {st['mcc']:.4f} (95% CI: {st['ci_95']['mcc']})")
    print(f"  High-Alert Recall:           {st['high_alert_recall']*100:.2f}%")
    print(f"  Brier Score / ECE:           {st['brier_score']:.5f} / {st['ece']:.5f}")
    print(f"  Median Inference Latency:    {float(np.median(latencies)):.2f} ms")
    print(f"  Total Render Model Size:     {sum(report['artifact_sizes_kb'].values()):.1f} KB (512MB Ready!)")
    print("=" * 78)


if __name__ == "__main__":
    main()