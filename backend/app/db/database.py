"""SQLite WAL database engine, schema bootstrap, and CRUD helpers."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.config import API_CACHE_TTL_HOURS, DB_PATH, DEPARTMENT_PRESETS

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS audit_trail (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    source_module TEXT NOT NULL,
    drug_a TEXT NOT NULL,
    drug_b TEXT NOT NULL,
    dose_a TEXT,
    dose_b TEXT,
    route TEXT,
    icd10_code TEXT,
    final_score REAL NOT NULL,
    ml_probability REAL NOT NULL,
    alert_tier INTEGER NOT NULL CHECK (alert_tier BETWEEN 1 AND 4),
    alert_label TEXT NOT NULL,
    overrides_json TEXT NOT NULL DEFAULT '[]',
    banned_abbrevs_json TEXT NOT NULL DEFAULT '[]',
    shadow_mode INTEGER NOT NULL DEFAULT 0,
    department_preset TEXT NOT NULL DEFAULT 'standard',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_request_id TEXT,
    source_module TEXT NOT NULL,
    service_id TEXT,
    card_uuid TEXT,
    drug_a TEXT NOT NULL,
    drug_b TEXT NOT NULL,
    alert_tier INTEGER NOT NULL CHECK (alert_tier BETWEEN 1 AND 4),
    action TEXT NOT NULL CHECK (action IN ('accepted', 'overridden')),
    override_reason_code TEXT,
    override_reason_text TEXT,
    is_true_positive_proxy INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    FOREIGN KEY (audit_request_id) REFERENCES audit_trail(request_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS near_miss (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ncc_merp_category TEXT NOT NULL CHECK (ncc_merp_category IN ('A','B','C','D','E','F','G','H','I')),
    drug_ordered TEXT NOT NULL,
    drug_near_dispensed TEXT NOT NULL,
    department TEXT NOT NULL,
    contributing_factors_json TEXT NOT NULL DEFAULT '[]',
    corrective_action TEXT NOT NULL,
    reporter_role TEXT NOT NULL,
    is_anonymous INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS osce_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_label TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('tier_1','tier_2','tier_3')),
    score_pct REAL NOT NULL,
    total_cases INTEGER NOT NULL,
    correct_cases INTEGER NOT NULL,
    elapsed_seconds REAL NOT NULL,
    category_scores_json TEXT NOT NULL,
    completed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL CHECK (provider IN ('rxnorm','openfda')),
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('patient','pharmacist','doctor','developer')),
    is_demo INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patient_medications (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    generic_name TEXT NOT NULL,
    brand_name TEXT NOT NULL,
    tall_man_name TEXT NOT NULL,
    dosage TEXT NOT NULL,
    form TEXT NOT NULL,
    schedule_slot TEXT NOT NULL CHECK (schedule_slot IN ('morning','noon','evening','bedtime')),
    schedule_time TEXT NOT NULL,
    purpose_en TEXT NOT NULL,
    purpose_ar TEXT NOT NULL,
    instructions_en TEXT NOT NULL,
    instructions_ar TEXT NOT NULL,
    lasa_partner TEXT,
    lasa_risk_tier INTEGER NOT NULL DEFAULT 4,
    lasa_warning_en TEXT,
    lasa_warning_ar TEXT,
    manufacturer_change_alert INTEGER NOT NULL DEFAULT 0,
    manufacturer_note_en TEXT,
    manufacturer_note_ar TEXT,
    refill_days_left INTEGER NOT NULL DEFAULT 14,
    taken_today INTEGER NOT NULL DEFAULT 0,
    snoozed_until TEXT,
    atc_code TEXT,
    rxnorm_cui TEXT,
    cyp450_note TEXT,
    renal_note TEXT,
    appearance_shape TEXT NOT NULL DEFAULT 'tablet',
    appearance_color TEXT NOT NULL DEFAULT '#F4F4F6',
    appearance_secondary_color TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_trail(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_tier ON audit_trail(alert_tier);
CREATE INDEX IF NOT EXISTS idx_telemetry_action ON telemetry(action, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_near_miss_cat ON near_miss(ncc_merp_category);
CREATE INDEX IF NOT EXISTS idx_osce_completed ON osce_sessions(completed_at DESC);
CREATE INDEX IF NOT EXISTS idx_cache_expires ON api_cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_patient_meds_owner ON patient_medications(owner_user_id, schedule_slot);

CREATE TABLE IF NOT EXISTS lasa_pairs (
    pair_id TEXT PRIMARY KEY,
    evidence_tier TEXT NOT NULL,
    drug_a TEXT NOT NULL,
    drug_b TEXT NOT NULL,
    drug_a_normalized TEXT NOT NULL,
    drug_b_normalized TEXT NOT NULL,
    rxcui_a TEXT,
    rxcui_b TEXT,
    category TEXT NOT NULL,
    tall_man_listed INTEGER NOT NULL DEFAULT 0,
    same_first_letter INTEGER NOT NULL DEFAULT 0,
    length_diff INTEGER NOT NULL DEFAULT 0,
    bisim_score REAL NOT NULL DEFAULT 0.0,
    orthographic_similarity REAL NOT NULL DEFAULT 0.0,
    phonetic_similarity REAL NOT NULL DEFAULT 0.0,
    poca_combined_score REAL NOT NULL DEFAULT 0.0,
    authority_count INTEGER NOT NULL DEFAULT 0,
    authorities TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_lasa_drug_a_norm ON lasa_pairs(drug_a_normalized);
CREATE INDEX IF NOT EXISTS idx_lasa_drug_b_norm ON lasa_pairs(drug_b_normalized);
CREATE INDEX IF NOT EXISTS idx_lasa_evidence_tier ON lasa_pairs(evidence_tier);
CREATE INDEX IF NOT EXISTS idx_lasa_category ON lasa_pairs(category);
CREATE INDEX IF NOT EXISTS idx_lasa_poca_desc ON lasa_pairs(poca_combined_score DESC);
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).isoformat()


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = FULL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_db(db_path: Path | None = None) -> str:
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA_DDL)
        now = _utc_iso()
        defaults = {
            "shadow_mode": False,
            "department_preset": "standard",
        }
        for key, value in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(value), now),
            )
        conn.commit()
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        return str(mode).lower()
    finally:
        conn.close()


def get_settings(db_path: Path | None = None) -> dict[str, Any]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        raw = {row["key"]: json.loads(row["value_json"]) for row in rows}
        preset_key = str(raw.get("department_preset", "standard"))
        if preset_key not in DEPARTMENT_PRESETS:
            preset_key = "standard"
        preset = DEPARTMENT_PRESETS[preset_key]
        return {
            "shadow_mode": bool(raw.get("shadow_mode", False)),
            "department_preset": preset_key,
            "tier3_threshold": float(preset["tier3_threshold"]),
            "tier2_threshold": float(preset["tier2_threshold"]),
            "tier4_high_alert_threshold": float(preset["tier4_high_alert_threshold"]),
        }
    finally:
        conn.close()


def update_settings(
    *,
    shadow_mode: bool | None = None,
    department_preset: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    conn = get_connection(db_path)
    try:
        now = _utc_iso()
        if shadow_mode is not None:
            conn.execute(
                "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
                ("shadow_mode", json.dumps(bool(shadow_mode)), now),
            )
        if department_preset is not None:
            if department_preset not in DEPARTMENT_PRESETS:
                raise ValueError(f"Unknown department_preset: {department_preset!r}")
            conn.execute(
                "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
                ("department_preset", json.dumps(department_preset), now),
            )
        conn.commit()
    finally:
        conn.close()
    return get_settings(db_path)


def insert_audit_record(
    *,
    request_id: str,
    source_module: str,
    drug_a: str,
    drug_b: str,
    dose_a: str,
    dose_b: str,
    route: str,
    icd10_code: str,
    final_score: float,
    ml_probability: float,
    alert_tier: int,
    alert_label: str,
    overrides: list[dict[str, Any]],
    banned_abbrevs: list[dict[str, Any]],
    shadow_mode: bool,
    department_preset: str,
    db_path: Path | None = None,
) -> str:
    now = _utc_iso()
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO audit_trail (
                request_id, source_module, drug_a, drug_b, dose_a, dose_b, route, icd10_code,
                final_score, ml_probability, alert_tier, alert_label,
                overrides_json, banned_abbrevs_json, shadow_mode, department_preset, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                source_module,
                drug_a,
                drug_b,
                dose_a or None,
                dose_b or None,
                route or None,
                icd10_code or None,
                round(float(final_score), 2),
                round(float(ml_probability), 2),
                int(alert_tier),
                alert_label,
                json.dumps(overrides, ensure_ascii=False),
                json.dumps(banned_abbrevs, ensure_ascii=False),
                1 if shadow_mode else 0,
                department_preset,
                now,
            ),
        )
        conn.commit()
        return now
    finally:
        conn.close()


def insert_telemetry_decision(
    *,
    audit_request_id: str | None,
    source_module: str,
    drug_a: str,
    drug_b: str,
    alert_tier: int,
    action: str,
    override_reason_code: str | None = None,
    override_reason_text: str | None = None,
    service_id: str | None = None,
    card_uuid: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    if action not in ("accepted", "overridden"):
        raise ValueError(f"Invalid telemetry action: {action!r}")
    now = _utc_iso()
    is_tp_proxy = 1 if (action == "accepted" and alert_tier >= 2) or (action == "accepted" and alert_tier == 1) else 0
    if action == "overridden":
        is_tp_proxy = 0

    conn = get_connection(db_path)
    try:
        # Avoid FK failure if client supplies a stale request_id
        resolved_audit_id = audit_request_id
        if audit_request_id:
            row = conn.execute(
                "SELECT request_id FROM audit_trail WHERE request_id = ?",
                (audit_request_id,),
            ).fetchone()
            if row is None:
                resolved_audit_id = None

        cur = conn.execute(
            """
            INSERT INTO telemetry (
                audit_request_id, source_module, service_id, card_uuid,
                drug_a, drug_b, alert_tier, action,
                override_reason_code, override_reason_text, is_true_positive_proxy, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_audit_id,
                source_module,
                service_id,
                card_uuid,
                drug_a,
                drug_b,
                int(alert_tier),
                action,
                override_reason_code,
                override_reason_text,
                is_tp_proxy,
                now,
            ),
        )
        conn.commit()
        row_id = cur.lastrowid
    finally:
        conn.close()

    return {
        "id": row_id,
        "audit_request_id": resolved_audit_id,
        "action": action,
        "created_at": now,
    }


def get_telemetry_summary(db_path: Path | None = None) -> dict[str, Any]:
    conn = get_connection(db_path)
    try:
        audit_count = conn.execute("SELECT COUNT(*) FROM audit_trail").fetchone()[0]
        rows = conn.execute(
            "SELECT action, COUNT(*) AS cnt FROM telemetry GROUP BY action"
        ).fetchall()
        counts = {r["action"]: int(r["cnt"]) for r in rows}
        accepted = counts.get("accepted", 0)
        overridden = counts.get("overridden", 0)
        total = accepted + overridden
        ppv_pct = round((accepted / total) * 100.0, 1) if total > 0 else 0.0
        override_rate_pct = round((overridden / total) * 100.0, 1) if total > 0 else 0.0

        recent_rows = conn.execute(
            "SELECT id, audit_request_id, source_module, drug_a, drug_b, alert_tier, action, "
            "override_reason_code, override_reason_text, created_at "
            "FROM telemetry ORDER BY id DESC LIMIT 10"
        ).fetchall()
        recent = [dict(r) for r in recent_rows]

        return {
            "total_decisions": total,
            "accepted_count": accepted,
            "overridden_count": overridden,
            "ppv_pct": ppv_pct,
            "override_rate_pct": override_rate_pct,
            "audit_evaluations_count": int(audit_count),
            "recent_decisions": recent,
        }
    finally:
        conn.close()


def get_recent_audit_trail(limit: int = 25, db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM audit_trail ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["overrides"] = json.loads(item.pop("overrides_json") or "[]")
            item["banned_abbrevs"] = json.loads(item.pop("banned_abbrevs_json") or "[]")
            item["shadow_mode"] = bool(item["shadow_mode"])
            results.append(item)
        return results
    finally:
        conn.close()


def get_api_cache(cache_key: str, db_path: Path | None = None) -> dict[str, Any] | None:
    now_iso = _utc_iso()
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT payload_json, fetched_at, expires_at FROM api_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        if str(row["expires_at"]) <= now_iso:
            conn.execute("DELETE FROM api_cache WHERE cache_key = ?", (cache_key,))
            conn.commit()
            return None
        payload = json.loads(row["payload_json"])
        return {
            "payload": payload,
            "fetched_at": row["fetched_at"],
            "expires_at": row["expires_at"],
        }
    finally:
        conn.close()


def set_api_cache(
    cache_key: str,
    provider: str,
    payload: dict[str, Any],
    ttl_hours: int = API_CACHE_TTL_HOURS,
    db_path: Path | None = None,
) -> None:
    now = _utc_now()
    expires = now + timedelta(hours=ttl_hours)
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO api_cache (cache_key, provider, payload_json, fetched_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                fetched_at = excluded.fetched_at,
                expires_at = excluded.expires_at
            """,
            (cache_key, provider, json.dumps(payload, ensure_ascii=False), _utc_iso(now), _utc_iso(expires)),
        )
        conn.commit()
    finally:
        conn.close()


def insert_near_miss(
    *,
    ncc_merp_category: str,
    drug_ordered: str,
    drug_near_dispensed: str,
    department: str,
    contributing_factors: list[str],
    corrective_action: str,
    reporter_role: str,
    is_anonymous: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    cat = ncc_merp_category.strip().upper()
    if cat not in ("A", "B", "C", "D", "E", "F", "G", "H", "I"):
        raise ValueError(f"Invalid NCC MERP category: {ncc_merp_category!r}")
    now = _utc_iso()
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO near_miss (
                ncc_merp_category, drug_ordered, drug_near_dispensed, department,
                contributing_factors_json, corrective_action, reporter_role, is_anonymous, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cat,
                drug_ordered.strip(),
                drug_near_dispensed.strip(),
                department.strip(),
                json.dumps(contributing_factors, ensure_ascii=False),
                corrective_action.strip(),
                reporter_role.strip() or "Pharmacist",
                1 if is_anonymous else 0,
                now,
            ),
        )
        conn.commit()
        row_id = int(cur.lastrowid or 0)
    finally:
        conn.close()

    return {
        "id": row_id,
        "ncc_merp_category": cat,
        "drug_ordered": drug_ordered.strip(),
        "drug_near_dispensed": drug_near_dispensed.strip(),
        "department": department.strip(),
        "contributing_factors": list(contributing_factors),
        "corrective_action": corrective_action.strip(),
        "reporter_role": reporter_role.strip() or "Pharmacist",
        "is_anonymous": bool(is_anonymous),
        "created_at": now,
    }


def list_near_misses(limit: int = 50, db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM near_miss ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["contributing_factors"] = json.loads(item.pop("contributing_factors_json") or "[]")
            item["is_anonymous"] = bool(item["is_anonymous"])
            out.append(item)
        return out
    finally:
        conn.close()


def get_near_miss_summary(db_path: Path | None = None) -> dict[str, Any]:
    conn = get_connection(db_path)
    try:
        total = int(conn.execute("SELECT COUNT(*) FROM near_miss").fetchone()[0])
        rows = conn.execute(
            "SELECT ncc_merp_category, COUNT(*) AS cnt FROM near_miss GROUP BY ncc_merp_category"
        ).fetchall()
        by_category = {c: 0 for c in ("A", "B", "C", "D", "E", "F", "G", "H", "I")}
        for r in rows:
            by_category[str(r["ncc_merp_category"])] = int(r["cnt"])
        return {"total_reports": total, "by_category": by_category}
    finally:
        conn.close()


def insert_osce_session(
    *,
    user_label: str,
    difficulty: str,
    score_pct: float,
    total_cases: int,
    correct_cases: int,
    elapsed_seconds: float,
    category_scores: dict[str, float],
    db_path: Path | None = None,
) -> dict[str, Any]:
    if difficulty not in ("tier_1", "tier_2", "tier_3"):
        raise ValueError(f"Invalid OSCE difficulty: {difficulty!r}")
    now = _utc_iso()
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO osce_sessions (
                user_label, difficulty, score_pct, total_cases, correct_cases,
                elapsed_seconds, category_scores_json, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_label.strip() or "Pharmacy Trainee",
                difficulty,
                round(float(score_pct), 1),
                int(total_cases),
                int(correct_cases),
                round(float(elapsed_seconds), 1),
                json.dumps(category_scores, ensure_ascii=False),
                now,
            ),
        )
        conn.commit()
        row_id = int(cur.lastrowid or 0)
    finally:
        conn.close()

    return {
        "id": row_id,
        "user_label": user_label.strip() or "Pharmacy Trainee",
        "difficulty": difficulty,
        "score_pct": round(float(score_pct), 1),
        "total_cases": int(total_cases),
        "correct_cases": int(correct_cases),
        "elapsed_seconds": round(float(elapsed_seconds), 1),
        "category_scores": category_scores,
        "completed_at": now,
    }


def list_osce_sessions(limit: int = 25, db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM osce_sessions ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 100)),),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["category_scores"] = json.loads(item.pop("category_scores_json") or "{}")
            out.append(item)
        return out
    finally:
        conn.close()


def get_osce_summary(db_path: Path | None = None) -> dict[str, Any]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt, AVG(score_pct) AS avg_score FROM osce_sessions"
        ).fetchone()
        cnt = int(row["cnt"] or 0)
        avg_s = round(float(row["avg_score"] or 0.0), 1)
        return {"total_sessions": cnt, "average_score_pct": avg_s}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Safe-Dose 3.2: Users & Patient Medications CRUD (Dual-DB compatible)
# ---------------------------------------------------------------------------

def create_user(
    *,
    user_id: str,
    email: str,
    password_hash: str,
    full_name: str,
    role: str,
    is_demo: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    now = _utc_iso()
    clean_email = email.strip().lower()
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO users (id, email, password_hash, full_name, role, is_demo, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, clean_email, password_hash, full_name.strip(), role, 1 if is_demo else 0, now),
        )
        conn.commit()
    finally:
        conn.close()
    return {
        "id": user_id,
        "email": clean_email,
        "full_name": full_name.strip(),
        "role": role,
        "is_demo": bool(is_demo),
        "created_at": now,
    }


def get_user_by_email(email: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["is_demo"] = bool(d["is_demo"])
        return d
    finally:
        conn.close()


def get_user_by_id(user_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["is_demo"] = bool(d["is_demo"])
        return d
    finally:
        conn.close()


def _serialize_med_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["manufacturer_change_alert"] = bool(d["manufacturer_change_alert"])
    d["taken_today"] = bool(d["taken_today"])
    return d


def list_patient_medications(owner_user_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    slot_order = "CASE schedule_slot WHEN 'morning' THEN 1 WHEN 'noon' THEN 2 WHEN 'evening' THEN 3 ELSE 4 END"
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            f"SELECT * FROM patient_medications WHERE owner_user_id = ? ORDER BY {slot_order}, schedule_time ASC",
            (owner_user_id,),
        ).fetchall()
        return [_serialize_med_row(r) for r in rows]
    finally:
        conn.close()


def get_patient_medication(med_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM patient_medications WHERE id = ?", (med_id,)).fetchone()
        return _serialize_med_row(row) if row is not None else None
    finally:
        conn.close()


def insert_patient_medication(med: dict[str, Any], db_path: Path | None = None) -> dict[str, Any]:
    now = _utc_iso()
    record = {
        **med,
        "created_at": med.get("created_at") or now,
        "updated_at": med.get("updated_at") or now,
    }
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO patient_medications (
                id, owner_user_id, generic_name, brand_name, tall_man_name, dosage, form,
                schedule_slot, schedule_time, purpose_en, purpose_ar, instructions_en, instructions_ar,
                lasa_partner, lasa_risk_tier, lasa_warning_en, lasa_warning_ar,
                manufacturer_change_alert, manufacturer_note_en, manufacturer_note_ar,
                refill_days_left, taken_today, snoozed_until, atc_code, rxnorm_cui,
                cyp450_note, renal_note, appearance_shape, appearance_color, appearance_secondary_color,
                created_at, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?
            )
            """,
            (
                record["id"],
                record["owner_user_id"],
                record["generic_name"],
                record["brand_name"],
                record["tall_man_name"],
                record["dosage"],
                record["form"],
                record["schedule_slot"],
                record["schedule_time"],
                record["purpose_en"],
                record["purpose_ar"],
                record["instructions_en"],
                record["instructions_ar"],
                record.get("lasa_partner"),
                int(record.get("lasa_risk_tier", 4)),
                record.get("lasa_warning_en"),
                record.get("lasa_warning_ar"),
                1 if record.get("manufacturer_change_alert") else 0,
                record.get("manufacturer_note_en"),
                record.get("manufacturer_note_ar"),
                int(record.get("refill_days_left", 14)),
                1 if record.get("taken_today") else 0,
                record.get("snoozed_until"),
                record.get("atc_code"),
                record.get("rxnorm_cui"),
                record.get("cyp450_note"),
                record.get("renal_note"),
                record.get("appearance_shape", "tablet"),
                record.get("appearance_color", "#F4F4F6"),
                record.get("appearance_secondary_color"),
                record["created_at"],
                record["updated_at"],
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return get_patient_medication(record["id"], db_path=db_path)  # type: ignore[return-value]


def update_patient_medication_action(
    med_id: str,
    *,
    action: str,
    snooze_minutes: int = 15,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    now = _utc_now()
    now_iso = _utc_iso(now)
    conn = get_connection(db_path)
    try:
        if action == "take":
            conn.execute(
                "UPDATE patient_medications SET taken_today = 1, snoozed_until = NULL, updated_at = ? WHERE id = ?",
                (now_iso, med_id),
            )
        elif action == "untake":
            conn.execute(
                "UPDATE patient_medications SET taken_today = 0, updated_at = ? WHERE id = ?",
                (now_iso, med_id),
            )
        elif action == "snooze":
            until = _utc_iso(now + timedelta(minutes=max(1, min(snooze_minutes, 120))))
            conn.execute(
                "UPDATE patient_medications SET snoozed_until = ?, taken_today = 0, updated_at = ? WHERE id = ?",
                (until, now_iso, med_id),
            )
        else:
            raise ValueError(f"Unsupported action: {action!r}")
        conn.commit()
        row = conn.execute("SELECT * FROM patient_medications WHERE id = ?", (med_id,)).fetchone()
        return _serialize_med_row(row) if row is not None else None
    finally:
        conn.close()


def delete_patient_medication(med_id: str, db_path: Path | None = None) -> bool:
    conn = get_connection(db_path)
    try:
        cur = conn.execute("DELETE FROM patient_medications WHERE id = ?", (med_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def clear_demo_tables(db_path: Path) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM telemetry;")
        conn.execute("DELETE FROM audit_trail;")
        conn.execute("DELETE FROM near_miss;")
        conn.execute("DELETE FROM osce_sessions;")
        conn.execute("DELETE FROM patient_medications;")
        conn.execute("DELETE FROM users;")
        conn.commit()
    finally:
        conn.close()
