"""Deterministic synthetic seeding and instant reset for demo_seed.sqlite ONLY."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import DEMO_FIXTURE_PATH
from app.db.database import (
    clear_demo_tables,
    get_connection,
    init_db,
    insert_audit_record,
    insert_near_miss,
    insert_patient_medication,
    insert_telemetry_decision,
)


def load_demo_fixture() -> dict[str, Any]:
    return json.loads(DEMO_FIXTURE_PATH.read_text(encoding="utf-8"))


def seed_demo_db(demo_db_path: Path, *, reset: bool = False) -> dict[str, Any]:
    """Initialize and seed demo_seed.sqlite deterministically without touching prod.sqlite."""
    init_db(demo_db_path)

    conn = get_connection(demo_db_path)
    try:
        user_count = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
        med_count = int(conn.execute("SELECT COUNT(*) FROM patient_medications").fetchone()[0])
    finally:
        conn.close()

    if not reset and user_count > 0 and med_count > 0:
        return {
            "seeded": False,
            "db": demo_db_path.name,
            "users": user_count,
            "seeded_medications": med_count,
        }

    clear_demo_tables(demo_db_path)
    fixture = load_demo_fixture()

    # Use a deterministic non-crackable placeholder hash for synthetic demo accounts
    # (demo login is strictly via POST /api/demo/switch-role).
    demo_pw_placeholder = "$argon2id$demo-synthetic-no-password-login"

    conn = get_connection(demo_db_path)
    try:
        for p in fixture["personas"]:
            conn.execute(
                """
                INSERT INTO users (id, email, password_hash, full_name, role, is_demo, created_at)
                VALUES (?, ?, ?, ?, ?, 1, datetime('now'))
                """,
                (p["id"], p["email"], demo_pw_placeholder, p["full_name"], p["role"]),
            )
        conn.commit()
    finally:
        conn.close()

    for med in fixture["patient_medications"]:
        insert_patient_medication(med, db_path=demo_db_path)

    for a in fixture.get("audit_trail", []):
        insert_audit_record(
            request_id=a["request_id"],
            source_module=a["source_module"],
            drug_a=a["drug_a"],
            drug_b=a["drug_b"],
            dose_a=a.get("dose_a", ""),
            dose_b=a.get("dose_b", ""),
            route=a.get("route", ""),
            icd10_code=a.get("icd10_code", ""),
            final_score=float(a["final_score"]),
            ml_probability=float(a["ml_probability"]),
            alert_tier=int(a["alert_tier"]),
            alert_label=a["alert_label"],
            overrides=a.get("overrides", []),
            banned_abbrevs=a.get("banned_abbrevs", []),
            shadow_mode=False,
            department_preset="standard",
            db_path=demo_db_path,
        )

    for t in fixture.get("telemetry", []):
        insert_telemetry_decision(
            audit_request_id=t.get("audit_request_id"),
            source_module=t["source_module"],
            drug_a=t["drug_a"],
            drug_b=t["drug_b"],
            alert_tier=int(t["alert_tier"]),
            action=t["action"],
            override_reason_code=t.get("override_reason_code"),
            override_reason_text=t.get("override_reason_text"),
            db_path=demo_db_path,
        )

    for nm in fixture.get("near_miss", []):
        insert_near_miss(
            ncc_merp_category=nm["ncc_merp_category"],
            drug_ordered=nm["drug_ordered"],
            drug_near_dispensed=nm["drug_near_dispensed"],
            department=nm["department"],
            contributing_factors=nm.get("contributing_factors", []),
            corrective_action=nm["corrective_action"],
            reporter_role=nm.get("reporter_role", "Pharmacist"),
            is_anonymous=bool(nm.get("is_anonymous", True)),
            db_path=demo_db_path,
        )

    return {
        "seeded": True,
        "db": demo_db_path.name,
        "users": len(fixture["personas"]),
        "seeded_medications": len(fixture["patient_medications"]),
    }
