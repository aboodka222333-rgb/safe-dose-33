"""Idempotent SQLite WAL batch importer for Safe-Dose_Master_LASA_15000_Database.json."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import DB_PATH, MASTER_LASA_15K_JSON_PATH  # noqa: E402
from app.db.database import get_connection, init_db  # noqa: E402

EXPECTED_MIN_ROWS = 15_000
BATCH_SIZE = 3_000

LASA_PAIRS_DDL = """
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

INSERT_SQL = """
INSERT OR REPLACE INTO lasa_pairs (
    pair_id,
    evidence_tier,
    drug_a,
    drug_b,
    drug_a_normalized,
    drug_b_normalized,
    rxcui_a,
    rxcui_b,
    category,
    tall_man_listed,
    same_first_letter,
    length_diff,
    bisim_score,
    orthographic_similarity,
    phonetic_similarity,
    poca_combined_score,
    authority_count,
    authorities
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _clean_optional_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _pair_to_tuple(item: dict[str, Any]) -> tuple[Any, ...]:
    drug_a = str(item["drug_a"]).strip()
    drug_b = str(item["drug_b"]).strip()
    norm_a = str(item.get("drug_a_normalized") or drug_a.lower()).strip().lower()
    norm_b = str(item.get("drug_b_normalized") or drug_b.lower()).strip().lower()
    raw_auth = item.get("authorities")
    if isinstance(raw_auth, str):
        authorities_json = raw_auth
    elif isinstance(raw_auth, list):
        authorities_json = json.dumps([str(a) for a in raw_auth], ensure_ascii=False)
    else:
        authorities_json = "[]"

    return (
        str(item["pair_id"]).strip(),
        str(item["evidence_tier"]).strip(),
        drug_a,
        drug_b,
        norm_a,
        norm_b,
        _clean_optional_str(item.get("rxcui_a")),
        _clean_optional_str(item.get("rxcui_b")),
        str(item.get("category") or "Generic-Generic").strip(),
        1 if item.get("tall_man_listed") else 0,
        1 if item.get("same_first_letter") else 0,
        int(item.get("length_diff") or 0),
        float(item.get("bisim_score") or 0.0),
        float(item.get("orthographic_similarity") or 0.0),
        float(item.get("phonetic_similarity") or 0.0),
        float(item.get("poca_combined_score") or 0.0),
        int(item.get("authority_count") or 0),
        authorities_json,
    )


def get_lasa_pairs_count(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='lasa_pairs'"
    ).fetchone()
    if row is None:
        return 0
    return int(conn.execute("SELECT COUNT(*) FROM lasa_pairs").fetchone()[0])


def import_15k_lasa(
    db_path: Path | None = None,
    json_path: Path | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest 15,000 LASA pairs into SQLite WAL using chunked executemany."""
    target_db = Path(db_path) if db_path is not None else DB_PATH
    source_json = Path(json_path) if json_path is not None else MASTER_LASA_15K_JSON_PATH

    init_db(target_db)
    conn = get_connection(target_db)
    try:
        conn.executescript(LASA_PAIRS_DDL)
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        existing = get_lasa_pairs_count(conn)
        if not force and existing >= EXPECTED_MIN_ROWS:
            return {
                "imported": False,
                "row_count": existing,
                "journal_mode": journal_mode,
                "db_path": str(target_db),
            }

        if not source_json.is_file():
            raise FileNotFoundError(
                f"Master 15K LASA JSON database not found at: {source_json}"
            )

        t0 = time.perf_counter()
        payload = json.loads(source_json.read_text(encoding="utf-8"))
        pairs: list[dict[str, Any]] = payload.get("pairs", [])

        # Stream in fixed-size batches inside a single WAL transaction for low RAM & fast I/O.
        with conn:
            for start in range(0, len(pairs), BATCH_SIZE):
                batch = [_pair_to_tuple(p) for p in pairs[start : start + BATCH_SIZE]]
                conn.executemany(INSERT_SQL, batch)

        # Free large JSON buffers immediately to protect Render 512 MB RAM ceiling.
        del pairs
        del payload

        final_count = get_lasa_pairs_count(conn)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "imported": True,
            "row_count": final_count,
            "journal_mode": journal_mode,
            "elapsed_ms": elapsed_ms,
            "db_path": str(target_db),
        }
    finally:
        conn.close()


def ensure_15k_lasa_imported(
    db_path: Path | None = None,
    json_path: Path | None = None,
) -> dict[str, Any]:
    """Startup hook: auto-run batch import ONLY when lasa_pairs has fewer than 15,000 rows."""
    return import_15k_lasa(db_path=db_path, json_path=json_path, force=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import Safe-Dose 15,000-pair Master LASA JSON into SQLite WAL."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DB_PATH,
        help="Target SQLite database file (defaults to backend/app/data/prod.sqlite).",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=MASTER_LASA_15K_JSON_PATH,
        help="Path to Safe-Dose_Master_LASA_15000_Database.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-upsert all 15,000 pairs even if lasa_pairs already has >= 15,000 rows.",
    )
    args = parser.parse_args()
    result = import_15k_lasa(db_path=args.db, json_path=args.json, force=args.force)
    print(json.dumps(result, indent=2))
    return 0 if int(result["row_count"]) >= EXPECTED_MIN_ROWS else 1


if __name__ == "__main__":
    raise SystemExit(main())
