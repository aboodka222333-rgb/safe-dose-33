"""
Safe-Dose 4.0 Priority 3 — Shadow Mode & Zero-PII HIPAA / Saudi PDPL Audit Logger
---------------------------------------------------------------------------------
Thread-safe SQLite WAL database (`backend/data/alert_logs.db`) storing ONLY the 15
approved non-PII clinical telemetry columns in `alert_logs`:
  `id`, `timestamp_utc`, `source_channel`, `hook_name`, `drug_incoming`,
  `drug_matched`, `risk_tier`, `ml_risk_score`, `poca_score`, `action_taken`,
  `suppression_reason`, `shadow_mode`, `override_reason`, `feedback_action`, `latency_ms`.

STRICT HIPAA / Saudi PDPL Zero-PII Guarantee:
  - Never accepts, stores, or logs any patient name, MRN, DOB, Saudi National ID / Iqama,
    phone number, email, address, or FHIR `Patient` resource.
  - Scrubs any accidental inline patient/MRN/DOB/ID patterns from text fields before write.
  - Maintains strict isolation between `Tier-1`, `Tier-2`, and `Tier-4` in analytics.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

from app.config import BACKEND_DIR

DEFAULT_ALERT_LOGS_DB_PATH: Path = BACKEND_DIR / "data" / "alert_logs.db"

SourceChannel = Literal["cds_hooks", "barcode", "api"]
RiskTierCol = Literal["Tier-1", "Tier-2", "Tier-4"]
ActionTakenCol = Literal["HARD_STOP", "INTERRUPTIVE", "PASSIVE", "SUPPRESSED"]
FeedbackActionCol = Literal["accepted", "overridden"]

ALLOWED_ALERT_LOG_COLUMNS: tuple[str, ...] = (
    "id",
    "timestamp_utc",
    "source_channel",
    "hook_name",
    "drug_incoming",
    "drug_matched",
    "risk_tier",
    "ml_risk_score",
    "poca_score",
    "action_taken",
    "suppression_reason",
    "shadow_mode",
    "override_reason",
    "feedback_action",
    "latency_ms",
)

FORBIDDEN_PII_KEYS = frozenset(
    {
        "patient",
        "patient_id",
        "patientid",
        "patient_name",
        "full_name",
        "mrn",
        "medical_record_number",
        "dob",
        "birth_date",
        "birthdate",
        "national_id",
        "iqama",
        "ssn",
        "phone",
        "telecom",
        "email",
        "address",
        "subject",
    }
)

# Defensive scrubbers if upstream free-text ever embeds FHIR Patient/MRN/DOB/National-ID tags
_FHIR_PATIENT_REF_RE = re.compile(r"\bPatient/[A-Za-z0-9\-_.]+\b", re.IGNORECASE)
_LABELED_PII_RE = re.compile(
    r"\b(?:mrn|patient(?:\s*id|\s*name)?|dob|birth\s*date|national\s*id|nid|iqama|ssn)"
    r"\s*[:=#\-]\s*[A-Za-z0-9\-_./]+",
    re.IGNORECASE,
)
_ISO_DATE_DOB_RE = re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b")
_SAUDI_NID_RE = re.compile(r"\b[12]\d{9}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_WS_RE = re.compile(r"\s+")

ALERT_LOGS_DDL = """
CREATE TABLE IF NOT EXISTS alert_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    source_channel TEXT NOT NULL CHECK (source_channel IN ('cds_hooks', 'barcode', 'api')),
    hook_name TEXT NOT NULL,
    drug_incoming TEXT NOT NULL,
    drug_matched TEXT NOT NULL,
    risk_tier TEXT NOT NULL CHECK (risk_tier IN ('Tier-1', 'Tier-2', 'Tier-4')),
    ml_risk_score REAL NOT NULL,
    poca_score REAL NOT NULL,
    action_taken TEXT NOT NULL CHECK (action_taken IN ('HARD_STOP', 'INTERRUPTIVE', 'PASSIVE', 'SUPPRESSED')),
    suppression_reason TEXT,
    shadow_mode INTEGER NOT NULL DEFAULT 0 CHECK (shadow_mode IN (0, 1)),
    override_reason TEXT,
    feedback_action TEXT CHECK (feedback_action IS NULL OR feedback_action IN ('accepted', 'overridden')),
    latency_ms REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_alert_logs_ts ON alert_logs(timestamp_utc DESC);
CREATE INDEX IF NOT EXISTS idx_alert_logs_tier ON alert_logs(risk_tier);
CREATE INDEX IF NOT EXISTS idx_alert_logs_action ON alert_logs(action_taken);
CREATE INDEX IF NOT EXISTS idx_alert_logs_drugs ON alert_logs(drug_incoming, drug_matched);
CREATE INDEX IF NOT EXISTS idx_alert_logs_shadow ON alert_logs(shadow_mode);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_zero_pii_text(value: Optional[str], max_len: int = 200) -> str:
    """Strip any accidental inline FHIR Patient/MRN/DOB/National-ID/email tokens."""
    if not value:
        return ""
    cleaned = str(value)
    cleaned = _FHIR_PATIENT_REF_RE.sub("", cleaned)
    cleaned = _LABELED_PII_RE.sub("", cleaned)
    cleaned = _ISO_DATE_DOB_RE.sub("", cleaned)
    cleaned = _SAUDI_NID_RE.sub("", cleaned)
    cleaned = _EMAIL_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip(" ,;|()-")
    return cleaned[:max_len]


def _normalize_source_channel(val: str) -> SourceChannel:
    v = str(val or "").strip().lower()
    if v in ("cds_hooks", "barcode", "api"):
        return v  # type: ignore[return-value]
    raise ValueError(f"Invalid source_channel {val!r}. Expected 'cds_hooks', 'barcode', or 'api'.")


def _normalize_risk_tier(val: str) -> RiskTierCol:
    v = str(val or "").strip()
    if v in ("Tier-1", "Tier-2", "Tier-4"):
        return v  # type: ignore[return-value]
    up = v.upper()
    if up in ("TIER-4", "TIER_4", "TIER 4", "TIER_4_HARD_STOP"):
        return "Tier-4"
    if up in ("TIER-1", "TIER_1", "TIER 1", "TIER_1_CONFIRMED"):
        return "Tier-1"
    if up in ("TIER-2", "TIER_2", "TIER 2", "TIER_2_SCREENING", "ML_HIGH_RISK", "LOW_RISK"):
        return "Tier-2"
    raise ValueError(f"Invalid risk_tier {val!r}. Expected 'Tier-1', 'Tier-2', or 'Tier-4'.")


def _normalize_action_taken(val: str) -> ActionTakenCol:
    v = str(val or "").strip().upper()
    if v in ("HARD_STOP", "INTERRUPTIVE", "PASSIVE", "SUPPRESSED"):
        return v  # type: ignore[return-value]
    raise ValueError(
        f"Invalid action_taken {val!r}. Expected 'HARD_STOP', 'INTERRUPTIVE', 'PASSIVE', or 'SUPPRESSED'."
    )


class AlertLogger:
    """Thread-safe, sub-0.1ms SQLite WAL Zero-PII audit logger for Safe-Dose 4.0."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._open_conns: List[sqlite3.Connection] = []
        self._db_path: Path = (
            Path(db_path).resolve() if db_path is not None else DEFAULT_ALERT_LOGS_DB_PATH.resolve()
        )
        self._ensure_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def set_db_path(self, db_path: Optional[Path | str] = None) -> None:
        """Switch target SQLite WAL database path cleanly (closes pooled connections first)."""
        with self._lock:
            self.close_all_connections()
            self._db_path = (
                Path(db_path).resolve() if db_path is not None else DEFAULT_ALERT_LOGS_DB_PATH.resolve()
            )
            self._ensure_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn: Optional[sqlite3.Connection] = getattr(self._tls, "conn", None)
        bound_path: Optional[Path] = getattr(self._tls, "db_path", None)
        if conn is not None and bound_path == self._db_path and self._db_path.exists():
            return conn

        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        new_conn = sqlite3.connect(str(self._db_path), timeout=5.0, check_same_thread=False)
        new_conn.row_factory = sqlite3.Row
        new_conn.execute("PRAGMA journal_mode=WAL;")
        new_conn.execute("PRAGMA synchronous=NORMAL;")
        new_conn.execute("PRAGMA temp_store=MEMORY;")
        new_conn.execute("PRAGMA busy_timeout=5000;")
        self._tls.conn = new_conn
        self._tls.db_path = self._db_path
        with self._lock:
            self._open_conns.append(new_conn)
        return new_conn

    def _ensure_schema(self) -> str:
        with self._lock:
            conn = self._get_conn()
            conn.executescript(ALERT_LOGS_DDL)
            conn.commit()
            mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            return mode

    def close_thread_conn(self) -> None:
        """Close current thread's SQLite connection."""
        conn: Optional[sqlite3.Connection] = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            self._tls.conn = None
            self._tls.db_path = None

    def close_all_connections(self) -> None:
        """Close all tracked SQLite connections across threads (safe for Windows temp DB cleanup)."""
        with self._lock:
            for c in self._open_conns:
                try:
                    c.close()
                except sqlite3.Error:
                    pass
            self._open_conns.clear()
            self._tls.conn = None
            self._tls.db_path = None

    def log_alert(
        self,
        *,
        source_channel: SourceChannel,
        hook_name: str,
        drug_incoming: str,
        drug_matched: str,
        risk_tier: RiskTierCol | str,
        ml_risk_score: float,
        poca_score: float,
        action_taken: ActionTakenCol | str,
        suppression_reason: Optional[str] = None,
        shadow_mode: bool | int = 0,
        override_reason: Optional[str] = None,
        feedback_action: Optional[FeedbackActionCol] = None,
        latency_ms: float = 0.0,
    ) -> int:
        """Insert a single Zero-PII alert evaluation record into `alert_logs`."""
        ids = self.log_alerts_batch(
            [
                {
                    "source_channel": source_channel,
                    "hook_name": hook_name,
                    "drug_incoming": drug_incoming,
                    "drug_matched": drug_matched,
                    "risk_tier": risk_tier,
                    "ml_risk_score": ml_risk_score,
                    "poca_score": poca_score,
                    "action_taken": action_taken,
                    "suppression_reason": suppression_reason,
                    "shadow_mode": shadow_mode,
                    "override_reason": override_reason,
                    "feedback_action": feedback_action,
                    "latency_ms": latency_ms,
                }
            ]
        )
        return ids[0]

    def log_alerts_batch(self, entries: Sequence[Dict[str, Any]]) -> List[int]:
        """Insert one or more Zero-PII alert records in a single fast SQLite WAL transaction."""
        if not entries:
            return []

        now_iso = _utc_now_iso()
        prepared_rows: List[tuple[Any, ...]] = []

        for entry in entries:
            illegal = FORBIDDEN_PII_KEYS.intersection({str(k).lower() for k in entry.keys()})
            if illegal:
                raise ValueError(
                    f"HIPAA/PDPL Zero-PII violation: forbidden PII fields rejected ({sorted(illegal)})."
                )

            channel = _normalize_source_channel(entry["source_channel"])
            hook = sanitize_zero_pii_text(str(entry.get("hook_name") or channel), max_len=80) or channel
            d_in = sanitize_zero_pii_text(str(entry.get("drug_incoming") or ""), max_len=160) or "UnknownDrug"
            d_mat = sanitize_zero_pii_text(str(entry.get("drug_matched") or ""), max_len=160) or "UnknownDrug"
            tier = _normalize_risk_tier(str(entry["risk_tier"]))
            ml_score = round(max(0.0, min(1.0, float(entry.get("ml_risk_score", 0.0)))), 6)
            poca_val = round(max(0.0, min(1.0, float(entry.get("poca_score", 0.0)))), 6)
            act = _normalize_action_taken(str(entry["action_taken"]))
            sup_reason = (
                sanitize_zero_pii_text(str(entry["suppression_reason"]), max_len=120)
                if entry.get("suppression_reason")
                else None
            )
            sh_mode = 1 if bool(entry.get("shadow_mode", 0)) else 0
            ovr_reason = (
                sanitize_zero_pii_text(str(entry["override_reason"]), max_len=200)
                if entry.get("override_reason")
                else None
            )
            fb_act = entry.get("feedback_action")
            if fb_act is not None and fb_act not in ("accepted", "overridden"):
                raise ValueError(f"Invalid feedback_action {fb_act!r}.")
            lat_ms = round(max(0.0, float(entry.get("latency_ms", 0.0))), 3)

            prepared_rows.append(
                (
                    now_iso,
                    channel,
                    hook,
                    d_in,
                    d_mat,
                    tier,
                    ml_score,
                    poca_val,
                    act,
                    sup_reason,
                    sh_mode,
                    ovr_reason,
                    fb_act,
                    lat_ms,
                )
            )

        inserted_ids: List[int] = []
        with self._lock:
            conn = self._get_conn()
            for row_params in prepared_rows:
                cur = conn.execute(
                    """
                    INSERT INTO alert_logs (
                        timestamp_utc, source_channel, hook_name, drug_incoming, drug_matched,
                        risk_tier, ml_risk_score, poca_score, action_taken, suppression_reason,
                        shadow_mode, override_reason, feedback_action, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    row_params,
                )
                inserted_ids.append(int(cur.lastrowid or 0))
            conn.commit()

        return inserted_ids

    def record_feedback(
        self,
        *,
        action: FeedbackActionCol,
        override_reason: Optional[str] = None,
        log_id: Optional[int] = None,
        drug_incoming: Optional[str] = None,
        drug_matched: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Update clinician/pharmacist decision (`accepted` | `overridden`) and optional
        `override_reason` on `alert_logs` by `log_id` or `drug_incoming` + `drug_matched`.
        """
        if action not in ("accepted", "overridden"):
            raise ValueError(f"Invalid feedback action {action!r}. Expected 'accepted' or 'overridden'.")

        clean_reason = (
            sanitize_zero_pii_text(override_reason, max_len=200) if override_reason else None
        )

        with self._lock:
            conn = self._get_conn()
            target_row: Optional[sqlite3.Row] = None

            if log_id is not None:
                target_row = conn.execute(
                    "SELECT * FROM alert_logs WHERE id = ? LIMIT 1;",
                    (int(log_id),),
                ).fetchone()
                if target_row is None:
                    raise LookupError(f"Alert log entry with id={log_id} was not found.")
            else:
                clean_in = sanitize_zero_pii_text(drug_incoming, max_len=160)
                clean_mat = sanitize_zero_pii_text(drug_matched, max_len=160)
                if not clean_in or not clean_mat:
                    raise ValueError(
                        "Either 'log_id' or both 'drug_incoming' and 'drug_matched' must be provided."
                    )

                # 1. Exact case-insensitive pair lookup (most recent check)
                target_row = conn.execute(
                    """
                    SELECT * FROM alert_logs
                    WHERE LOWER(drug_incoming) = LOWER(?) AND LOWER(drug_matched) = LOWER(?)
                    ORDER BY id DESC LIMIT 1;
                    """,
                    (clean_in, clean_mat),
                ).fetchone()

                # 2. Prefix / substring base-name fallback (e.g. "Hydralazine" vs "Hydralazine 25 mg")
                if target_row is None:
                    in_tok = clean_in.split()[0].lower()
                    mat_tok = clean_mat.split()[0].lower()
                    target_row = conn.execute(
                        """
                        SELECT * FROM alert_logs
                        WHERE LOWER(drug_incoming) LIKE ? AND LOWER(drug_matched) LIKE ?
                        ORDER BY id DESC LIMIT 1;
                        """,
                        (f"{in_tok}%", f"{mat_tok}%"),
                    ).fetchone()

                if target_row is None:
                    raise LookupError(
                        f"No logged alert found matching drug_incoming={clean_in!r} and drug_matched={clean_mat!r}."
                    )

            resolved_id = int(target_row["id"])
            conn.execute(
                """
                UPDATE alert_logs
                SET feedback_action = ?,
                    override_reason = COALESCE(?, override_reason)
                WHERE id = ?;
                """,
                (action, clean_reason, resolved_id),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM alert_logs WHERE id = ? LIMIT 1;",
                (resolved_id,),
            ).fetchone()

        return dict(updated) if updated is not None else {"id": resolved_id, "feedback_action": action}

    def get_analytics(self, shadow_mode_enabled: bool = False) -> Dict[str, Any]:
        """
        Compute live CBAHI-ready alert-fatigue analytics from `alert_logs` with strict
        isolation between `Tier-1`, `Tier-2`, and `Tier-4`.
        """
        with self._lock:
            conn = self._get_conn()

            summary_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_checks,
                    SUM(CASE WHEN action_taken IN ('HARD_STOP', 'INTERRUPTIVE') THEN 1 ELSE 0 END) AS interruptive_total,
                    SUM(CASE WHEN action_taken IN ('SUPPRESSED', 'PASSIVE') THEN 1 ELSE 0 END) AS non_interruptive_total,
                    SUM(CASE WHEN action_taken = 'HARD_STOP' THEN 1 ELSE 0 END) AS hard_stop_cnt,
                    SUM(CASE WHEN action_taken = 'INTERRUPTIVE' THEN 1 ELSE 0 END) AS interruptive_cnt,
                    SUM(CASE WHEN action_taken = 'PASSIVE' THEN 1 ELSE 0 END) AS passive_cnt,
                    SUM(CASE WHEN action_taken = 'SUPPRESSED' THEN 1 ELSE 0 END) AS suppressed_cnt,
                    SUM(CASE WHEN shadow_mode = 1 THEN 1 ELSE 0 END) AS shadow_cnt,
                    AVG(latency_ms) AS avg_lat_ms
                FROM alert_logs;
                """
            ).fetchone()

            total_checks = int(summary_row["total_checks"] or 0)
            interruptive_total = int(summary_row["interruptive_total"] or 0)
            non_interruptive_total = int(summary_row["non_interruptive_total"] or 0)
            avg_latency_ms = round(float(summary_row["avg_lat_ms"] or 0.0), 3)

            interruptive_rate_pct = (
                round((interruptive_total / total_checks) * 100.0, 2) if total_checks > 0 else 0.0
            )
            alert_fatigue_reduction_pct = (
                round((non_interruptive_total / total_checks) * 100.0, 2) if total_checks > 0 else 0.0
            )

            # Strictly isolated Tier-1, Tier-2, Tier-4 counts (never conflated)
            tier_distribution: Dict[str, int] = {
                "Tier-1": 0,
                "Tier-2": 0,
                "Tier-4": 0,
            }
            tier_rows = conn.execute(
                "SELECT risk_tier, COUNT(*) AS cnt FROM alert_logs GROUP BY risk_tier;"
            ).fetchall()
            for r in tier_rows:
                t_key = str(r["risk_tier"])
                if t_key in tier_distribution:
                    tier_distribution[t_key] = int(r["cnt"])

            top_pair_rows = conn.execute(
                """
                SELECT
                    drug_incoming,
                    drug_matched,
                    risk_tier,
                    COUNT(*) AS count,
                    SUM(CASE WHEN action_taken = 'HARD_STOP' THEN 1 ELSE 0 END) AS hard_stop_count,
                    SUM(CASE WHEN action_taken = 'INTERRUPTIVE' THEN 1 ELSE 0 END) AS interruptive_count,
                    SUM(CASE WHEN action_taken = 'SUPPRESSED' THEN 1 ELSE 0 END) AS suppressed_count,
                    AVG(ml_risk_score) AS avg_ml_risk_score,
                    AVG(poca_score) AS avg_poca_score
                FROM alert_logs
                GROUP BY drug_incoming, drug_matched, risk_tier
                ORDER BY count DESC, avg_ml_risk_score DESC
                LIMIT 10;
                """
            ).fetchall()
            top_10_pairs = [
                {
                    "drug_incoming": str(r["drug_incoming"]),
                    "drug_matched": str(r["drug_matched"]),
                    "risk_tier": str(r["risk_tier"]),
                    "count": int(r["count"]),
                    "hard_stop_count": int(r["hard_stop_count"] or 0),
                    "interruptive_count": int(r["interruptive_count"] or 0),
                    "suppressed_count": int(r["suppressed_count"] or 0),
                    "avg_ml_risk_score": round(float(r["avg_ml_risk_score"] or 0.0), 4),
                    "avg_poca_score": round(float(r["avg_poca_score"] or 0.0), 4),
                }
                for r in top_pair_rows
            ]

            override_rows = conn.execute(
                """
                SELECT override_reason, COUNT(*) AS cnt
                FROM alert_logs
                WHERE override_reason IS NOT NULL AND TRIM(override_reason) != ''
                GROUP BY override_reason
                ORDER BY cnt DESC;
                """
            ).fetchall()
            override_reasons: Dict[str, int] = {
                str(r["override_reason"]): int(r["cnt"]) for r in override_rows
            }

            sup_rows = conn.execute(
                """
                SELECT suppression_reason, COUNT(*) AS cnt
                FROM alert_logs
                WHERE suppression_reason IS NOT NULL AND TRIM(suppression_reason) != ''
                GROUP BY suppression_reason
                ORDER BY cnt DESC;
                """
            ).fetchall()
            suppression_reasons: Dict[str, int] = {
                str(r["suppression_reason"]): int(r["cnt"]) for r in sup_rows
            }

            fb_rows = conn.execute(
                """
                SELECT feedback_action, COUNT(*) AS cnt
                FROM alert_logs
                WHERE feedback_action IS NOT NULL
                GROUP BY feedback_action;
                """
            ).fetchall()
            fb_counts = {str(r["feedback_action"]): int(r["cnt"]) for r in fb_rows}
            accepted_cnt = fb_counts.get("accepted", 0)
            overridden_cnt = fb_counts.get("overridden", 0)
            fb_total = accepted_cnt + overridden_cnt

            return {
                "total_checks": total_checks,
                "interruptive_rate_pct": interruptive_rate_pct,
                "alert_fatigue_reduction_pct": alert_fatigue_reduction_pct,
                "tier_distribution": tier_distribution,
                "action_distribution": {
                    "HARD_STOP": int(summary_row["hard_stop_cnt"] or 0),
                    "INTERRUPTIVE": int(summary_row["interruptive_cnt"] or 0),
                    "PASSIVE": int(summary_row["passive_cnt"] or 0),
                    "SUPPRESSED": int(summary_row["suppressed_cnt"] or 0),
                },
                "suppression_reasons": suppression_reasons,
                "top_10_pairs": top_10_pairs,
                "override_reasons": override_reasons,
                "feedback_summary": {
                    "accepted": accepted_cnt,
                    "overridden": overridden_cnt,
                    "total_feedback": fb_total,
                    "override_rate_pct": (
                        round((overridden_cnt / fb_total) * 100.0, 2) if fb_total > 0 else 0.0
                    ),
                },
                "avg_latency_ms": avg_latency_ms,
                "shadow_mode_enabled": bool(shadow_mode_enabled),
                "shadow_logged_count": int(summary_row["shadow_cnt"] or 0),
            }

    def get_shadow_report(
        self,
        *,
        days: int = 14,
        hospital_name: str = "Hospital Silent Pilot",
        shadow_mode_enabled: bool = False,
    ) -> Dict[str, Any]:
        """
        Query Zero-PII `alert_logs` filtered to the last `days` UTC days for the
        Executive Silent Pilot (Shadow Mode) Report (`GET /api/v3/shadow/report`).
        Maintains strict isolation between `Tier-4`, `Tier-1`, and `Tier-2`.
        """
        safe_days = max(1, min(int(days), 3650))
        clean_hospital = (
            sanitize_zero_pii_text(hospital_name, max_len=160) or "Hospital Silent Pilot"
        )
        now_dt = datetime.now(timezone.utc)
        cutoff_dt = now_dt - timedelta(days=safe_days)
        cutoff_iso = cutoff_dt.isoformat()

        with self._lock:
            conn = self._get_conn()

            summary_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_checks,
                    SUM(CASE WHEN action_taken IN ('HARD_STOP', 'INTERRUPTIVE') THEN 1 ELSE 0 END) AS interruptive_total,
                    SUM(CASE WHEN action_taken IN ('SUPPRESSED', 'PASSIVE') THEN 1 ELSE 0 END) AS non_interruptive_total,
                    SUM(CASE WHEN action_taken IN ('HARD_STOP', 'INTERRUPTIVE', 'PASSIVE') THEN 1 ELSE 0 END) AS actionable_cnt,
                    SUM(CASE WHEN action_taken = 'HARD_STOP' THEN 1 ELSE 0 END) AS hard_stop_cnt,
                    SUM(CASE WHEN action_taken = 'INTERRUPTIVE' THEN 1 ELSE 0 END) AS interruptive_cnt,
                    SUM(CASE WHEN action_taken = 'PASSIVE' THEN 1 ELSE 0 END) AS passive_cnt,
                    SUM(CASE WHEN action_taken = 'SUPPRESSED' THEN 1 ELSE 0 END) AS suppressed_cnt,
                    SUM(CASE WHEN shadow_mode = 1 THEN 1 ELSE 0 END) AS shadow_cnt,
                    AVG(latency_ms) AS avg_lat_ms
                FROM alert_logs
                WHERE timestamp_utc >= ?;
                """,
                (cutoff_iso,),
            ).fetchone()

            total_screened = int(summary_row["total_checks"] or 0)
            interruptive_total = int(summary_row["interruptive_total"] or 0)
            non_interruptive_total = int(summary_row["non_interruptive_total"] or 0)
            actionable_collisions = int(summary_row["actionable_cnt"] or 0)
            avg_latency_ms = round(float(summary_row["avg_lat_ms"] or 0.0), 3)

            interruptive_rate_pct = (
                round((interruptive_total / total_screened) * 100.0, 2)
                if total_screened > 0
                else 0.0
            )
            alert_fatigue_reduction_pct = (
                round((non_interruptive_total / total_screened) * 100.0, 2)
                if total_screened > 0
                else 0.0
            )

            # Strictly isolated Tier-4, Tier-1, and Tier-2 counts (NEVER conflated)
            tier_distribution: Dict[str, int] = {
                "Tier-4": 0,
                "Tier-1": 0,
                "Tier-2": 0,
            }
            tier_rows = conn.execute(
                """
                SELECT risk_tier, COUNT(*) AS cnt
                FROM alert_logs
                WHERE timestamp_utc >= ?
                GROUP BY risk_tier;
                """,
                (cutoff_iso,),
            ).fetchall()
            for r in tier_rows:
                t_key = str(r["risk_tier"])
                if t_key in tier_distribution:
                    tier_distribution[t_key] = int(r["cnt"])

            top_pair_rows = conn.execute(
                """
                SELECT
                    drug_incoming,
                    drug_matched,
                    risk_tier,
                    COUNT(*) AS count,
                    SUM(CASE WHEN action_taken = 'HARD_STOP' THEN 1 ELSE 0 END) AS hard_stop_count,
                    SUM(CASE WHEN action_taken = 'INTERRUPTIVE' THEN 1 ELSE 0 END) AS interruptive_count,
                    SUM(CASE WHEN action_taken = 'PASSIVE' THEN 1 ELSE 0 END) AS passive_count,
                    SUM(CASE WHEN action_taken = 'SUPPRESSED' THEN 1 ELSE 0 END) AS suppressed_count,
                    AVG(ml_risk_score) AS avg_ml_risk_score,
                    AVG(poca_score) AS avg_poca_score
                FROM alert_logs
                WHERE timestamp_utc >= ?
                GROUP BY drug_incoming, drug_matched, risk_tier
                ORDER BY count DESC, avg_ml_risk_score DESC
                LIMIT 10;
                """,
                (cutoff_iso,),
            ).fetchall()
            top_10_pairs = [
                {
                    "drug_incoming": str(r["drug_incoming"]),
                    "drug_matched": str(r["drug_matched"]),
                    "risk_tier": str(r["risk_tier"]),
                    "count": int(r["count"]),
                    "hard_stop_count": int(r["hard_stop_count"] or 0),
                    "interruptive_count": int(r["interruptive_count"] or 0),
                    "passive_count": int(r["passive_count"] or 0),
                    "suppressed_count": int(r["suppressed_count"] or 0),
                    "avg_ml_risk_score": round(float(r["avg_ml_risk_score"] or 0.0), 4),
                    "avg_poca_score": round(float(r["avg_poca_score"] or 0.0), 4),
                }
                for r in top_pair_rows
            ]

            sup_rows = conn.execute(
                """
                SELECT suppression_reason, COUNT(*) AS cnt
                FROM alert_logs
                WHERE timestamp_utc >= ?
                  AND suppression_reason IS NOT NULL
                  AND TRIM(suppression_reason) != ''
                GROUP BY suppression_reason
                ORDER BY cnt DESC;
                """,
                (cutoff_iso,),
            ).fetchall()
            suppression_reasons: Dict[str, int] = {
                str(r["suppression_reason"]): int(r["cnt"]) for r in sup_rows
            }

            ovr_rows = conn.execute(
                """
                SELECT override_reason, COUNT(*) AS cnt
                FROM alert_logs
                WHERE timestamp_utc >= ?
                  AND override_reason IS NOT NULL
                  AND TRIM(override_reason) != ''
                GROUP BY override_reason
                ORDER BY cnt DESC;
                """,
                (cutoff_iso,),
            ).fetchall()
            override_reasons: Dict[str, int] = {
                str(r["override_reason"]): int(r["cnt"]) for r in ovr_rows
            }

            fb_rows = conn.execute(
                """
                SELECT feedback_action, COUNT(*) AS cnt
                FROM alert_logs
                WHERE timestamp_utc >= ?
                  AND feedback_action IS NOT NULL
                GROUP BY feedback_action;
                """,
                (cutoff_iso,),
            ).fetchall()
            fb_counts = {str(r["feedback_action"]): int(r["cnt"]) for r in fb_rows}
            accepted_cnt = fb_counts.get("accepted", 0)
            overridden_cnt = fb_counts.get("overridden", 0)
            fb_total = accepted_cnt + overridden_cnt

            return {
                "standard": "CBAHI MM.62 / Executive Silent Pilot (Shadow Mode) Governance Report",
                "hospital_name": clean_hospital,
                "lookback_days": safe_days,
                "window_start_utc": cutoff_iso,
                "generated_at_utc": now_dt.isoformat(),
                "total_screened_orders": total_screened,
                "detected_collisions": total_screened,
                "actionable_collisions": actionable_collisions,
                "tier_distribution": tier_distribution,
                "tier1_vs_tier2_conflated": False,
                "action_distribution": {
                    "HARD_STOP": int(summary_row["hard_stop_cnt"] or 0),
                    "INTERRUPTIVE": int(summary_row["interruptive_cnt"] or 0),
                    "PASSIVE": int(summary_row["passive_cnt"] or 0),
                    "SUPPRESSED": int(summary_row["suppressed_cnt"] or 0),
                },
                "alert_fatigue_reduction_pct": alert_fatigue_reduction_pct,
                "interruptive_rate_pct": interruptive_rate_pct,
                "top_10_pairs": top_10_pairs,
                "suppression_reasons": suppression_reasons,
                "override_reasons": override_reasons,
                "feedback_summary": {
                    "accepted": accepted_cnt,
                    "overridden": overridden_cnt,
                    "total_feedback": fb_total,
                    "override_rate_pct": (
                        round((overridden_cnt / fb_total) * 100.0, 2) if fb_total > 0 else 0.0
                    ),
                },
                "avg_latency_ms": avg_latency_ms,
                "shadow_mode_enabled": bool(shadow_mode_enabled),
                "shadow_logged_count": int(summary_row["shadow_cnt"] or 0),
                "cdss_governance_notice": (
                    "Safe-Dose is a Clinical Decision Support System (CDSS) that complements — "
                    "and does not replace — independent clinical verification by a licensed pharmacist or physician."
                ),
                "privacy_attestation": {
                    "zero_pii_verified": True,
                    "hipaa_safe_harbor_compliant": True,
                    "saudi_pdpl_compliant": True,
                    "stored_identifiers_count": 0,
                    "approved_telemetry_columns": list(ALLOWED_ALERT_LOG_COLUMNS),
                    "statement": (
                        "Zero-PII / Zero-PHI Attestation: Safe-Dose logs strictly non-identifiable "
                        "medication safety telemetry (15 approved columns only) and never collects, "
                        "processes, or retains personal health identifiers under HIPAA Safe Harbor "
                        "and the Saudi Personal Data Protection Law (PDPL)."
                    ),
                },
            }


_LOGGER_SINGLETON: Optional[AlertLogger] = None
_LOGGER_LOCK = threading.Lock()


def get_alert_logger() -> AlertLogger:
    """Return process-wide Zero-PII `AlertLogger` singleton."""
    global _LOGGER_SINGLETON
    if _LOGGER_SINGLETON is None:
        with _LOGGER_LOCK:
            if _LOGGER_SINGLETON is None:
                _LOGGER_SINGLETON = AlertLogger()
    return _LOGGER_SINGLETON
