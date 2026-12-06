"""Privacy-First Local SQLite Audit Logger (LGPD / GDPR Privacy by Design).

Stores strictly anonymized scan telemetry:
    timestamp, language, risk_score, classification, url_count,
    triggered_vectors, used_llm

Raw email bodies, headers, subjects, senders, and raw URLs are NEVER persisted.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

VALID_FEEDBACK_VALUES = {"confirmed", "false_positive"}


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "audit_logs.db"


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str | None = None) -> Path:
    """Initialize the local privacy-first SQLite audit database."""
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                language TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                classification TEXT NOT NULL,
                url_count INTEGER NOT NULL,
                triggered_vectors TEXT NOT NULL,
                used_llm INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyst_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id INTEGER NOT NULL UNIQUE,
                feedback TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (scan_id) REFERENCES scan_audit_logs(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()
    return path


def log_scan(
    language: str,
    risk_score: int,
    classification: str,
    url_count: int,
    triggered_vectors: List[str],
    used_llm: bool,
    db_path: Path | str | None = None,
) -> int:
    """Record a single anonymized scan event. Raw content is intentionally excluded."""
    init_db(db_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    vectors_json = json.dumps(list(triggered_vectors), ensure_ascii=False)

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_audit_logs (
                timestamp,
                language,
                risk_score,
                classification,
                url_count,
                triggered_vectors,
                used_llm
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                language,
                int(risk_score),
                str(classification).lower(),
                int(url_count),
                vectors_json,
                1 if used_llm else 0,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def record_feedback(
    scan_id: int,
    feedback: str,
    db_path: Path | str | None = None,
) -> None:
    """Record or update Human-in-the-Loop analyst feedback for a logged scan."""
    normalized = str(feedback).strip().lower()
    if normalized not in VALID_FEEDBACK_VALUES:
        raise ValueError(f"Invalid analyst feedback '{feedback}'. Expected one of {sorted(VALID_FEEDBACK_VALUES)}.")

    init_db(db_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analyst_feedback (scan_id, feedback, timestamp)
            VALUES (?, ?, ?)
            ON CONFLICT(scan_id) DO UPDATE SET
                feedback = excluded.feedback,
                timestamp = excluded.timestamp
            """,
            (int(scan_id), normalized, timestamp),
        )
        conn.commit()


def fetch_recent_logs(
    limit: int = 100,
    db_path: Path | str | None = None,
) -> List[Dict[str, Any]]:
    """Retrieve recent anonymized audit logs ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.timestamp, s.language, s.risk_score, s.classification,
                   s.url_count, s.triggered_vectors, s.used_llm,
                   f.feedback AS analyst_feedback
            FROM scan_audit_logs s
            LEFT JOIN analyst_feedback f ON f.scan_id = s.id
            ORDER BY s.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()

    results: List[Dict[str, Any]] = []
    for row in rows:
        try:
            vectors = json.loads(row["triggered_vectors"])
            if not isinstance(vectors, list):
                vectors = []
        except json.JSONDecodeError:
            vectors = []

        results.append(
            {
                "id": int(row["id"]),
                "timestamp": str(row["timestamp"]),
                "language": str(row["language"]),
                "risk_score": int(row["risk_score"]),
                "classification": str(row["classification"]),
                "url_count": int(row["url_count"]),
                "triggered_vectors": vectors,
                "used_llm": bool(row["used_llm"]),
                "analyst_feedback": str(row["analyst_feedback"]) if row["analyst_feedback"] else None,
            }
        )
    return results


def get_analytics_summary(db_path: Path | str | None = None) -> Dict[str, Any]:
    """Compute executive SOC KPIs, threat vector counts, and analyst precision from SQLite."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT risk_score, classification, triggered_vectors, used_llm
            FROM scan_audit_logs
            """
        ).fetchall()
        fb_rows = conn.execute(
            """
            SELECT feedback
            FROM analyst_feedback
            """
        ).fetchall()

    feedback_total = len(fb_rows)
    feedback_confirmed = sum(1 for r in fb_rows if str(r["feedback"]).lower() == "confirmed")
    feedback_false_positive = sum(1 for r in fb_rows if str(r["feedback"]).lower() == "false_positive")
    model_precision: Optional[float] = (
        round((feedback_confirmed / feedback_total) * 100.0, 1)
        if feedback_total > 0
        else None
    )

    total_scans = len(rows)
    if total_scans == 0:
        return {
            "total_scans": 0,
            "high_risk_count": 0,
            "high_risk_rate": 0.0,
            "avg_risk_score": 0.0,
            "llm_assisted_rate": 0.0,
            "vector_counts": {},
            "classification_counts": {"low": 0, "medium": 0, "high": 0, "critical": 0},
            "feedback_total": feedback_total,
            "feedback_confirmed": feedback_confirmed,
            "feedback_false_positive": feedback_false_positive,
            "model_precision": model_precision,
        }

    high_risk_count = 0
    total_score = 0
    llm_count = 0
    vector_counter: Counter[str] = Counter()
    class_counter: Counter[str] = Counter({"low": 0, "medium": 0, "high": 0, "critical": 0})

    for row in rows:
        score = int(row["risk_score"])
        cls = str(row["classification"]).lower()
        total_score += score
        class_counter[cls] += 1
        if cls in {"high", "critical"}:
            high_risk_count += 1
        if row["used_llm"]:
            llm_count += 1
        try:
            vecs = json.loads(row["triggered_vectors"])
            if isinstance(vecs, list):
                vector_counter.update(vecs)
        except json.JSONDecodeError:
            pass

    return {
        "total_scans": total_scans,
        "high_risk_count": high_risk_count,
        "high_risk_rate": round((high_risk_count / total_scans) * 100.0, 1),
        "avg_risk_score": round(total_score / total_scans, 1),
        "llm_assisted_rate": round((llm_count / total_scans) * 100.0, 1),
        "vector_counts": dict(vector_counter.most_common()),
        "classification_counts": dict(class_counter),
        "feedback_total": feedback_total,
        "feedback_confirmed": feedback_confirmed,
        "feedback_false_positive": feedback_false_positive,
        "model_precision": model_precision,
    }


def clear_logs(db_path: Path | str | None = None) -> None:
    """Clear all audit log and analyst feedback entries (useful for resetting demos)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM analyst_feedback")
        conn.execute("DELETE FROM scan_audit_logs")
        conn.commit()
