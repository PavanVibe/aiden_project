from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "healthtrack.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_symptom_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT '',
    prediction_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    patient_name TEXT NOT NULL DEFAULT 'Anonymous',
    patient_age INTEGER,
    patient_email TEXT DEFAULT '',
    raw_symptoms TEXT NOT NULL,
    matched_symptoms_json TEXT NOT NULL,
    duration TEXT,
    severity TEXT,
    top_condition TEXT NOT NULL,
    top_confidence REAL NOT NULL,
    predictions_json TEXT NOT NULL,
    is_saved INTEGER NOT NULL DEFAULT 0,
    saved_at TEXT,
    patient_note TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_records_created_at ON user_symptom_records (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_records_is_saved ON user_symptom_records (is_saved);

CREATE TABLE IF NOT EXISTS daily_health_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT '',
    log_id TEXT NOT NULL UNIQUE,
    entry_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    patient_name TEXT NOT NULL DEFAULT 'Anonymous',
    diet_quality TEXT NOT NULL,
    meals_summary TEXT NOT NULL,
    water_glasses INTEGER NOT NULL DEFAULT 0,
    activity_level TEXT NOT NULL,
    activity_minutes INTEGER NOT NULL DEFAULT 0,
    activity_type TEXT NOT NULL DEFAULT '',
    sleep_hours REAL,
    no_symptoms INTEGER NOT NULL DEFAULT 0,
    raw_symptoms TEXT NOT NULL,
    matched_symptoms_json TEXT NOT NULL,
    top_condition TEXT NOT NULL,
    top_confidence REAL NOT NULL,
    predictions_json TEXT NOT NULL,
    wellness_score INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_daily_entry_date ON daily_health_logs (entry_date DESC, id DESC);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);

CREATE TABLE IF NOT EXISTS revoked_tokens (
    jti TEXT PRIMARY KEY,
    expires_at INTEGER NOT NULL
);
"""


class SymptomDatabase:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            for table in ("user_symptom_records", "daily_health_logs"):
                cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if "user_id" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "user_id": row["user_id"] or "",
            "prediction_id": row["prediction_id"],
            "created_at": row["created_at"],
            "patient_name": row["patient_name"],
            "patient_age": row["patient_age"],
            "patient_email": row["patient_email"] or "",
            "raw_input": row["raw_symptoms"],
            "raw_symptoms": row["raw_symptoms"],
            "matched_symptoms": json.loads(row["matched_symptoms_json"]),
            "duration": row["duration"],
            "severity": row["severity"],
            "top_condition": row["top_condition"],
            "top_confidence": row["top_confidence"],
            "predictions": json.loads(row["predictions_json"]),
            "is_saved": bool(row["is_saved"]),
            "saved_at": row["saved_at"],
            "patient_note": row["patient_note"] or "",
        }

    def insert_record(self, record: dict[str, Any]) -> dict[str, Any]:
        predictions = record.get("predictions", [])
        top_cond = predictions[0]["condition"] if predictions else ""
        top_conf = float(predictions[0]["confidence_percent"]) if predictions else 0.0

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_symptom_records (
                    user_id, prediction_id, created_at, patient_name, patient_age, patient_email,
                    raw_symptoms, matched_symptoms_json, duration, severity,
                    top_condition, top_confidence, predictions_json,
                    is_saved, saved_at, patient_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("user_id") or "",
                    record["prediction_id"],
                    record["created_at"],
                    record.get("patient_name") or "Anonymous",
                    record.get("patient_age"),
                    record.get("patient_email") or "",
                    record["raw_input"],
                    json.dumps(record["matched_symptoms"]),
                    record.get("duration"),
                    record.get("severity"),
                    top_cond,
                    top_conf,
                    json.dumps(predictions),
                    1 if record.get("is_saved") else 0,
                    record.get("saved_at"),
                    record.get("patient_note") or "",
                ),
            )
        stored = self.get_by_prediction_id(record["prediction_id"])
        assert stored is not None
        return stored

    def get_by_prediction_id(
        self, prediction_id: str, user_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        query = "SELECT * FROM user_symptom_records WHERE prediction_id = ?"
        params: list[Any] = [prediction_id]
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_by_id(self, record_id: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM user_symptom_records WHERE id = ?",
                (record_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def mark_saved(
        self,
        prediction_id: str,
        saved_at: str,
        patient_note: str = "",
        user_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        query = """
            UPDATE user_symptom_records
            SET is_saved = 1,
                saved_at = COALESCE(saved_at, ?),
                patient_note = CASE
                    WHEN ? != '' THEN ?
                    ELSE patient_note
                END
            WHERE prediction_id = ?
        """
        params: list[Any] = [saved_at, patient_note.strip(), patient_note.strip(), prediction_id]
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        with self._connect() as conn:
            cur = conn.execute(query, params)
            if cur.rowcount == 0:
                return None
        return self.get_by_prediction_id(prediction_id, user_id=user_id)

    def unsave_record(self, prediction_id: str, user_id: Optional[str] = None) -> bool:
        query = "UPDATE user_symptom_records SET is_saved = 0, saved_at = NULL WHERE prediction_id = ?"
        params: list[Any] = [prediction_id]
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        with self._connect() as conn:
            cur = conn.execute(query, params)
            return cur.rowcount > 0

    def list_all(
        self,
        search: str = "",
        saved_only: bool = False,
        user_id: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM user_symptom_records WHERE 1=1"
        params: list[Any] = []

        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)

        if saved_only:
            query += " AND is_saved = 1"

        if search.strip():
            like_term = f"%{search.strip()}%"
            query += (
                " AND (patient_name LIKE ? OR patient_email LIKE ? "
                "OR raw_symptoms LIKE ? OR top_condition LIKE ? OR patient_note LIKE ?)"
            )
            params.extend([like_term, like_term, like_term, like_term, like_term])

        query += " ORDER BY id DESC"
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([int(limit), max(0, int(offset))])

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def count_records(
        self,
        search: str = "",
        saved_only: bool = False,
        user_id: Optional[str] = None,
    ) -> int:
        query = "SELECT COUNT(*) FROM user_symptom_records WHERE 1=1"
        params: list[Any] = []
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        if saved_only:
            query += " AND is_saved = 1"
        if search.strip():
            like_term = f"%{search.strip()}%"
            query += (
                " AND (patient_name LIKE ? OR patient_email LIKE ? "
                "OR raw_symptoms LIKE ? OR top_condition LIKE ? OR patient_note LIKE ?)"
            )
            params.extend([like_term, like_term, like_term, like_term, like_term])
        with self._connect() as conn:
            return int(conn.execute(query, params).fetchone()[0])

    def delete_record(self, record_id: int, user_id: Optional[str] = None) -> bool:
        query = "DELETE FROM user_symptom_records WHERE id = ?"
        params: list[Any] = [record_id]
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        with self._connect() as conn:
            cur = conn.execute(query, params)
            return cur.rowcount > 0

    def delete_by_prediction_id(self, prediction_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_symptom_records WHERE prediction_id = ?",
                (prediction_id,),
            )
            return cur.rowcount > 0

    def get_stats(self, user_id: Optional[str] = None) -> dict[str, int]:
        where = " WHERE user_id = ?" if user_id else ""
        saved_where = " WHERE is_saved = 1 AND user_id = ?" if user_id else " WHERE is_saved = 1"
        params = (user_id,) if user_id else ()
        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM user_symptom_records{where}", params).fetchone()[0]
            saved = conn.execute(f"SELECT COUNT(*) FROM user_symptom_records{saved_where}", params).fetchone()[0]
            daily = conn.execute(f"SELECT COUNT(*) FROM daily_health_logs{where}", params).fetchone()[0]
        return {
            "total_records": int(total),
            "saved_records": int(saved),
            "daily_logs": int(daily),
        }

    @staticmethod
    def _row_to_daily_log(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "user_id": row["user_id"] or "",
            "log_id": row["log_id"],
            "entry_date": row["entry_date"],
            "created_at": row["created_at"],
            "patient_name": row["patient_name"],
            "diet_quality": row["diet_quality"],
            "meals_summary": row["meals_summary"],
            "water_glasses": row["water_glasses"],
            "activity_level": row["activity_level"],
            "activity_minutes": row["activity_minutes"],
            "activity_type": row["activity_type"] or "",
            "sleep_hours": row["sleep_hours"],
            "no_symptoms": bool(row["no_symptoms"]),
            "raw_symptoms": row["raw_symptoms"],
            "matched_symptoms": json.loads(row["matched_symptoms_json"]),
            "top_condition": row["top_condition"],
            "top_confidence": row["top_confidence"],
            "predictions": json.loads(row["predictions_json"]),
            "wellness_score": row["wellness_score"],
        }

    def insert_daily_log(self, log: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_health_logs (
                    user_id, log_id, entry_date, created_at, patient_name,
                    diet_quality, meals_summary, water_glasses,
                    activity_level, activity_minutes, activity_type, sleep_hours,
                    no_symptoms, raw_symptoms, matched_symptoms_json,
                    top_condition, top_confidence, predictions_json, wellness_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.get("user_id") or "",
                    log["log_id"],
                    log["entry_date"],
                    log["created_at"],
                    log.get("patient_name") or "Anonymous",
                    log["diet_quality"],
                    log["meals_summary"],
                    int(log["water_glasses"]),
                    log["activity_level"],
                    int(log["activity_minutes"]),
                    log.get("activity_type") or "",
                    log.get("sleep_hours"),
                    1 if log.get("no_symptoms") else 0,
                    log["raw_symptoms"],
                    json.dumps(log["matched_symptoms"]),
                    log["top_condition"],
                    float(log["top_confidence"]),
                    json.dumps(log["predictions"]),
                    int(log["wellness_score"]),
                ),
            )
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM daily_health_logs WHERE log_id = ?",
                (log["log_id"],),
            ).fetchone()
        assert row is not None
        return self._row_to_daily_log(row)

    def update_daily_log_prediction(
        self,
        log_id: str,
        matched_symptoms: list[str],
        top_condition: str,
        top_confidence: float,
        predictions: list[dict[str, Any]],
        wellness_score: int,
    ) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE daily_health_logs
                SET matched_symptoms_json = ?,
                    top_condition = ?,
                    top_confidence = ?,
                    predictions_json = ?,
                    wellness_score = ?
                WHERE log_id = ?
                """,
                (
                    json.dumps(matched_symptoms),
                    top_condition,
                    float(top_confidence),
                    json.dumps(predictions),
                    int(wellness_score),
                    log_id,
                ),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM daily_health_logs WHERE log_id = ?",
                (log_id,),
            ).fetchone()
        return self._row_to_daily_log(row) if row is not None else None

    def list_daily_logs(
        self,
        patient_name: str = "",
        ascending: bool = False,
        user_id: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM daily_health_logs WHERE 1=1"
        params: list[Any] = []
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        if patient_name.strip():
            query += " AND patient_name LIKE ?"
            params.append(f"%{patient_name.strip()}%")
        order = "ASC" if ascending else "DESC"
        query += f" ORDER BY entry_date {order}, id {order}"
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([int(limit), max(0, int(offset))])
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_daily_log(row) for row in rows]

    def count_daily_logs(
        self,
        patient_name: str = "",
        user_id: Optional[str] = None,
    ) -> int:
        query = "SELECT COUNT(*) FROM daily_health_logs WHERE 1=1"
        params: list[Any] = []
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        if patient_name.strip():
            query += " AND patient_name LIKE ?"
            params.append(f"%{patient_name.strip()}%")
        with self._connect() as conn:
            return int(conn.execute(query, params).fetchone()[0])

    def delete_daily_log(self, log_id_int: int, user_id: Optional[str] = None) -> bool:
        query = "DELETE FROM daily_health_logs WHERE id = ?"
        params: list[Any] = [log_id_int]
        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        with self._connect() as conn:
            cur = conn.execute(query, params)
            return cur.rowcount > 0

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "full_name": row["full_name"],
            "email": row["email"],
            "password_hash": row["password_hash"],
            "created_at": row["created_at"],
        }

    def create_user(
        self,
        user_id: str,
        full_name: str,
        email: str,
        password_hash: str,
        created_at: str,
    ) -> dict[str, Any]:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, full_name, email, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, full_name, norm_email, password_hash, created_at),
            )
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_user(row)

    def get_user_by_email(self, email: str) -> Optional[dict[str, Any]]:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (norm_email,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def revoke_token(self, jti: str, expires_at: int, now_ts: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now_ts,))
            conn.execute(
                "INSERT OR IGNORE INTO revoked_tokens (jti, expires_at) VALUES (?, ?)",
                (jti, expires_at),
            )

    def is_token_revoked(self, jti: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE jti = ?",
                (jti,),
            ).fetchone()
        return row is not None
