"""SQLite database layer for storing user assessment data and symptoms."""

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
"""


class SymptomDatabase:
    """Lightweight SQLite repository for patient data, symptoms, and predictions."""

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

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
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
        """Insert a new user symptom submission and prediction into the database table."""
        predictions = record.get("predictions", [])
        top_cond = predictions[0]["condition"] if predictions else ""
        top_conf = float(predictions[0]["confidence_percent"]) if predictions else 0.0

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_symptom_records (
                    prediction_id, created_at, patient_name, patient_age, patient_email,
                    raw_symptoms, matched_symptoms_json, duration, severity,
                    top_condition, top_confidence, predictions_json,
                    is_saved, saved_at, patient_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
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

    def get_by_prediction_id(self, prediction_id: str) -> Optional[dict[str, Any]]:
        """Fetch a single record by prediction_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM user_symptom_records WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_by_id(self, record_id: int) -> Optional[dict[str, Any]]:
        """Fetch a single record by primary key id."""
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
    ) -> Optional[dict[str, Any]]:
        """Mark an assessment as saved by the user and store optional notes."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE user_symptom_records
                SET is_saved = 1,
                    saved_at = COALESCE(saved_at, ?),
                    patient_note = CASE
                        WHEN ? != '' THEN ?
                        ELSE patient_note
                    END
                WHERE prediction_id = ?
                """,
                (saved_at, patient_note.strip(), patient_note.strip(), prediction_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_by_prediction_id(prediction_id)

    def unsave_record(self, prediction_id: str) -> bool:
        """Clear saved flag for a record (keeps assessment in database table)."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE user_symptom_records SET is_saved = 0, saved_at = NULL WHERE prediction_id = ?",
                (prediction_id,),
            )
            return cur.rowcount > 0

    def list_all(self, search: str = "", saved_only: bool = False) -> list[dict[str, Any]]:
        """List stored user data and symptom records (newest first), with optional search."""
        query = "SELECT * FROM user_symptom_records WHERE 1=1"
        params: list[Any] = []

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

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def delete_record(self, record_id: int) -> bool:
        """Delete a row permanently from the database table by integer ID."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_symptom_records WHERE id = ?",
                (record_id,),
            )
            return cur.rowcount > 0

    def delete_by_prediction_id(self, prediction_id: str) -> bool:
        """Delete a row permanently from the database table by prediction_id."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_symptom_records WHERE prediction_id = ?",
                (prediction_id,),
            )
            return cur.rowcount > 0

    def get_stats(self) -> dict[str, int]:
        """Return summary row counts from the database table."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM user_symptom_records").fetchone()[0]
            saved = conn.execute(
                "SELECT COUNT(*) FROM user_symptom_records WHERE is_saved = 1"
            ).fetchone()[0]
        return {"total_records": int(total), "saved_records": int(saved)}
