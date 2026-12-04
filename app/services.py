"""Application service layer for prediction orchestration, validation, and database storage."""

from __future__ import annotations

import csv
import io
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from app.database import DEFAULT_DB_PATH, SymptomDatabase
from app.validators import (
    EMPTY_SYMPTOM_ERROR,
    EmptySymptomError,
    InputValidationError,
    is_valid_prediction_id,
    validate_duration,
    validate_patient_age,
    validate_patient_email,
    validate_patient_name,
    validate_patient_note,
    validate_severity,
    validate_symptoms,
)
from ml.model import PredictionUnavailableError, SymptomNaiveBayesClassifier
from ml.train import DEFAULT_DATASET_PATH, DEFAULT_EVAL_PATH, DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)

PREDICTION_ERROR = "Unable to predict conditions at this time"
MEDICAL_DISCLAIMER = (
    "HealthTrack AI provides informational insights from a prototype machine learning model "
    "trained on a mock dataset. This is not a medical diagnosis. Please consult a qualified "
    "healthcare provider for clinical advice, diagnosis, or treatment."
)

# Curated high-frequency symptoms shown as quick-pick buttons on the symptom form
FEATURED_SYMPTOMS = [
    "fever",
    "cough",
    "sore throat",
    "runny nose",
    "headache",
    "fatigue",
    "nausea",
    "shortness of breath",
    "body aches",
    "sneezing",
    "nasal congestion",
    "chills",
    "dizziness",
    "heartburn",
    "wheezing",
    "burning urination",
]


class SymptomService:
    """Coordinates ML inference, condition enrichment, and SQLite database persistence."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        dataset_path: Path = DEFAULT_DATASET_PATH,
        eval_path: Path = DEFAULT_EVAL_PATH,
        db_path: Optional[Path] = None,
    ):
        self.model_path = Path(model_path)
        self.dataset_path = Path(dataset_path)
        self.eval_path = Path(eval_path)
        self.db = SymptomDatabase(db_path or DEFAULT_DB_PATH)
        self.model: Optional[SymptomNaiveBayesClassifier] = None
        self.condition_metadata: dict[str, dict[str, Any]] = {}
        self.evaluation_report: dict[str, Any] = {}
        self._load_resources()

    def _load_resources(self) -> None:
        """Load trained classifier, condition metadata, and evaluation report if available."""
        try:
            if self.dataset_path.exists():
                dataset = json.loads(self.dataset_path.read_text(encoding="utf-8"))
                self.condition_metadata = {
                    item["name"]: item for item in dataset.get("conditions", [])
                }
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to load condition metadata: %s", exc)
            self.condition_metadata = {}

        try:
            if self.eval_path.exists():
                self.evaluation_report = json.loads(self.eval_path.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to load evaluation report: %s", exc)
            self.evaluation_report = {}

        try:
            if self.model_path.exists():
                self.model = SymptomNaiveBayesClassifier.load(self.model_path)
            else:
                logger.warning("Model artifact missing at %s", self.model_path)
                self.model = None
        except Exception as exc:
            logger.exception("Failed to load ML model artifact: %s", exc)
            self.model = None

    @staticmethod
    def normalize_raw_symptoms(symptoms: Union[str, list[str], None]) -> tuple[Union[str, list[str]], str]:
        """Validate symptoms and return (model_input, display_string)."""
        return validate_symptoms(symptoms)

    def get_available_symptoms(self) -> dict[str, Any]:
        """Return featured quick-pick symptoms and full known vocabulary."""
        vocab = list(self.model.vectorizer.vocabulary) if self.model else []
        featured = [s for s in FEATURED_SYMPTOMS if not vocab or s in vocab]
        return {
            "featured": featured,
            "vocabulary": vocab,
        }

    def predict_conditions(
        self,
        symptoms: Union[str, list[str], None],
        patient_name: Optional[str] = None,
        patient_age: Union[int, str, None] = None,
        patient_email: Optional[str] = None,
        duration: Optional[str] = None,
        severity: Optional[str] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Validate all user inputs, run ML prediction, enrich results, and store in SQLite DB.
        """
        model_input, raw_display = self.normalize_raw_symptoms(symptoms)
        clean_name = validate_patient_name(patient_name)
        clean_age = validate_patient_age(patient_age)
        clean_email = validate_patient_email(patient_email)
        clean_duration = validate_duration(duration)
        clean_severity = validate_severity(severity)

        if self.model is None or not self.model.is_fitted:
            raise PredictionUnavailableError(PREDICTION_ERROR)

        try:
            raw_result = self.model.predict(model_input, top_k=top_k)
        except PredictionUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error during model prediction: %s", exc)
            raise PredictionUnavailableError(PREDICTION_ERROR) from exc

        predictions = raw_result.get("predictions", [])
        if len(predictions) < 3:
            raise PredictionUnavailableError(PREDICTION_ERROR)

        enriched_predictions: list[dict[str, Any]] = []
        for item in predictions:
            meta = self.condition_metadata.get(item["condition"], {})
            enriched_predictions.append(
                {
                    "condition": item["condition"],
                    "confidence": item["confidence"],
                    "confidence_percent": item["confidence_percent"],
                    "matching_symptoms": item["matching_symptoms"],
                    "category": meta.get("category", "General"),
                    "urgency": meta.get("urgency", "Routine"),
                    "description": meta.get("description", ""),
                    "guidance": meta.get("guidance", ""),
                }
            )

        prediction_id = uuid.uuid4().hex[:12]

        record = {
            "prediction_id": prediction_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "patient_name": clean_name,
            "patient_age": clean_age,
            "patient_email": clean_email,
            "raw_input": raw_display,
            "matched_symptoms": raw_result["matched_symptoms"],
            "unrecognized_inputs": raw_result["unrecognized_inputs"],
            "duration": clean_duration,
            "severity": clean_severity,
            "predictions": enriched_predictions,
            "disclaimer": MEDICAL_DISCLAIMER,
        }
        stored = self.db.insert_record(record)
        stored["unrecognized_inputs"] = raw_result["unrecognized_inputs"]
        stored["disclaimer"] = MEDICAL_DISCLAIMER
        return stored

    def get_prediction(self, prediction_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a stored prediction assessment from the database."""
        if not is_valid_prediction_id(prediction_id):
            return None
        record = self.db.get_by_prediction_id(prediction_id)
        if record is None:
            return None
        record["unrecognized_inputs"] = []
        record["disclaimer"] = MEDICAL_DISCLAIMER
        return record

    def save_result(self, prediction_id: str, patient_note: str = "") -> dict[str, Any]:
        """Mark an assessment record as saved in the database after validating note input."""
        if not is_valid_prediction_id(prediction_id):
            raise KeyError("Prediction session not found.")
        clean_note = validate_patient_note(patient_note)
        saved_at = datetime.now(timezone.utc).isoformat()
        updated = self.db.mark_saved(
            prediction_id=prediction_id,
            saved_at=saved_at,
            patient_note=clean_note,
        )
        if updated is None:
            raise KeyError("Prediction session not found.")

        return {
            **updated,
            "saved_id": updated["prediction_id"],
            "saved_at": updated["saved_at"] or saved_at,
        }

    def list_saved_results(self) -> list[dict[str, Any]]:
        """Return all saved assessment records from the database (newest first)."""
        rows = self.db.list_all(saved_only=True)
        return [{**row, "saved_id": row["prediction_id"]} for row in rows]

    def delete_saved_result(self, saved_id: str) -> bool:
        """Unmark a saved assessment record (while retaining history or removing if needed)."""
        return self.db.unsave_record(saved_id)

    def list_all_records(self, search: str = "", saved_only: bool = False) -> list[dict[str, Any]]:
        """List all user data and symptom records stored in the database table."""
        return self.db.list_all(search=search, saved_only=saved_only)

    def delete_database_record(self, record_id: int) -> bool:
        """Permanently delete a record row from the SQLite database table."""
        return self.db.delete_record(record_id)

    def get_database_stats(self) -> dict[str, int]:
        """Return total and saved row counts from the database table."""
        return self.db.get_stats()

    def export_records_csv(self) -> str:
        """Export all database rows to CSV format."""
        records = self.db.list_all()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "id",
                "prediction_id",
                "created_at",
                "patient_name",
                "patient_age",
                "patient_email",
                "raw_symptoms",
                "matched_symptoms",
                "duration",
                "severity",
                "top_condition",
                "top_confidence_percent",
                "is_saved",
                "patient_note",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec["id"],
                    rec["prediction_id"],
                    rec["created_at"],
                    rec["patient_name"],
                    rec["patient_age"] if rec["patient_age"] is not None else "",
                    rec["patient_email"],
                    rec["raw_symptoms"],
                    "; ".join(rec["matched_symptoms"]),
                    rec["duration"] or "",
                    rec["severity"] or "",
                    rec["top_condition"],
                    rec["top_confidence"],
                    "Yes" if rec["is_saved"] else "No",
                    rec["patient_note"],
                ]
            )
        return output.getvalue()

    def format_text_report(self, prediction_id: str) -> Optional[str]:
        """Generate a clean plain-text pre-visit summary for a healthcare appointment."""
        record = self.get_prediction(prediction_id)
        if record is None:
            return None

        lines = [
            "============================================================",
            "HEALTHTRACK AI - PRE-VISIT SYMPTOM ASSESSMENT SUMMARY",
            "============================================================",
            f"Assessment ID : {record['prediction_id']}",
            f"Patient       : {record.get('patient_name', 'Anonymous')}",
        ]
        if record.get("patient_age") is not None:
            lines.append(f"Age           : {record['patient_age']}")
        if record.get("patient_email"):
            lines.append(f"Email         : {record['patient_email']}")
        lines.extend(
            [
                f"Generated At  : {record.get('created_at', '')}",
                f"Reported Input: {record['raw_input']}",
                f"Matched Terms : {', '.join(record['matched_symptoms'])}",
            ]
        )
        if record.get("duration"):
            lines.append(f"Duration      : {record['duration']}")
        if record.get("severity"):
            lines.append(f"Severity      : {record['severity']}")
        if record.get("patient_note"):
            lines.append(f"Patient Note  : {record['patient_note']}")

        lines.extend(["", "POTENTIAL CONDITIONS (ML MODEL ESTIMATES)", "------------------------------------------------------------"])
        for rank, pred in enumerate(record["predictions"], start=1):
            lines.append(
                f"{rank}. {pred['condition']} — {pred['confidence_percent']:.1f}% confidence ({pred['urgency']})"
            )
            if pred.get("description"):
                lines.append(f"   Summary : {pred['description']}")
            if pred.get("guidance"):
                lines.append(f"   Guidance: {pred['guidance']}")
            lines.append("")

        lines.extend(
            [
                "DISCLAIMER",
                "------------------------------------------------------------",
                MEDICAL_DISCLAIMER,
                "",
            ]
        )
        return "\n".join(lines)
