"""Application service layer for prediction orchestration, validation, and saved assessments."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from ml.model import PredictionUnavailableError, SymptomNaiveBayesClassifier
from ml.train import DEFAULT_DATASET_PATH, DEFAULT_EVAL_PATH, DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)

EMPTY_SYMPTOM_ERROR = "Please enter at least one symptom"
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


class EmptySymptomError(ValueError):
    """Raised when the user submits without entering any symptom."""

    def __init__(self, message: str = EMPTY_SYMPTOM_ERROR):
        super().__init__(message)


class SymptomService:
    """Coordinates ML inference, condition enrichment, and saved result persistence."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        dataset_path: Path = DEFAULT_DATASET_PATH,
        eval_path: Path = DEFAULT_EVAL_PATH,
        saved_path: Optional[Path] = None,
    ):
        self.model_path = Path(model_path)
        self.dataset_path = Path(dataset_path)
        self.eval_path = Path(eval_path)
        self.saved_path = (
            Path(saved_path)
            if saved_path is not None
            else self.dataset_path.parent / "saved_results.json"
        )
        self.model: Optional[SymptomNaiveBayesClassifier] = None
        self.condition_metadata: dict[str, dict[str, Any]] = {}
        self.evaluation_report: dict[str, Any] = {}
        self.recent_predictions: dict[str, dict[str, Any]] = {}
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
        """Validate non-empty symptoms and return (model_input, display_string)."""
        if symptoms is None:
            raise EmptySymptomError(EMPTY_SYMPTOM_ERROR)

        if isinstance(symptoms, str):
            cleaned = symptoms.strip()
            if not cleaned:
                raise EmptySymptomError(EMPTY_SYMPTOM_ERROR)
            return cleaned, cleaned

        cleaned_items = [str(item).strip() for item in symptoms if str(item).strip()]
        if not cleaned_items:
            raise EmptySymptomError(EMPTY_SYMPTOM_ERROR)
        return cleaned_items, ", ".join(cleaned_items)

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
        duration: Optional[str] = None,
        severity: Optional[str] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Validate symptom input, run ML prediction, enrich results, and cache by prediction_id.
        """
        model_input, raw_display = self.normalize_raw_symptoms(symptoms)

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
            "raw_input": raw_display,
            "matched_symptoms": raw_result["matched_symptoms"],
            "unrecognized_inputs": raw_result["unrecognized_inputs"],
            "duration": duration.strip() if isinstance(duration, str) and duration.strip() else None,
            "severity": severity.strip() if isinstance(severity, str) and severity.strip() else None,
            "predictions": enriched_predictions,
            "disclaimer": MEDICAL_DISCLAIMER,
        }
        self.recent_predictions[prediction_id] = record
        return record

    def get_prediction(self, prediction_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a recent prediction by ID, falling back to saved records."""
        if prediction_id in self.recent_predictions:
            return self.recent_predictions[prediction_id]

        for saved in self.list_saved_results():
            if saved.get("prediction_id") == prediction_id:
                return {
                    **saved,
                    "created_at": saved.get("saved_at", ""),
                    "unrecognized_inputs": [],
                    "disclaimer": MEDICAL_DISCLAIMER,
                }
        return None

    def _read_saved_file(self) -> list[dict[str, Any]]:
        if not self.saved_path.exists():
            return []
        try:
            data = json.loads(self.saved_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception as exc:
            logger.exception("Failed reading saved results file: %s", exc)
            return []

    def _write_saved_file(self, records: list[dict[str, Any]]) -> None:
        self.saved_path.parent.mkdir(parents=True, exist_ok=True)
        self.saved_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    def save_result(self, prediction_id: str, patient_note: str = "") -> dict[str, Any]:
        """Persist a prediction result to saved assessments storage."""
        prediction = self.get_prediction(prediction_id)
        if prediction is None:
            raise KeyError("Prediction session not found.")

        saved_records = self._read_saved_file()
        # Prevent duplicate save for same prediction_id unless updating note
        existing = next(
            (r for r in saved_records if r.get("prediction_id") == prediction_id),
            None,
        )
        if existing is not None:
            if patient_note.strip():
                existing["patient_note"] = patient_note.strip()
                self._write_saved_file(saved_records)
            return existing

        saved_record = {
            "saved_id": uuid.uuid4().hex[:10],
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "prediction_id": prediction_id,
            "raw_input": prediction["raw_input"],
            "matched_symptoms": prediction["matched_symptoms"],
            "duration": prediction.get("duration"),
            "severity": prediction.get("severity"),
            "patient_note": patient_note.strip(),
            "predictions": prediction["predictions"],
        }
        saved_records.insert(0, saved_record)
        self._write_saved_file(saved_records)
        return saved_record

    def list_saved_results(self) -> list[dict[str, Any]]:
        """Return all persisted symptom assessment records (newest first)."""
        return self._read_saved_file()

    def delete_saved_result(self, saved_id: str) -> bool:
        """Delete a persisted assessment by saved_id."""
        records = self._read_saved_file()
        filtered = [r for r in records if r.get("saved_id") != saved_id]
        if len(filtered) == len(records):
            return False
        self._write_saved_file(filtered)
        return True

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
            f"Generated At  : {record.get('created_at', '')}",
            f"Reported Input: {record['raw_input']}",
            f"Matched Terms : {', '.join(record['matched_symptoms'])}",
        ]
        if record.get("duration"):
            lines.append(f"Duration      : {record['duration']}")
        if record.get("severity"):
            lines.append(f"Severity      : {record['severity']}")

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
