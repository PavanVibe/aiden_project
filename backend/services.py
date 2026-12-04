from __future__ import annotations

from collections import Counter
import csv
import io
import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from backend.auth import (
    AuthenticationError,
    TokenManager,
    hash_password,
    verify_password,
)
from backend.database import DEFAULT_DB_PATH, SymptomDatabase
from backend.validators import (
    EMPTY_SYMPTOM_ERROR,
    EmptySymptomError,
    InputValidationError,
    is_valid_prediction_id,
    validate_activity_level,
    validate_activity_type,
    validate_bounded_int,
    validate_diet_quality,
    validate_duration,
    validate_entry_date,
    validate_login_password,
    validate_meals_summary,
    validate_patient_age,
    validate_patient_email,
    validate_patient_name,
    validate_patient_note,
    validate_password_strength,
    validate_required_email,
    validate_required_name,
    validate_severity,
    validate_sleep_hours,
    validate_symptoms,
)
from ml.model import PredictionUnavailableError, SymptomNaiveBayesClassifier
from ml.train import (
    DEFAULT_CONDITIONS_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_EVAL_PATH,
    DEFAULT_MODEL_PATH,
    load_kaggle_condition_metadata,
)

logger = logging.getLogger(__name__)

PREDICTION_ERROR = "Unable to predict conditions at this time"


class UserConflictError(ValueError):
    pass
MEDICAL_DISCLAIMER = (
    "HealthTrack AI provides informational insights from a prototype machine learning model "
    "trained on a public Kaggle symptom-disease dataset. This is not a medical diagnosis. "
    "Please consult a qualified healthcare provider for clinical advice, diagnosis, or treatment."
)

FEATURED_SYMPTOMS = [
    "high fever",
    "cough",
    "throat irritation",
    "runny nose",
    "headache",
    "fatigue",
    "nausea",
    "breathlessness",
    "muscle pain",
    "continuous sneezing",
    "congestion",
    "chills",
    "dizziness",
    "acidity",
    "skin rash",
    "burning micturition",
    "vomiting",
    "joint pain",
    "chest pain",
    "itching",
]


class SymptomService:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        dataset_path: Path = DEFAULT_DATASET_PATH,
        eval_path: Path = DEFAULT_EVAL_PATH,
        conditions_path: Path = DEFAULT_CONDITIONS_PATH,
        db_path: Optional[Path] = None,
        jwt_secret: Optional[str] = None,
        lazy_load: bool = True,
    ):
        self.model_path = Path(model_path)
        self.dataset_path = Path(dataset_path)
        self.eval_path = Path(eval_path)
        self.conditions_path = Path(conditions_path)
        self.db = SymptomDatabase(db_path or DEFAULT_DB_PATH)
        self.tokens = TokenManager(secret=jwt_secret)
        self._load_lock = threading.Lock()
        self._model_loaded = False
        self._metadata_loaded = False
        self._eval_loaded = False
        self.model: Optional[SymptomNaiveBayesClassifier] = None
        self.condition_metadata: dict[str, dict[str, Any]] = {}
        self.evaluation_report: dict[str, Any] = {}
        if not lazy_load:
            self._ensure_metadata_loaded()
            self._ensure_evaluation_loaded()
            self._ensure_model_loaded()

    def _ensure_metadata_loaded(self) -> None:
        if self._metadata_loaded:
            return
        with self._load_lock:
            if self._metadata_loaded:
                return
            try:
                if self.conditions_path.exists():
                    self.condition_metadata = json.loads(
                        self.conditions_path.read_text(encoding="utf-8")
                    )
                elif self.dataset_path.suffix.lower() == ".csv" and self.dataset_path.exists():
                    self.condition_metadata = load_kaggle_condition_metadata(self.dataset_path.parent)
                elif self.dataset_path.suffix.lower() == ".json" and self.dataset_path.exists():
                    dataset = json.loads(self.dataset_path.read_text(encoding="utf-8"))
                    self.condition_metadata = {
                        item["name"]: item for item in dataset.get("conditions", [])
                    }
            except Exception as exc:  # pragma: no cover
                logger.exception("Failed to load condition metadata: %s", exc)
                self.condition_metadata = {}
            self._metadata_loaded = True

    def _ensure_evaluation_loaded(self) -> None:
        if self._eval_loaded:
            return
        with self._load_lock:
            if self._eval_loaded:
                return
            try:
                if self.eval_path.exists():
                    self.evaluation_report = json.loads(self.eval_path.read_text(encoding="utf-8"))
            except Exception as exc:  # pragma: no cover
                logger.exception("Failed to load evaluation report: %s", exc)
                self.evaluation_report = {}
            self._eval_loaded = True

    def _ensure_model_loaded(self) -> Optional[SymptomNaiveBayesClassifier]:
        if self._model_loaded:
            return self.model
        with self._load_lock:
            if self._model_loaded:
                return self.model
            try:
                if self.model_path.exists():
                    self.model = SymptomNaiveBayesClassifier.load(self.model_path)
                else:
                    logger.warning("Model artifact missing at %s", self.model_path)
                    self.model = None
            except Exception as exc:
                logger.exception("Failed to load ML model artifact: %s", exc)
                self.model = None
            self._model_loaded = True
            return self.model

    def get_evaluation_report(self) -> dict[str, Any]:
        self._ensure_evaluation_loaded()
        return self.evaluation_report

    def is_model_ready(self) -> bool:
        model = self._ensure_model_loaded()
        return model is not None and model.is_fitted

    @staticmethod
    def normalize_raw_symptoms(symptoms: Union[str, list[str], None]) -> tuple[Union[str, list[str]], str]:
        return validate_symptoms(symptoms)

    def get_available_symptoms(self) -> dict[str, Any]:
        model = self._ensure_model_loaded()
        vocab = list(model.vectorizer.vocabulary) if model else []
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
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        model_input, raw_display = self.normalize_raw_symptoms(symptoms)
        clean_name = validate_patient_name(patient_name)
        clean_age = validate_patient_age(patient_age)
        clean_email = validate_patient_email(patient_email)
        clean_duration = validate_duration(duration)
        clean_severity = validate_severity(severity)

        model = self._ensure_model_loaded()
        if model is None or not model.is_fitted:
            raise PredictionUnavailableError(PREDICTION_ERROR)

        try:
            raw_result = model.predict(model_input, top_k=top_k)
        except PredictionUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error during model prediction: %s", exc)
            raise PredictionUnavailableError(PREDICTION_ERROR) from exc

        predictions = raw_result.get("predictions", [])
        if len(predictions) < 3:
            raise PredictionUnavailableError(PREDICTION_ERROR)

        enriched_predictions = self._enrich_predictions(predictions)

        prediction_id = uuid.uuid4().hex[:12]
        record = {
            "user_id": user_id or "",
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

    def get_prediction(
        self, prediction_id: str, user_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        if not is_valid_prediction_id(prediction_id):
            return None
        record = self.db.get_by_prediction_id(prediction_id, user_id=user_id)
        if record is None:
            return None
        record["unrecognized_inputs"] = []
        record["disclaimer"] = MEDICAL_DISCLAIMER
        return record

    def save_result(
        self,
        prediction_id: str,
        patient_note: str = "",
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if not is_valid_prediction_id(prediction_id):
            raise KeyError("Prediction session not found.")
        clean_note = validate_patient_note(patient_note)
        saved_at = datetime.now(timezone.utc).isoformat()
        updated = self.db.mark_saved(
            prediction_id=prediction_id,
            saved_at=saved_at,
            patient_note=clean_note,
            user_id=user_id,
        )
        if updated is None:
            raise KeyError("Prediction session not found.")

        return {
            **updated,
            "saved_id": updated["prediction_id"],
            "saved_at": updated["saved_at"] or saved_at,
        }

    def list_saved_results(
        self,
        user_id: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = self.db.list_all(
            saved_only=True,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )
        return [{**row, "saved_id": row["prediction_id"]} for row in rows]

    def count_saved_results(self, user_id: Optional[str] = None) -> int:
        return self.db.count_records(saved_only=True, user_id=user_id)

    def delete_saved_result(self, saved_id: str, user_id: Optional[str] = None) -> bool:
        return self.db.unsave_record(saved_id, user_id=user_id)

    def list_all_records(
        self,
        search: str = "",
        saved_only: bool = False,
        user_id: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return self.db.list_all(
            search=search,
            saved_only=saved_only,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )

    def count_all_records(
        self,
        search: str = "",
        saved_only: bool = False,
        user_id: Optional[str] = None,
    ) -> int:
        return self.db.count_records(search=search, saved_only=saved_only, user_id=user_id)

    def delete_database_record(self, record_id: int, user_id: Optional[str] = None) -> bool:
        return self.db.delete_record(record_id, user_id=user_id)

    def get_database_stats(self, user_id: Optional[str] = None) -> dict[str, int]:
        return self.db.get_stats(user_id=user_id)

    def export_records_csv(self, user_id: Optional[str] = None) -> str:
        records = self.db.list_all(user_id=user_id)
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

    def _enrich_predictions(self, predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self._ensure_metadata_loaded()
        enriched: list[dict[str, Any]] = []
        for item in predictions:
            meta = self.condition_metadata.get(item["condition"], {})
            enriched.append(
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
        return enriched

    @staticmethod
    def compute_wellness_score(
        diet_quality: str,
        water_glasses: int,
        activity_level: str,
        activity_minutes: int,
        sleep_hours: Optional[float],
        symptom_count: int,
    ) -> int:
        diet_points = {
            "High Fiber / Whole Foods": 24,
            "Balanced": 22,
            "Hydrated / Light": 18,
            "Low Appetite / Fasting": 12,
            "High Sugar / Processed": 8,
        }.get(diet_quality, 15)
        hydration_points = min(11, round(water_glasses * 1.375))
        activity_level_bonus = {
            "Vigorous": 12,
            "Moderate": 10,
            "Light": 6,
            "Sedentary": 2,
        }.get(activity_level, 4)
        activity_min_points = min(18, round(activity_minutes * 0.4))
        if sleep_hours is None:
            sleep_points = 10
        elif 7.0 <= sleep_hours <= 9.0:
            sleep_points = 15
        elif 6.0 <= sleep_hours <= 10.0:
            sleep_points = 11
        else:
            sleep_points = 6

        symptom_points = max(0, 20 - (symptom_count * 5))
        raw_score = (
            diet_points
            + hydration_points
            + activity_level_bonus
            + activity_min_points
            + sleep_points
            + symptom_points
        )
        return max(0, min(100, int(raw_score)))

    def _run_model_for_daily_symptoms(
        self,
        symptoms: Union[str, list[str], None],
        no_symptoms: bool,
    ) -> tuple[str, list[str], str, float, list[dict[str, Any]]]:
        if no_symptoms:
            return "None reported", [], "No Symptoms Reported", 100.0, []

        model_input, raw_display = self.normalize_raw_symptoms(symptoms)
        model = self._ensure_model_loaded()
        if model is None or not model.is_fitted:
            raise PredictionUnavailableError(PREDICTION_ERROR)

        try:
            raw_result = model.predict(model_input, top_k=5)
        except PredictionUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error during daily model prediction: %s", exc)
            raise PredictionUnavailableError(PREDICTION_ERROR) from exc

        predictions = self._enrich_predictions(raw_result.get("predictions", []))
        if len(predictions) < 3:
            raise PredictionUnavailableError(PREDICTION_ERROR)

        top_cond = predictions[0]["condition"]
        top_conf = float(predictions[0]["confidence_percent"])
        return raw_display, raw_result["matched_symptoms"], top_cond, top_conf, predictions

    def log_daily_entry(
        self,
        entry_date: Optional[str],
        patient_name: Optional[str],
        diet_quality: str,
        meals_summary: str,
        water_glasses: Union[int, str, None],
        activity_level: str,
        activity_minutes: Union[int, str, None],
        activity_type: Optional[str],
        sleep_hours: Union[float, int, str, None],
        no_symptoms: bool,
        symptoms: Union[str, list[str], None],
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        clean_date = validate_entry_date(entry_date)
        clean_name = validate_patient_name(patient_name)
        clean_diet = validate_diet_quality(diet_quality)
        clean_meals = validate_meals_summary(meals_summary)
        clean_water = validate_bounded_int(water_glasses, 0, 30, "water glasses", default=0)
        clean_act_level = validate_activity_level(activity_level)
        clean_act_min = validate_bounded_int(activity_minutes, 0, 600, "activity minutes", default=0)
        clean_act_type = validate_activity_type(activity_type)
        clean_sleep = validate_sleep_hours(sleep_hours)

        raw_sym, matched_sym, top_cond, top_conf, predictions = self._run_model_for_daily_symptoms(
            symptoms=symptoms,
            no_symptoms=no_symptoms,
        )
        wellness = self.compute_wellness_score(
            diet_quality=clean_diet,
            water_glasses=clean_water,
            activity_level=clean_act_level,
            activity_minutes=clean_act_min,
            sleep_hours=clean_sleep,
            symptom_count=len(matched_sym),
        )

        entry = {
            "user_id": user_id or "",
            "log_id": uuid.uuid4().hex[:12],
            "entry_date": clean_date,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "patient_name": clean_name,
            "diet_quality": clean_diet,
            "meals_summary": clean_meals,
            "water_glasses": clean_water,
            "activity_level": clean_act_level,
            "activity_minutes": clean_act_min,
            "activity_type": clean_act_type,
            "sleep_hours": clean_sleep,
            "no_symptoms": bool(no_symptoms),
            "raw_symptoms": raw_sym,
            "matched_symptoms": matched_sym,
            "top_condition": top_cond,
            "top_confidence": top_conf,
            "predictions": predictions,
            "wellness_score": wellness,
        }
        return self.db.insert_daily_log(entry)

    def feed_daily_logs_to_model(
        self, patient_name: str = "", user_id: Optional[str] = None
    ) -> dict[str, Any]:
        model = self._ensure_model_loaded()
        if model is None or not model.is_fitted:
            raise PredictionUnavailableError(PREDICTION_ERROR)

        logs = self.db.list_daily_logs(patient_name=patient_name, ascending=True, user_id=user_id)
        updated_count = 0
        for log in logs:
            raw_sym, matched_sym, top_cond, top_conf, predictions = self._run_model_for_daily_symptoms(
                symptoms=log["raw_symptoms"],
                no_symptoms=log["no_symptoms"],
            )
            wellness = self.compute_wellness_score(
                diet_quality=log["diet_quality"],
                water_glasses=log["water_glasses"],
                activity_level=log["activity_level"],
                activity_minutes=log["activity_minutes"],
                sleep_hours=log["sleep_hours"],
                symptom_count=len(matched_sym),
            )
            self.db.update_daily_log_prediction(
                log_id=log["log_id"],
                matched_symptoms=matched_sym,
                top_condition=top_cond,
                top_confidence=top_conf,
                predictions=predictions,
                wellness_score=wellness,
            )
            updated_count += 1

        return {
            "evaluated_logs": updated_count,
            "progress": self.get_tracker_progress(patient_name=patient_name, user_id=user_id),
        }

    def list_daily_logs(
        self,
        patient_name: str = "",
        user_id: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return self.db.list_daily_logs(
            patient_name=patient_name,
            ascending=False,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )

    def count_daily_logs(self, patient_name: str = "", user_id: Optional[str] = None) -> int:
        return self.db.count_daily_logs(patient_name=patient_name, user_id=user_id)

    def delete_daily_log(self, log_id_int: int, user_id: Optional[str] = None) -> bool:
        return self.db.delete_daily_log(log_id_int, user_id=user_id)

    def get_tracker_progress(
        self, patient_name: str = "", user_id: Optional[str] = None
    ) -> dict[str, Any]:
        logs = self.db.list_daily_logs(patient_name=patient_name, ascending=True, user_id=user_id)
        total = len(logs)
        if total == 0:
            return {
                "total_days": 0,
                "latest_wellness": 0,
                "avg_wellness": 0.0,
                "avg_activity_minutes": 0.0,
                "avg_water_glasses": 0.0,
                "symptom_free_days": 0,
                "wellness_trend": "No entries yet",
                "wellness_delta": 0.0,
                "top_conditions": [],
                "lifestyle_insight": "Log your daily food habits, physical activity, and symptoms to see trends and model predictions over time.",
                "series": [],
            }

        wellness_vals = [item["wellness_score"] for item in logs]
        activity_vals = [item["activity_minutes"] for item in logs]
        water_vals = [item["water_glasses"] for item in logs]
        symptom_free = sum(1 for item in logs if len(item["matched_symptoms"]) == 0)

        if total >= 2:
            mid = max(1, total // 2)
            early_avg = sum(wellness_vals[:mid]) / mid
            recent_avg = sum(wellness_vals[mid:]) / len(wellness_vals[mid:])
            delta = round(recent_avg - early_avg, 1)
            if delta >= 3.0:
                trend = "Improving"
            elif delta <= -3.0:
                trend = "Needs Attention"
            else:
                trend = "Steady"
        else:
            delta = 0.0
            trend = "Baseline Logged"

        cond_counts = Counter(
            item["top_condition"]
            for item in logs
            if item["top_condition"] and item["top_condition"] != "No Symptoms Reported"
        )
        top_conditions = [{"condition": c, "count": n} for c, n in cond_counts.most_common(4)]

        active_days = [item for item in logs if item["activity_minutes"] >= 30]
        sedentary_days = [item for item in logs if item["activity_minutes"] < 30]
        if active_days and sedentary_days:
            avg_sym_active = sum(len(x["matched_symptoms"]) for x in active_days) / len(active_days)
            avg_sym_sed = sum(len(x["matched_symptoms"]) for x in sedentary_days) / len(sedentary_days)
            if avg_sym_active < avg_sym_sed:
                insight = (
                    f"Days with >=30 min activity averaged {avg_sym_active:.1f} symptoms vs "
                    f"{avg_sym_sed:.1f} on lower-activity days."
                )
            else:
                insight = (
                    f"Average wellness score is {sum(wellness_vals) / total:.1f}/100 across "
                    f"{total} logged entries."
                )
        else:
            insight = (
                f"Average wellness score is {sum(wellness_vals) / total:.1f}/100 with "
                f"{sum(activity_vals) / total:.0f} min average daily activity."
            )

        series = [
            {
                "entry_date": item["entry_date"],
                "wellness_score": item["wellness_score"],
                "activity_minutes": item["activity_minutes"],
                "water_glasses": item["water_glasses"],
                "symptom_count": len(item["matched_symptoms"]),
                "top_condition": item["top_condition"],
                "top_confidence": item["top_confidence"],
            }
            for item in logs
        ]

        return {
            "total_days": total,
            "latest_wellness": wellness_vals[-1],
            "avg_wellness": round(sum(wellness_vals) / total, 1),
            "avg_activity_minutes": round(sum(activity_vals) / total, 1),
            "avg_water_glasses": round(sum(water_vals) / total, 1),
            "symptom_free_days": symptom_free,
            "wellness_trend": trend,
            "wellness_delta": delta,
            "top_conditions": top_conditions,
            "lifestyle_insight": insight,
            "series": series,
        }

    def export_daily_logs_csv(self, user_id: Optional[str] = None) -> str:
        logs = self.db.list_daily_logs(ascending=False, user_id=user_id)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "id",
                "log_id",
                "entry_date",
                "patient_name",
                "diet_quality",
                "meals_summary",
                "water_glasses",
                "activity_level",
                "activity_minutes",
                "activity_type",
                "sleep_hours",
                "raw_symptoms",
                "matched_symptoms",
                "top_condition",
                "top_confidence_percent",
                "wellness_score",
            ]
        )
        for item in logs:
            writer.writerow(
                [
                    item["id"],
                    item["log_id"],
                    item["entry_date"],
                    item["patient_name"],
                    item["diet_quality"],
                    item["meals_summary"],
                    item["water_glasses"],
                    item["activity_level"],
                    item["activity_minutes"],
                    item["activity_type"],
                    item["sleep_hours"] if item["sleep_hours"] is not None else "",
                    item["raw_symptoms"],
                    "; ".join(item["matched_symptoms"]),
                    item["top_condition"],
                    item["top_confidence"],
                    item["wellness_score"],
                ]
            )
        return output.getvalue()

    def format_text_report(
        self, prediction_id: str, user_id: Optional[str] = None
    ) -> Optional[str]:
        record = self.get_prediction(prediction_id, user_id=user_id)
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

    def _issue_auth_payload(self, user: dict[str, Any]) -> dict[str, Any]:
        access_token, expires_in = self.tokens.create_access_token(
            user_id=user["user_id"],
            email=user["email"],
            full_name=user["full_name"],
        )
        refresh_token = self.tokens.create_refresh_token(user_id=user["user_id"])
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in": expires_in,
            "user": {
                "user_id": user["user_id"],
                "full_name": user["full_name"],
                "email": user["email"],
                "created_at": user["created_at"],
            },
        }

    def register_user(self, full_name: str, email: str, password: str) -> dict[str, Any]:
        clean_name = validate_required_name(full_name)
        clean_email = validate_required_email(email)
        clean_password = validate_password_strength(password)

        if self.db.get_user_by_email(clean_email) is not None:
            raise UserConflictError("An account with this email already exists.")

        user = self.db.create_user(
            user_id=uuid.uuid4().hex[:12],
            full_name=clean_name,
            email=clean_email,
            password_hash=hash_password(clean_password),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return self._issue_auth_payload(user)

    def login_user(self, email: str, password: str) -> dict[str, Any]:
        clean_email = validate_required_email(email)
        clean_password = validate_login_password(password)

        user = self.db.get_user_by_email(clean_email)
        if user is None or not verify_password(clean_password, user["password_hash"]):
            raise AuthenticationError("Invalid email or password.")

        return self._issue_auth_payload(user)

    def refresh_access_token(self, refresh_token: str) -> dict[str, Any]:
        payload = self.tokens.decode_token(refresh_token, expected_type="refresh")
        if self.db.is_token_revoked(payload["jti"]):
            raise AuthenticationError("Refresh token has been revoked.")

        user = self.db.get_user_by_id(payload["sub"])
        if user is None:
            raise AuthenticationError("User account not found.")

        access_token, expires_in = self.tokens.create_access_token(
            user_id=user["user_id"],
            email=user["email"],
            full_name=user["full_name"],
        )
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in": expires_in,
            "user": {
                "user_id": user["user_id"],
                "full_name": user["full_name"],
                "email": user["email"],
                "created_at": user["created_at"],
            },
        }

    def authenticate_token(self, token: str) -> dict[str, Any]:
        payload = self.tokens.decode_token(token, expected_type="access")
        if self.db.is_token_revoked(payload["jti"]):
            raise AuthenticationError("Session token has been revoked.")

        user = self.db.get_user_by_id(payload["sub"])
        if user is None:
            raise AuthenticationError("User account not found.")

        return {
            "user_id": user["user_id"],
            "full_name": user["full_name"],
            "email": user["email"],
            "created_at": user["created_at"],
            "jti": payload["jti"],
            "exp": payload["exp"],
        }

    def logout_token(self, token: str) -> None:
        if not token or not token.strip():
            return
        try:
            payload = self.tokens.decode_token(token, expected_type="access")
            self.db.revoke_token(
                jti=payload["jti"],
                expires_at=int(payload["exp"]),
                now_ts=int(time.time()),
            )
        except AuthenticationError:
            return
