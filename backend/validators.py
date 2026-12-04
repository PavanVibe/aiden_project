from __future__ import annotations

from datetime import date, timedelta
import re
from typing import Optional, Union

EMPTY_SYMPTOM_ERROR = "Please enter at least one symptom"
MAX_SYMPTOMS_LENGTH = 1000
MAX_SYMPTOM_ITEMS = 30
MAX_NAME_LENGTH = 120
MAX_EMAIL_LENGTH = 160
MAX_NOTE_LENGTH = 1000
MAX_MEALS_LENGTH = 500
MAX_ACTIVITY_TYPE_LENGTH = 120

VALID_DURATIONS = (
    "Less than 24 hours",
    "1-3 days",
    "4-7 days",
    "More than 1 week",
)

VALID_SEVERITIES = ("Mild", "Moderate", "Severe")

VALID_DIET_QUALITIES = (
    "Balanced",
    "High Fiber / Whole Foods",
    "High Sugar / Processed",
    "Low Appetite / Fasting",
    "Hydrated / Light",
)

VALID_ACTIVITY_LEVELS = (
    "Sedentary",
    "Light",
    "Moderate",
    "Vigorous",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HAS_ALPHA_RE = re.compile(r"[A-Za-z]")
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z\s'.-]{1,119}$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PREDICTION_ID_RE = re.compile(r"^[a-f0-9]{12}$")


class InputValidationError(ValueError):
    pass


class EmptySymptomError(InputValidationError):
    def __init__(self, message: str = EMPTY_SYMPTOM_ERROR):
        super().__init__(message)


def validate_symptoms(
    symptoms: Union[str, list[str], None],
) -> tuple[Union[str, list[str]], str]:
    if symptoms is None:
        raise EmptySymptomError(EMPTY_SYMPTOM_ERROR)

    if isinstance(symptoms, str):
        cleaned = re.sub(r"\s+", " ", symptoms).strip()
        if not cleaned:
            raise EmptySymptomError(EMPTY_SYMPTOM_ERROR)
        if _HTML_TAG_RE.search(cleaned):
            raise InputValidationError("Symptoms input cannot contain HTML tags.")
        if len(cleaned) > MAX_SYMPTOMS_LENGTH:
            raise InputValidationError(
                f"Symptoms description must be {MAX_SYMPTOMS_LENGTH} characters or fewer."
            )
        if not _HAS_ALPHA_RE.search(cleaned):
            raise InputValidationError(
                "Please enter valid symptom descriptions using letters (e.g., fever, cough)."
            )
        return cleaned, cleaned

    cleaned_items = [re.sub(r"\s+", " ", str(item)).strip() for item in symptoms if str(item).strip()]
    if not cleaned_items:
        raise EmptySymptomError(EMPTY_SYMPTOM_ERROR)
    if len(cleaned_items) > MAX_SYMPTOM_ITEMS:
        raise InputValidationError(
            f"Please enter at most {MAX_SYMPTOM_ITEMS} symptoms at once."
        )

    joined = ", ".join(cleaned_items)
    if _HTML_TAG_RE.search(joined):
        raise InputValidationError("Symptoms input cannot contain HTML tags.")
    if len(joined) > MAX_SYMPTOMS_LENGTH:
        raise InputValidationError(
            f"Symptoms description must be {MAX_SYMPTOMS_LENGTH} characters or fewer."
        )
    if not _HAS_ALPHA_RE.search(joined):
        raise InputValidationError(
            "Please enter valid symptom descriptions using letters (e.g., fever, cough)."
        )
    return cleaned_items, joined


def validate_patient_name(name: Optional[str]) -> str:
    if name is None:
        return "Anonymous"
    cleaned = re.sub(r"\s+", " ", str(name)).strip()
    if not cleaned:
        return "Anonymous"
    if _HTML_TAG_RE.search(cleaned) or not _NAME_RE.match(cleaned):
        raise InputValidationError(
            "Please enter a valid name (2-120 characters using letters, spaces, hyphens, or apostrophes)."
        )
    return cleaned


def validate_patient_age(age: Union[int, str, None]) -> Optional[int]:
    if age is None:
        return None
    if isinstance(age, bool):
        raise InputValidationError("Please enter a valid age between 0 and 120.")
    if isinstance(age, str):
        cleaned = age.strip()
        if not cleaned:
            return None
        if not re.fullmatch(r"-?\d+", cleaned):
            raise InputValidationError("Please enter a valid age between 0 and 120.")
        parsed = int(cleaned)
    elif isinstance(age, int):
        parsed = age
    else:
        raise InputValidationError("Please enter a valid age between 0 and 120.")

    if parsed < 0 or parsed > 120:
        raise InputValidationError("Please enter a valid age between 0 and 120.")
    return parsed


def validate_patient_email(email: Optional[str]) -> str:
    if email is None:
        return ""
    cleaned = str(email).strip()
    if not cleaned:
        return ""
    if len(cleaned) > MAX_EMAIL_LENGTH or not _EMAIL_RE.match(cleaned):
        raise InputValidationError("Please enter a valid email address.")
    return cleaned


def validate_duration(duration: Optional[str]) -> Optional[str]:
    if duration is None:
        return None
    cleaned = str(duration).strip()
    if not cleaned:
        return None
    if cleaned not in VALID_DURATIONS:
        raise InputValidationError("Please select a valid symptom duration.")
    return cleaned


def validate_severity(severity: Optional[str]) -> Optional[str]:
    if severity is None:
        return None
    cleaned = str(severity).strip()
    if not cleaned:
        return None
    if cleaned not in VALID_SEVERITIES:
        raise InputValidationError("Please select a valid severity level.")
    return cleaned


def validate_patient_note(note: Optional[str]) -> str:
    if note is None:
        return ""
    cleaned = str(note).strip()
    if not cleaned:
        return ""
    if _HTML_TAG_RE.search(cleaned):
        raise InputValidationError("Patient notes cannot contain HTML tags.")
    if len(cleaned) > MAX_NOTE_LENGTH:
        raise InputValidationError(
            f"Patient notes must be {MAX_NOTE_LENGTH} characters or fewer."
        )
    return cleaned


def is_valid_prediction_id(prediction_id: str) -> bool:
    return bool(_PREDICTION_ID_RE.match(prediction_id.strip()))


def validate_entry_date(raw_date: Optional[str]) -> str:
    if raw_date is None or not str(raw_date).strip():
        return date.today().isoformat()
    cleaned = str(raw_date).strip()
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise InputValidationError("Please enter a valid date (YYYY-MM-DD).") from exc
    if parsed < date(2020, 1, 1) or parsed > date.today() + timedelta(days=1):
        raise InputValidationError("Entry date must be between 2020-01-01 and today.")
    return parsed.isoformat()


def validate_diet_quality(diet_quality: Optional[str]) -> str:
    cleaned = str(diet_quality or "").strip()
    if cleaned not in VALID_DIET_QUALITIES:
        raise InputValidationError("Please select a valid daily diet quality.")
    return cleaned


def validate_meals_summary(meals_summary: Optional[str]) -> str:
    cleaned = re.sub(r"\s+", " ", str(meals_summary or "")).strip()
    if not cleaned:
        raise InputValidationError("Please enter your daily food habits summary.")
    if _HTML_TAG_RE.search(cleaned):
        raise InputValidationError("Food habits summary cannot contain HTML tags.")
    if len(cleaned) > MAX_MEALS_LENGTH:
        raise InputValidationError(
            f"Food habits summary must be {MAX_MEALS_LENGTH} characters or fewer."
        )
    if not _HAS_ALPHA_RE.search(cleaned):
        raise InputValidationError("Please describe your daily food habits using letters.")
    return cleaned


def validate_bounded_int(
    value: Union[int, str, None],
    min_val: int,
    max_val: int,
    field_label: str,
    default: Optional[int] = None,
) -> int:
    if value is None or (isinstance(value, str) and not value.strip()):
        if default is not None:
            return default
        raise InputValidationError(f"Please enter a valid {field_label} ({min_val}-{max_val}).")
    if isinstance(value, bool):
        raise InputValidationError(f"Please enter a valid {field_label} ({min_val}-{max_val}).")
    if isinstance(value, str):
        cleaned = value.strip()
        if not re.fullmatch(r"-?\d+", cleaned):
            raise InputValidationError(f"Please enter a valid {field_label} ({min_val}-{max_val}).")
        parsed = int(cleaned)
    elif isinstance(value, int):
        parsed = value
    else:
        raise InputValidationError(f"Please enter a valid {field_label} ({min_val}-{max_val}).")

    if parsed < min_val or parsed > max_val:
        raise InputValidationError(f"Please enter a valid {field_label} ({min_val}-{max_val}).")
    return parsed


def validate_activity_level(activity_level: Optional[str]) -> str:
    cleaned = str(activity_level or "").strip()
    if cleaned not in VALID_ACTIVITY_LEVELS:
        raise InputValidationError("Please select a valid physical activity level.")
    return cleaned


def validate_activity_type(activity_type: Optional[str]) -> str:
    cleaned = re.sub(r"\s+", " ", str(activity_type or "")).strip()
    if not cleaned:
        return ""
    if _HTML_TAG_RE.search(cleaned):
        raise InputValidationError("Activity type cannot contain HTML tags.")
    if len(cleaned) > MAX_ACTIVITY_TYPE_LENGTH:
        raise InputValidationError(
            f"Activity type must be {MAX_ACTIVITY_TYPE_LENGTH} characters or fewer."
        )
    return cleaned


def validate_sleep_hours(sleep_hours: Union[float, int, str, None]) -> Optional[float]:
    if sleep_hours is None or (isinstance(sleep_hours, str) and not sleep_hours.strip()):
        return None
    if isinstance(sleep_hours, bool):
        raise InputValidationError("Please enter valid sleep hours between 0 and 24.")
    try:
        parsed = float(sleep_hours)
    except (TypeError, ValueError) as exc:
        raise InputValidationError("Please enter valid sleep hours between 0 and 24.") from exc
    if parsed < 0.0 or parsed > 24.0:
        raise InputValidationError("Please enter valid sleep hours between 0 and 24.")
    return round(parsed, 1)


def validate_required_name(name: Optional[str]) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "")).strip()
    if not cleaned or _HTML_TAG_RE.search(cleaned) or not _NAME_RE.match(cleaned):
        raise InputValidationError(
            "Please enter a valid full name (2-120 characters using letters, spaces, hyphens, or apostrophes)."
        )
    return cleaned


def validate_required_email(email: Optional[str]) -> str:
    cleaned = str(email or "").strip().lower()
    if not cleaned or len(cleaned) > MAX_EMAIL_LENGTH or not _EMAIL_RE.match(cleaned):
        raise InputValidationError("Please enter a valid email address.")
    return cleaned


def validate_password_strength(password: Optional[str]) -> str:
    raw = str(password or "")
    if len(raw) < 8 or len(raw.encode("utf-8")) > 72:
        raise InputValidationError("Password must be 8-72 characters long.")
    if not re.search(r"[A-Z]", raw) or not re.search(r"[a-z]", raw) or not re.search(r"[0-9]", raw):
        raise InputValidationError(
            "Password must include uppercase, lowercase, and numeric characters."
        )
    return raw


def validate_login_password(password: Optional[str]) -> str:
    raw = str(password or "")
    if len(raw) < 8 or len(raw.encode("utf-8")) > 72:
        raise InputValidationError("Password must be 8-72 characters long.")
    return raw
