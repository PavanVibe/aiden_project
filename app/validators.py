"""Shared input validation gates for symptom and patient profile fields."""

from __future__ import annotations

import re
from typing import Optional, Union

EMPTY_SYMPTOM_ERROR = "Please enter at least one symptom"
MAX_SYMPTOMS_LENGTH = 1000
MAX_SYMPTOM_ITEMS = 30
MAX_NAME_LENGTH = 120
MAX_EMAIL_LENGTH = 160
MAX_NOTE_LENGTH = 1000

VALID_DURATIONS = (
    "Less than 24 hours",
    "1-3 days",
    "4-7 days",
    "More than 1 week",
)

VALID_SEVERITIES = ("Mild", "Moderate", "Severe")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HAS_ALPHA_RE = re.compile(r"[A-Za-z]")
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z\s'.-]{1,119}$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PREDICTION_ID_RE = re.compile(r"^[a-f0-9]{12}$")


class InputValidationError(ValueError):
    """Raised when user-supplied input fails format, range, or content validation."""


class EmptySymptomError(InputValidationError):
    """Raised when the user submits without entering any symptom."""

    def __init__(self, message: str = EMPTY_SYMPTOM_ERROR):
        super().__init__(message)


def validate_symptoms(
    symptoms: Union[str, list[str], None],
) -> tuple[Union[str, list[str]], str]:
    """
    Validate symptom input for presence, length, safety, and alphabetic content.

    Returns:
        A tuple of (model_input, display_string).
    """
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
    """Validate optional patient name, returning 'Anonymous' if omitted."""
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
    """Validate optional patient age as a whole integer in [0, 120]."""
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
    """Validate optional patient email address format."""
    if email is None:
        return ""
    cleaned = str(email).strip()
    if not cleaned:
        return ""
    if len(cleaned) > MAX_EMAIL_LENGTH or not _EMAIL_RE.match(cleaned):
        raise InputValidationError("Please enter a valid email address.")
    return cleaned


def validate_duration(duration: Optional[str]) -> Optional[str]:
    """Validate optional symptom duration against the allowed options."""
    if duration is None:
        return None
    cleaned = str(duration).strip()
    if not cleaned:
        return None
    if cleaned not in VALID_DURATIONS:
        raise InputValidationError("Please select a valid symptom duration.")
    return cleaned


def validate_severity(severity: Optional[str]) -> Optional[str]:
    """Validate optional severity level against the allowed options."""
    if severity is None:
        return None
    cleaned = str(severity).strip()
    if not cleaned:
        return None
    if cleaned not in VALID_SEVERITIES:
        raise InputValidationError("Please select a valid severity level.")
    return cleaned


def validate_patient_note(note: Optional[str]) -> str:
    """Validate optional patient notes for length and disallow HTML tags."""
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
    """Return True if prediction_id matches expected 12-char hex format."""
    return bool(_PREDICTION_ID_RE.match(prediction_id.strip()))
