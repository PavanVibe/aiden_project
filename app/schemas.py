"""Pydantic schemas for HealthTrack AI API requests and responses."""

from __future__ import annotations

from typing import Optional, Union

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Payload for symptom prediction requests."""

    symptoms: Union[str, list[str]] = Field(
        default="",
        description="Free-text symptom description or list of symptom strings.",
    )
    patient_name: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional patient name or display identifier.",
    )
    patient_age: Optional[int] = Field(
        default=None,
        ge=0,
        le=120,
        description="Optional patient age in years.",
    )
    patient_email: Optional[str] = Field(
        default=None,
        max_length=160,
        description="Optional patient contact email.",
    )
    duration: Optional[str] = Field(
        default=None,
        description="Optional symptom duration context (e.g., '1-3 days').",
    )
    severity: Optional[str] = Field(
        default=None,
        description="Optional patient-reported severity ('Mild', 'Moderate', 'Severe').",
    )


class ConditionPrediction(BaseModel):
    """Single predicted condition with confidence score and clinical guidance."""

    condition: str
    confidence: float
    confidence_percent: float
    matching_symptoms: list[str]
    category: str = "General"
    urgency: str = "Routine"
    description: str = ""
    guidance: str = ""


class PredictResponse(BaseModel):
    """Structured prediction response returned to the client."""

    id: int
    prediction_id: str
    created_at: str
    patient_name: str
    patient_age: Optional[int] = None
    patient_email: str = ""
    raw_input: str
    matched_symptoms: list[str]
    unrecognized_inputs: list[str]
    duration: Optional[str] = None
    severity: Optional[str] = None
    predictions: list[ConditionPrediction]
    disclaimer: str


class SaveResultRequest(BaseModel):
    """Payload to persist a prediction snapshot for pre-visit review."""

    prediction_id: str
    patient_note: Optional[str] = Field(default="", max_length=1000)


class SavedResultRecord(BaseModel):
    """Persisted assessment summary."""

    saved_id: str
    saved_at: str
    prediction_id: str
    patient_name: str
    patient_age: Optional[int] = None
    patient_email: str = ""
    raw_input: str
    matched_symptoms: list[str]
    duration: Optional[str] = None
    severity: Optional[str] = None
    patient_note: str = ""
    predictions: list[ConditionPrediction]
