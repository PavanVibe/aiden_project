from __future__ import annotations

from typing import Optional, Union

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    symptoms: Union[str, list[str]] = Field(default="")
    patient_name: Optional[str] = Field(default=None, max_length=120)
    patient_age: Optional[Union[int, str]] = Field(default=None)
    patient_email: Optional[str] = Field(default=None, max_length=160)
    duration: Optional[str] = Field(default=None)
    severity: Optional[str] = Field(default=None)


class ConditionPrediction(BaseModel):
    condition: str
    confidence: float
    confidence_percent: float
    matching_symptoms: list[str]
    category: str = "General"
    urgency: str = "Routine"
    description: str = ""
    guidance: str = ""


class PredictResponse(BaseModel):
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
    prediction_id: str
    patient_note: Optional[str] = Field(default="", max_length=1000)


class SavedResultRecord(BaseModel):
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
