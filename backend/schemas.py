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


class DailyLogRequest(BaseModel):
    entry_date: Optional[str] = None
    patient_name: Optional[str] = Field(default=None, max_length=120)
    diet_quality: str = ""
    meals_summary: str = ""
    water_glasses: Union[int, str, None] = 0
    activity_level: str = ""
    activity_minutes: Union[int, str, None] = 0
    activity_type: Optional[str] = Field(default="", max_length=120)
    sleep_hours: Union[float, int, str, None] = None
    no_symptoms: bool = False
    symptoms: Union[str, list[str]] = Field(default="")


class DailyLogResponse(BaseModel):
    id: int
    log_id: str
    entry_date: str
    created_at: str
    patient_name: str
    diet_quality: str
    meals_summary: str
    water_glasses: int
    activity_level: str
    activity_minutes: int
    activity_type: str = ""
    sleep_hours: Optional[float] = None
    no_symptoms: bool
    raw_symptoms: str
    matched_symptoms: list[str]
    top_condition: str
    top_confidence: float
    predictions: list[ConditionPrediction]
    wellness_score: int


class RegisterRequest(BaseModel):
    full_name: str = ""
    email: str = ""
    password: str = ""


class LoginRequest(BaseModel):
    email: str = ""
    password: str = ""


class RefreshTokenRequest(BaseModel):
    refresh_token: str = ""


class UserPublic(BaseModel):
    user_id: str
    full_name: str
    email: str
    created_at: str


class AuthTokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserPublic
