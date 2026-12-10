"""Pydantic schemas for the API and CLI input validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

StudyLevel = Literal["school", "college", "university"]
InstitutionType = Literal["public", "private"]
RiskBand = Literal["low", "medium", "high", "critical"]


class StudentProfile(BaseModel):
    """One student's early-warning signals for a single term."""

    age: int = Field(..., ge=10, le=60, examples=[20])
    study_level: StudyLevel = Field(..., examples=["university"])
    institution_type: InstitutionType = Field(..., examples=["public"])
    attendance_pct: float = Field(..., ge=0, le=100, examples=[62.0])
    current_gpa: float = Field(..., ge=0, le=4.0, examples=[2.1])
    gpa_trend: float = Field(
        ..., ge=-4.0, le=4.0, description="GPA change over the last two terms.",
        examples=[-0.4],
    )
    failed_subjects: int = Field(..., ge=0, le=20, examples=[2])
    repeated_terms: int = Field(..., ge=0, le=10, examples=[1])
    fee_delay_days: int = Field(
        ..., ge=0, le=365, description="Days the latest fee payment was late.",
        examples=[45],
    )
    scholarship: bool = Field(..., examples=[False])
    commute_km: float = Field(..., ge=0, le=300, examples=[18.0])
    part_time_hours_week: float = Field(..., ge=0, le=80, examples=[20.0])
    lms_logins_week: int = Field(..., ge=0, le=100, examples=[3])
    assignments_submitted_pct: float = Field(..., ge=0, le=100, examples=[55.0])
    extracurricular: bool = Field(..., examples=[False])
    hostel_resident: bool = Field(..., examples=[False])
    family_support_score: int = Field(
        ..., ge=1, le=5, description="Counsellor-rated family support, 1 (low) to 5 (high).",
        examples=[2],
    )


class RiskFactor(BaseModel):
    """One signal pushing this student's risk up, with its estimated impact."""

    feature: str
    label: str
    value: float | str | bool
    impact: float = Field(
        ..., description="Estimated log-odds contribution of this signal to the risk score."
    )
    explanation: str


class PredictionResponse(BaseModel):
    """Dropout-risk prediction for one student."""

    dropout_probability: float = Field(..., ge=0, le=1)
    risk_band: RiskBand
    model_used: str
    top_factors: list[RiskFactor]
    recommended_interventions: list[str]


class BatchPredictionRequest(BaseModel):
    """A batch of student profiles to score in one call."""

    students: list[StudentProfile] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Predictions for a batch, in the same order as the request."""

    predictions: list[PredictionResponse]
    count: int
    band_counts: dict[str, int]


class ModelMetrics(BaseModel):
    """Hold-out metrics for one candidate model."""

    roc_auc: float
    precision: float
    recall: float
    f1: float


class ModelInfoResponse(BaseModel):
    """Which model is serving, what it trained on, and how it scored."""

    serving_model: str
    candidate_models: dict[str, ModelMetrics]
    training_samples: int
    training_dropout_rate: float
    feature_count: int
    risk_band_thresholds: dict[str, float]
    data_note: str


class HealthResponse(BaseModel):
    """Service health check."""

    status: str
    service: str
    version: str
