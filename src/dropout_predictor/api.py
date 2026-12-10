"""FastAPI service for the student dropout risk predictor.

Endpoints:
    GET  /health         service health check
    GET  /model/info     serving model, candidate metrics, thresholds
    POST /predict        score one student
    POST /predict/batch  score many students in one call

Run locally with::

    uvicorn dropout_predictor.api:app --reload   # PYTHONPATH=src
"""

from __future__ import annotations

from collections import Counter

from fastapi import FastAPI

from . import __version__
from .config import get_settings
from .model import get_bundle
from .predictor import predict_batch, predict_student
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    StudentProfile,
)

app = FastAPI(
    title="AI Student Dropout Risk Predictor",
    description=(
        "Early-warning system that predicts student dropout risk from "
        "attendance, grades, fee-payment and engagement signals, explains "
        "the top contributing factors, and recommends interventions. "
        "Trained on fully synthetic data — see the README ethics notes."
    ),
    version=__version__,
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Return service status (does not trigger model training)."""
    return HealthResponse(
        status="ok", service="ai-student-dropout-risk-predictor", version=__version__
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    """Describe the serving model and how both candidates scored."""
    bundle = get_bundle()
    settings = get_settings()
    return ModelInfoResponse(
        serving_model=bundle.serving_model_name,
        candidate_models=bundle.metrics,
        training_samples=bundle.training_samples,
        training_dropout_rate=round(bundle.training_dropout_rate, 4),
        feature_count=len(bundle.feature_columns),
        risk_band_thresholds={
            "medium": settings.medium_threshold,
            "high": settings.high_threshold,
            "critical": settings.critical_threshold,
        },
        data_note=(
            "Trained on a fully synthetic cohort generated in "
            "dropout_predictor.data; no real student data is used."
        ),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(profile: StudentProfile) -> PredictionResponse:
    """Score one student and explain the top risk factors."""
    result = predict_student(profile.model_dump())
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["prediction"])
def predict_batch_endpoint(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score a batch of students, preserving request order."""
    results = predict_batch([student.model_dump() for student in request.students])
    predictions = [PredictionResponse(**result) for result in results]
    band_counts = dict(Counter(p.risk_band for p in predictions))
    return BatchPredictionResponse(
        predictions=predictions, count=len(predictions), band_counts=band_counts
    )
