"""Tests for the FastAPI service via TestClient."""

import pytest
from fastapi.testclient import TestClient

from dropout_predictor.api import app
from tests.profiles import HIGH_RISK_PROFILE, LOW_RISK_PROFILE


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "ai-student-dropout-risk-predictor"


def test_model_info(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["serving_model"] in {"logistic_regression", "random_forest"}
    assert set(body["candidate_models"]) == {"logistic_regression", "random_forest"}
    assert body["training_samples"] > 0
    assert body["feature_count"] > 0
    assert "synthetic" in body["data_note"].lower()


def test_predict_low_risk(client):
    response = client.post("/predict", json=LOW_RISK_PROFILE)
    assert response.status_code == 200
    body = response.json()
    assert body["risk_band"] == "low"
    assert 0.0 <= body["dropout_probability"] <= 1.0
    assert body["recommended_interventions"]


def test_predict_high_risk(client):
    response = client.post("/predict", json=HIGH_RISK_PROFILE)
    assert response.status_code == 200
    body = response.json()
    assert body["risk_band"] in {"high", "critical"}
    assert len(body["top_factors"]) >= 1
    assert body["top_factors"][0]["explanation"]


def test_predict_batch(client):
    response = client.post(
        "/predict/batch",
        json={"students": [LOW_RISK_PROFILE, HIGH_RISK_PROFILE]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert sum(body["band_counts"].values()) == 2
    assert (
        body["predictions"][0]["dropout_probability"]
        < body["predictions"][1]["dropout_probability"]
    )


def test_predict_validation_error(client):
    bad = dict(LOW_RISK_PROFILE, attendance_pct=150)
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_missing_field_error(client):
    incomplete = {k: v for k, v in LOW_RISK_PROFILE.items() if k != "current_gpa"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_batch_empty_rejected(client):
    response = client.post("/predict/batch", json={"students": []})
    assert response.status_code == 422
