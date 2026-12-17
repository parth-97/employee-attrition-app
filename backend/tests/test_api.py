"""
Tests for the Employee Attrition API.

Run with:
    pytest backend/tests/test_api.py

Requires the model artifact to already exist (run train_model.py first).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app  # noqa: E402

VALID_PAYLOAD = {
    "age": 31,
    "daily_rate": 850,
    "distance_from_home": 8,
    "job_level": 2,
    "monthly_rate": 14500,
    "overtime": "Yes",
    "years_at_company": 4,
    "total_working_years": 8,
    "marital_status": "Single",
    "stock_option_level": 0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_valid_prediction_request(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("Likely to leave", "Likely to stay")
    assert body["risk_level"] in ("Low", "Medium", "High")
    assert "summary" in body
    assert "model_name" in body


def test_invalid_age(client: TestClient) -> None:
    payload = {**VALID_PAYLOAD, "age": 5}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_category(client: TestClient) -> None:
    payload = {**VALID_PAYLOAD, "overtime": "Maybe"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_years_at_company_exceeds_total_working_years(client: TestClient) -> None:
    payload = {**VALID_PAYLOAD, "years_at_company": 20, "total_working_years": 5}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_probability_bounds(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["attrition_probability"] <= 1.0
    assert 0.0 <= body["stay_probability"] <= 1.0


def test_missing_required_field(client: TestClient) -> None:
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "age"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert "model_name" in body
    assert isinstance(body["features"], list)
    assert len(body["features"]) == 10
