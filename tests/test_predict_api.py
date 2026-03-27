from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.feature_engineering import build_inference_frame
from app.model import predict_salary
from app.schemas import PredictRequest


def test_predict_returns_salary_prediction(
    client: TestClient,
    sample_payload: dict[str, int | str],
) -> None:
    response = client.post("/predict", json=sample_payload)

    assert response.status_code == 200
    body = response.json()
    assert "salary_prediction" in body
    assert isinstance(body["salary_prediction"], float)


def test_predict_matches_direct_model_inference(
    client: TestClient,
    sample_payload: dict[str, int | str],
) -> None:
    expected_prediction = predict_salary(
        build_inference_frame(PredictRequest.model_validate(sample_payload))
    )

    response = client.post("/predict", json=sample_payload)

    assert response.status_code == 200
    assert response.json()["salary_prediction"] == pytest.approx(expected_prediction)


def test_predict_rejects_missing_required_field(
    client: TestClient,
    sample_payload: dict[str, int | str],
) -> None:
    invalid_payload = dict(sample_payload)
    invalid_payload.pop("job_title")

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_predict_rejects_invalid_binary_flag(
    client: TestClient,
    sample_payload: dict[str, int | str],
) -> None:
    invalid_payload = dict(sample_payload)
    invalid_payload["skills_python"] = 2

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_predict_rejects_extra_derived_field(
    client: TestClient,
    sample_payload: dict[str, int | str],
) -> None:
    invalid_payload = dict(sample_payload)
    invalid_payload["total_skills"] = 99

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422
