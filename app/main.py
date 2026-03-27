from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.feature_engineering import FeatureEngineeringError, build_inference_frame
from app.model import ModelLoadError, load_model, predict_salary
from app.schemas import PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Salary Prediction API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> PredictResponse:
    try:
        inference_frame = build_inference_frame(payload)
        salary_prediction = predict_salary(inference_frame)
    except (FeatureEngineeringError, ModelLoadError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction service is unavailable.",
        ) from exc

    return PredictResponse(salary_prediction=salary_prediction)
