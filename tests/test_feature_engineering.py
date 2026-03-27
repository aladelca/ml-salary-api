from __future__ import annotations

from app.feature_engineering import build_inference_frame
from app.model import expected_feature_names
from app.schemas import PredictRequest


def test_build_inference_frame_creates_derived_features(
    sample_payload: dict[str, int | str],
) -> None:
    payload = PredictRequest.model_validate(sample_payload)

    frame = build_inference_frame(payload)

    assert list(frame.columns) == list(expected_feature_names())
    assert frame.loc[0, "total_skills"] == 4
    assert frame.loc[0, "interaction_experience_skills"] == 20


def test_build_inference_frame_preserves_original_values(
    sample_payload: dict[str, int | str],
) -> None:
    payload = PredictRequest.model_validate(sample_payload)

    frame = build_inference_frame(payload)

    assert frame.loc[0, "job_title"] == sample_payload["job_title"]
    assert frame.loc[0, "years_experience"] == sample_payload["years_experience"]
    assert frame.loc[0, "job_openings"] == sample_payload["job_openings"]
