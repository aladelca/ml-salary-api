from __future__ import annotations

from typing import Final

import pandas as pd

from app.model import expected_feature_names
from app.schemas import PredictRequest

SKILL_COLUMNS: Final[tuple[str, ...]] = (
    "skills_python",
    "skills_sql",
    "skills_ml",
    "skills_deep_learning",
    "skills_cloud",
)

DERIVED_COLUMNS: Final[tuple[str, ...]] = (
    "total_skills",
    "interaction_experience_skills",
)


class FeatureEngineeringError(RuntimeError):
    """Raised when the inference frame cannot be aligned with the trained model."""


def build_inference_frame(payload: PredictRequest) -> pd.DataFrame:
    row = payload.model_dump()
    total_skills = sum(row[column] for column in SKILL_COLUMNS)
    row["total_skills"] = total_skills
    row["interaction_experience_skills"] = total_skills * row["years_experience"]

    frame = pd.DataFrame([row])
    feature_names = list(expected_feature_names())

    missing_columns = [column for column in feature_names if column not in frame.columns]
    unexpected_columns = [column for column in frame.columns if column not in feature_names]
    if missing_columns or unexpected_columns:
        raise FeatureEngineeringError(
            "Inference frame does not match the trained model features. "
            f"Missing: {missing_columns}. Unexpected: {unexpected_columns}."
        )

    return frame.loc[:, feature_names]
