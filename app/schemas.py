from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

BinaryFlag = Annotated[int, Field(ge=0, le=1)]
NonNegativeInt = Annotated[int, Field(ge=0)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    job_title: str = Field(min_length=1)
    company_size: str = Field(min_length=1)
    company_industry: str = Field(min_length=1)
    country: str = Field(min_length=1)
    remote_type: str = Field(min_length=1)
    years_experience: NonNegativeInt
    education_level: str = Field(min_length=1)
    skills_python: BinaryFlag
    skills_sql: BinaryFlag
    skills_ml: BinaryFlag
    skills_deep_learning: BinaryFlag
    skills_cloud: BinaryFlag
    hiring_urgency: str = Field(min_length=1)
    job_openings: NonNegativeInt


class PredictResponse(BaseModel):
    salary_prediction: float
