from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def sample_payload() -> dict[str, int | str]:
    return {
        "job_title": "Data Scientist",
        "company_size": "Medium",
        "company_industry": "Technology",
        "country": "USA",
        "remote_type": "Hybrid",
        "years_experience": 5,
        "education_level": "Master",
        "skills_python": 1,
        "skills_sql": 1,
        "skills_ml": 1,
        "skills_deep_learning": 0,
        "skills_cloud": 1,
        "hiring_urgency": "Medium",
        "job_openings": 3,
    }


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    with TestClient(app) as test_client:
        yield test_client
