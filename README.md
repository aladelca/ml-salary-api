# Salary Prediction API

FastAPI service that serves the trained `CatBoostRegressor` stored at `models/best_model.pkl`.

## API contract

- Endpoint: `POST /predict`
- Input: only the original 14 fields used before feature engineering
- Derived fields created server-side:
  - `total_skills`
  - `interaction_experience_skills`
- Output: `salary_prediction`

## Setup

```bash
./.venv/bin/pip install -r requirements.txt
```

## Run locally

```bash
./.venv/bin/python -m uvicorn app.main:app --reload
```

## Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "job_openings": 3
  }'
```

## Expected response

```json
{
  "salary_prediction": 118532.47
}
```

## Validation

```bash
./.venv/bin/python -m ruff format --check app tests
./.venv/bin/python -m ruff check app tests
./.venv/bin/python -m mypy app tests
./.venv/bin/python -m pytest tests
```
