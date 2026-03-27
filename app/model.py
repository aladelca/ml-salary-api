from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Final

import pandas as pd
from catboost import CatBoostRegressor

DEFAULT_MODEL_PATH: Final[Path] = (
    Path(__file__).resolve().parent.parent / "models" / "best_model.pkl"
)


class ModelLoadError(RuntimeError):
    """Raised when the serialized model cannot be loaded safely."""


def _resolve_model_path() -> Path:
    raw_path = os.getenv("MODEL_PATH")
    if raw_path:
        return Path(raw_path).expanduser().resolve()
    return DEFAULT_MODEL_PATH


@lru_cache(maxsize=1)
def load_model() -> CatBoostRegressor:
    model_path = _resolve_model_path()
    if not model_path.exists():
        raise ModelLoadError(f"Model file was not found at {model_path}.")

    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)

    if not isinstance(model, CatBoostRegressor):
        raise ModelLoadError(
            f"Expected CatBoostRegressor at {model_path}, got {type(model).__name__}."
        )

    feature_names = getattr(model, "feature_names_", None)
    if not feature_names:
        raise ModelLoadError("Loaded model does not expose feature_names_.")

    return model


def expected_feature_names() -> tuple[str, ...]:
    return tuple(load_model().feature_names_)


def predict_salary(frame: pd.DataFrame) -> float:
    prediction = load_model().predict(frame)
    if hasattr(prediction, "__getitem__"):
        return float(prediction[0])
    return float(prediction)
