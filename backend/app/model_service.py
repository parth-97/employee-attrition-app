"""
Model service: loads the trained pipeline once and performs inference.

This module intentionally holds the only mutable state in the
application (the loaded pipeline + metadata), encapsulated inside a
single class instance rather than scattered module-level globals.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import (
    FINAL_FEATURES,
    METADATA_PATH,
    MODEL_PATH,
    RISK_LOW_UPPER,
    RISK_MEDIUM_UPPER,
)
from .schemas import PredictionRequest

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is requested before the model has loaded."""


class AttritionModelService:
    """Wraps the trained pipeline and exposes a clean predict() method."""

    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> None:
        self._model_path = model_path
        self._metadata_path = metadata_path
        self._pipeline = None
        self._metadata: dict[str, Any] = {}

    def load(self) -> None:
        """Loads the pipeline and metadata from disk. Call once at startup."""
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self._model_path}. "
                "Run 'python backend/train_model.py' before starting the API."
            )
        if not self._metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {self._metadata_path}. "
                "Run 'python backend/train_model.py' before starting the API."
            )

        logger.info("Loading model pipeline from %s", self._model_path)
        self._pipeline = joblib.load(self._model_path)

        with open(self._metadata_path) as f:
            self._metadata = json.load(f)

        logger.info("Model loaded: %s", self._metadata.get("model_name"))

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def _to_feature_frame(self, request: PredictionRequest) -> pd.DataFrame:
        """
        Converts the user-friendly request into the exact one-row DataFrame
        the pipeline was trained on: same feature names, same feature order.
        """
        overtime_yes = 1 if request.overtime == "Yes" else 0
        marital_status_single = 1 if request.marital_status == "Single" else 0

        row = [[
            request.age,
            request.daily_rate,
            request.distance_from_home,
            request.job_level,
            request.monthly_rate,
            overtime_yes,
            request.years_at_company,
            request.total_working_years,
            marital_status_single,
            request.stock_option_level,
        ]]
        return pd.DataFrame(row, columns=FINAL_FEATURES)

    @staticmethod
    def _risk_level(probability: float) -> str:
        if probability < RISK_LOW_UPPER:
            return "Low"
        if probability < RISK_MEDIUM_UPPER:
            return "Medium"
        return "High"

    @staticmethod
    def _build_summary(request: PredictionRequest, probability: float, risk_level: str) -> str:
        """
        Generates a transparent, non-causal summary based on the predicted
        probability and a handful of readable submitted factors. This is a
        contextual observation, not a claim of causation.
        """
        observations = []
        if request.overtime == "Yes":
            observations.append("regularly works overtime")
        if request.distance_from_home >= 15:
            observations.append("lives relatively far from the workplace")
        if request.years_at_company <= 2:
            observations.append("has a short tenure at the company")
        if request.stock_option_level == 0:
            observations.append("holds no stock options")

        risk_phrase = {
            "Low": "a relatively low estimated attrition risk",
            "Medium": "a moderate estimated attrition risk",
            "High": "a relatively high estimated attrition risk",
        }[risk_level]

        summary = f"This employee profile shows {risk_phrase} (estimated attrition probability: {probability:.0%})."

        if observations:
            factor_text = ", ".join(observations)
            summary += f" The model indicates this profile {factor_text}, which are contextual observations rather than guaranteed causes."
        else:
            summary += " No strongly elevated risk factors were observed among the submitted profile attributes."

        return summary

    def predict(self, request: PredictionRequest) -> dict[str, Any]:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded yet.")

        features = self._to_feature_frame(request)

        # predict_proba is required so we never fabricate confidence scores.
        proba = self._pipeline.predict_proba(features)[0]
        stay_probability = float(proba[0])
        attrition_probability = float(proba[1])

        prediction = 1 if attrition_probability >= 0.5 else 0
        label = "Likely to leave" if prediction == 1 else "Likely to stay"
        risk_level = self._risk_level(attrition_probability)
        summary = self._build_summary(request, attrition_probability, risk_level)

        return {
            "prediction": prediction,
            "label": label,
            "attrition_probability": round(attrition_probability, 4),
            "stay_probability": round(stay_probability, 4),
            "risk_level": risk_level,
            "summary": summary,
            "model_name": self._metadata.get("model_name", "unknown"),
        }


# Single shared instance used by the FastAPI app.
model_service = AttritionModelService()
