"""
Standalone training script for the Employee Attrition model.

This script is intentionally self-contained: it loads the raw CSV,
builds the 10 final input features exactly as identified in the
source notebook, trains a single scikit-learn pipeline (scaler +
classifier) with oversampling applied only to the training fold, and
saves the fitted pipeline plus evaluation metadata to disk.

Run with:
    python backend/train_model.py

No notebook needs to be executed for the API to work -- this script
is the single source of truth for producing the deployed model.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Allow running this file directly (python backend/train_model.py) while
# still importing the shared config from the app package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DATA_CSV_PATH,
    FINAL_FEATURES,
    METADATA_PATH,
    MODEL_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RANDOM_SEED,
    TARGET_COLUMN,
)

import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [train] %(message)s")
logger = logging.getLogger(__name__)


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Loads the raw HR attrition CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find the dataset at {csv_path}. "
            "Make sure WA_Fn-UseC_-HR-Employee-Attrition.csv is placed in the data/ folder."
        )
    logger.info("Loading dataset from %s", csv_path)
    return pd.read_csv(csv_path)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Builds the 10 final model features (in FINAL_FEATURES order) and the
    binary target column from the raw dataframe.
    """
    features = pd.DataFrame(index=df.index)

    features["Age"] = df["Age"]
    features["DailyRate"] = df["DailyRate"]
    features["DistanceFromHome"] = df["DistanceFromHome"]
    features["JobLevel"] = df["JobLevel"]
    features["MonthlyRate"] = df["MonthlyRate"]
    features["OverTime_Yes"] = (df["OverTime"] == "Yes").astype(int)
    features["YearsAtCompany"] = df["YearsAtCompany"]
    features["TotalWorkingYears"] = df["TotalWorkingYears"]
    features["MaritalStatus_Single"] = (df["MaritalStatus"] == "Single").astype(int)
    features["StockOptionLevel"] = df["StockOptionLevel"]

    # Enforce exact column order expected at inference time.
    features = features[FINAL_FEATURES]

    target = (df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)
    target.name = TARGET_COLUMN

    return features, target


def build_candidate_pipelines(random_seed: int) -> dict[str, ImbPipeline]:
    """
    Builds candidate pipelines. Each pipeline scales the features and then
    fits a probability-capable classifier. SMOTE (if included) only ever
    touches the training fold because it lives inside the pipeline.
    """
    candidates: dict[str, ImbPipeline] = {
        "ExtraTreesClassifier": ImbPipeline(steps=[
            ("scaler", StandardScaler()),
            ("smote", BorderlineSMOTE(random_state=random_seed)),
            ("model", ExtraTreesClassifier(
                n_estimators=400,
                random_state=random_seed,
                n_jobs=-1,
            )),
        ]),
        "RandomForestClassifier": ImbPipeline(steps=[
            ("scaler", StandardScaler()),
            ("smote", BorderlineSMOTE(random_state=random_seed)),
            ("model", RandomForestClassifier(
                n_estimators=400,
                random_state=random_seed,
                n_jobs=-1,
            )),
        ]),
        "LogisticRegression": ImbPipeline(steps=[
            ("scaler", StandardScaler()),
            ("smote", BorderlineSMOTE(random_state=random_seed)),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=random_seed,
            )),
        ]),
    }
    return candidates


def evaluate(pipeline: ImbPipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluates a fitted pipeline on untouched test data."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_CSV_PATH)
    X, y = build_features(df)
    logger.info("Built %d rows with %d features. Target distribution: %s",
                len(X), len(FINAL_FEATURES), y.value_counts().to_dict())

    # Split BEFORE any oversampling so the test set stays untouched / real.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        stratify=y,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    logger.info("Train rows: %d | Test rows: %d", len(X_train), len(X_test))

    candidates = build_candidate_pipelines(RANDOM_SEED)

    best_name = None
    best_pipeline = None
    best_metrics = None
    best_score = -np.inf

    for name, pipeline in candidates.items():
        logger.info("Training candidate: %s", name)
        pipeline.fit(X_train, y_train)
        metrics = evaluate(pipeline, X_test, y_test)
        logger.info("%s metrics: %s", name, metrics)

        # Rank primarily on ROC-AUC (robust to class imbalance and reflects
        # probability quality, which this application relies on).
        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_name = name
            best_pipeline = pipeline
            best_metrics = metrics

    logger.info("Best model selected: %s (roc_auc=%.4f)", best_name, best_score)

    joblib.dump(best_pipeline, MODEL_PATH)
    logger.info("Saved pipeline to %s", MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "features": FINAL_FEATURES,
        "accuracy": round(best_metrics["accuracy"], 4),
        "precision": round(best_metrics["precision"], 4),
        "recall": round(best_metrics["recall"], 4),
        "f1": round(best_metrics["f1"], 4),
        "roc_auc": round(best_metrics["roc_auc"], 4),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class": POSITIVE_LABEL,
        "negative_class": NEGATIVE_LABEL,
    }

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata to %s", METADATA_PATH)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
