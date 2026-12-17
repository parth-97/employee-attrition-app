"""
Shared configuration and constants for the Employee Attrition backend.

Keeping these values in one place ensures the training script and the
inference API can never drift apart on feature names, feature order,
or file locations.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all resolved relative to this file, never hardcoded per-machine)
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent          # backend/app
BACKEND_DIR = APP_DIR.parent                        # backend
PROJECT_ROOT = BACKEND_DIR.parent                    # employee-attrition-app

ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "attrition_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

DATA_CSV_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

# ---------------------------------------------------------------------------
# Feature contract
#
# This exact list, in this exact order, is what the trained pipeline expects
# as input and what the API must build before calling predict_proba().
# ---------------------------------------------------------------------------
FINAL_FEATURES: list[str] = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "JobLevel",
    "MonthlyRate",
    "OverTime_Yes",
    "YearsAtCompany",
    "TotalWorkingYears",
    "MaritalStatus_Single",
    "StockOptionLevel",
]

TARGET_COLUMN = "Attrition"
POSITIVE_LABEL = "Yes"   # maps to 1
NEGATIVE_LABEL = "No"    # maps to 0

# ---------------------------------------------------------------------------
# Valid input ranges, derived from the supplied dataset
# ---------------------------------------------------------------------------
AGE_MIN, AGE_MAX = 18, 60
DAILY_RATE_MIN, DAILY_RATE_MAX = 102, 1499
DISTANCE_FROM_HOME_MIN, DISTANCE_FROM_HOME_MAX = 1, 29
JOB_LEVEL_MIN, JOB_LEVEL_MAX = 1, 5
MONTHLY_RATE_MIN, MONTHLY_RATE_MAX = 2094, 26999
YEARS_AT_COMPANY_MIN, YEARS_AT_COMPANY_MAX = 0, 40
TOTAL_WORKING_YEARS_MIN, TOTAL_WORKING_YEARS_MAX = 0, 40
STOCK_OPTION_LEVEL_MIN, STOCK_OPTION_LEVEL_MAX = 0, 3

OVERTIME_VALUES = ("No", "Yes")
MARITAL_STATUS_VALUES = ("Divorced", "Married", "Single")

# ---------------------------------------------------------------------------
# Risk thresholds
# ---------------------------------------------------------------------------
RISK_LOW_UPPER = 0.35     # probability < 0.35            -> Low
RISK_MEDIUM_UPPER = 0.65  # 0.35 <= probability < 0.65     -> Medium
                           # probability >= 0.65            -> High

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
def get_allowed_origins() -> list[str]:
    """
    Reads a comma-separated list of allowed origins from the
    ALLOWED_ORIGINS environment variable, falling back to sensible
    local-development defaults.
    """
    raw = os.getenv("ALLOWED_ORIGINS")
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
