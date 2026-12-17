"""
Pydantic schemas for the Employee Attrition API.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import (
    AGE_MAX,
    AGE_MIN,
    DAILY_RATE_MAX,
    DAILY_RATE_MIN,
    DISTANCE_FROM_HOME_MAX,
    DISTANCE_FROM_HOME_MIN,
    JOB_LEVEL_MAX,
    JOB_LEVEL_MIN,
    MONTHLY_RATE_MAX,
    MONTHLY_RATE_MIN,
    STOCK_OPTION_LEVEL_MAX,
    STOCK_OPTION_LEVEL_MIN,
    TOTAL_WORKING_YEARS_MAX,
    TOTAL_WORKING_YEARS_MIN,
    YEARS_AT_COMPANY_MAX,
    YEARS_AT_COMPANY_MIN,
)


class PredictionRequest(BaseModel):
    """User-facing employee profile submitted for an attrition risk prediction."""

    age: int = Field(
        ...,
        ge=AGE_MIN,
        le=AGE_MAX,
        description=f"Employee age in years ({AGE_MIN}-{AGE_MAX}).",
    )
    daily_rate: int = Field(
        ...,
        ge=DAILY_RATE_MIN,
        le=DAILY_RATE_MAX,
        description=f"Daily pay rate ({DAILY_RATE_MIN}-{DAILY_RATE_MAX}).",
    )
    distance_from_home: int = Field(
        ...,
        ge=DISTANCE_FROM_HOME_MIN,
        le=DISTANCE_FROM_HOME_MAX,
        description=f"Distance from home in miles/km ({DISTANCE_FROM_HOME_MIN}-{DISTANCE_FROM_HOME_MAX}).",
    )
    job_level: int = Field(
        ...,
        ge=JOB_LEVEL_MIN,
        le=JOB_LEVEL_MAX,
        description=f"Job level ({JOB_LEVEL_MIN}-{JOB_LEVEL_MAX}).",
    )
    monthly_rate: int = Field(
        ...,
        ge=MONTHLY_RATE_MIN,
        le=MONTHLY_RATE_MAX,
        description=f"Monthly pay rate ({MONTHLY_RATE_MIN}-{MONTHLY_RATE_MAX}).",
    )
    overtime: Literal["No", "Yes"] = Field(
        ...,
        description="Whether the employee regularly works overtime.",
    )
    years_at_company: int = Field(
        ...,
        ge=YEARS_AT_COMPANY_MIN,
        le=YEARS_AT_COMPANY_MAX,
        description=f"Years at the current company ({YEARS_AT_COMPANY_MIN}-{YEARS_AT_COMPANY_MAX}).",
    )
    total_working_years: int = Field(
        ...,
        ge=TOTAL_WORKING_YEARS_MIN,
        le=TOTAL_WORKING_YEARS_MAX,
        description=f"Total years of professional experience ({TOTAL_WORKING_YEARS_MIN}-{TOTAL_WORKING_YEARS_MAX}).",
    )
    marital_status: Literal["Divorced", "Married", "Single"] = Field(
        ...,
        description="Employee marital status.",
    )
    stock_option_level: int = Field(
        ...,
        ge=STOCK_OPTION_LEVEL_MIN,
        le=STOCK_OPTION_LEVEL_MAX,
        description=f"Stock option level ({STOCK_OPTION_LEVEL_MIN}-{STOCK_OPTION_LEVEL_MAX}).",
    )

    @model_validator(mode="after")
    def check_years_consistency(self) -> "PredictionRequest":
        if self.years_at_company > self.total_working_years:
            raise ValueError(
                "years_at_company cannot exceed total_working_years. "
                "An employee cannot have spent more years at this company "
                "than their total years of professional experience."
            )
        return self

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 31,
                "daily_rate": 850,
                "distance_from_home": 8,
                "job_level": 2,
                "monthly_rate": 14500,
                "overtime": "Yes",
                "years_at_company": 4,
                "total_working_years": 8,
                "marital_status": "Single",
                "stock_option_level": 0,
            }
        }
    )


class PredictionResponse(BaseModel):
    """Model output returned to the frontend."""

    prediction: int
    label: str
    attrition_probability: float
    stay_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    summary: str
    model_name: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    features: list[str]
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    training_rows: int
    test_rows: int
    positive_class: str
