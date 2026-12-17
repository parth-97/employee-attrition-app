"""
FastAPI application entrypoint for the Employee Attrition Risk Predictor.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .config import get_allowed_origins
from .model_service import ModelNotLoadedError, model_service
from .schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [api] %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model exactly once, at startup, not per-request.
    try:
        model_service.load()
    except FileNotFoundError as exc:
        logger.error("Startup failed: %s", exc)
        raise
    yield
    logger.info("Shutting down Employee Attrition API.")


app = FastAPI(
    title="Employee Attrition Risk Predictor API",
    description="Estimates employee attrition risk from a submitted employee profile.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Validation error", "errors": exc.errors()},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Never leak stack traces to the client.
    logger.exception("Unhandled error while processing request: %s", request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again."},
    )


@app.get("/", tags=["Info"])
async def root() -> dict:
    return {
        "name": "Employee Attrition Risk Predictor API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ["/health", "/model-info", "/predict"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
async def health() -> HealthResponse:
    return HealthResponse(status="healthy", model_loaded=model_service.is_loaded)


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Info"])
async def model_info() -> ModelInfoResponse:
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return ModelInfoResponse(**model_service.metadata)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(payload: PredictionRequest) -> PredictionResponse:
    try:
        result = model_service.predict(payload)
    except ModelNotLoadedError:
        raise HTTPException(status_code=503, detail="Model is not loaded. Please try again shortly.")
    return PredictionResponse(**result)
