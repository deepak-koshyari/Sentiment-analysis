"""
API route handlers for SentimentAPI.
Endpoints:
  GET  /health        → liveness check
  POST /predict       → single text sentiment
  POST /predict/batch → batch text sentiment
  POST /model/reload  → hot-reload model after fine-tuning
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from src.api.model_loader import get_model, reload_model
from src.api.schema import (
    BatchPredictionResult,
    BatchRequest,
    HealthResponse,
    PredictRequest,
    PredictionResult,
    SentimentScore,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ─── Health Check ──────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="API Health Check",
    tags=["System"],
)
async def health_check() -> HealthResponse:
    """
    Returns the API status and active model information.
    Use this endpoint for liveness/readiness probes.
    """
    model = get_model()
    return HealthResponse(
        status="ok",
        model_name=model.model_name,
        device=model.device,
        is_fine_tuned=model.is_fine_tuned,
        version="1.0.0",
    )


# ─── Single Prediction ─────────────────────────────────────────────────────────

@router.post(
    "/predict",
    response_model=PredictionResult,
    summary="Predict Sentiment (Single Text)",
    tags=["Sentiment"],
)
async def predict(request: PredictRequest) -> PredictionResult:
    """
    Analyze the sentiment of a single text input.

    Returns:
    - **label**: `POSITIVE`, `NEUTRAL`, or `NEGATIVE`
    - **score**: Confidence score for the predicted label (0–1)
    - **all_scores**: Probabilities for all three classes
    - **text_preview**: First 80 characters of the input text
    """
    try:
        model = get_model()
        result = model.predict(request.text)
        return PredictionResult(
            label=result["label"],
            score=result["score"],
            all_scores=SentimentScore(**result["all_scores"]),
            text_preview=result["text_preview"],
        )
    except Exception as exc:
        logger.error("Prediction error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}",
        ) from exc


# ─── Batch Prediction ──────────────────────────────────────────────────────────

@router.post(
    "/predict/batch",
    response_model=BatchPredictionResult,
    summary="Predict Sentiment (Batch)",
    tags=["Sentiment"],
)
async def predict_batch(request: BatchRequest) -> BatchPredictionResult:
    """
    Analyze the sentiment of multiple texts in a single request.

    - Accepts up to **100** texts per request.
    - All texts are processed together for GPU efficiency.
    """
    try:
        model = get_model()
        raw_results = model.predict_batch(request.texts)
        results = [
            PredictionResult(
                label=r["label"],
                score=r["score"],
                all_scores=SentimentScore(**r["all_scores"]),
                text_preview=r["text_preview"],
            )
            for r in raw_results
        ]
        return BatchPredictionResult(results=results, total=len(results))
    except Exception as exc:
        logger.error("Batch prediction error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(exc)}",
        ) from exc


# ─── Model Reload ──────────────────────────────────────────────────────────────

@router.post(
    "/model/reload",
    summary="Reload Model",
    tags=["System"],
    response_model=HealthResponse,
)
async def reload() -> HealthResponse:
    """
    Hot-reload the sentiment model from disk.
    Use this after fine-tuning completes to switch from the pre-trained
    shortcut to your custom fine-tuned model without restarting the server.
    """
    try:
        logger.info("Reloading model...")
        model = reload_model()
        logger.info("Model reloaded: %s on %s", model.model_name, model.device)
        return HealthResponse(
            status="reloaded",
            model_name=model.model_name,
            device=model.device,
            is_fine_tuned=model.is_fine_tuned,
            version="1.0.0",
        )
    except Exception as exc:
        logger.error("Model reload error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model reload failed: {str(exc)}",
        ) from exc
