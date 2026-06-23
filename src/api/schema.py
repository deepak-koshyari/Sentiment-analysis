"""
Pydantic request/response schemas for the SentimentAPI.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


# ─── Request Models ───────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Single text prediction request."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to analyze for sentiment.",
        examples=["I absolutely loved this product, it exceeded all my expectations!"],
    )

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class BatchRequest(BaseModel):
    """Batch text prediction request."""
    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to analyze (max 100 items).",
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, v: List[str]) -> List[str]:
        cleaned = [t.strip() for t in v if t.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty text is required.")
        return cleaned


# ─── Response Models ──────────────────────────────────────────────────────────

class SentimentScore(BaseModel):
    """Per-class probability scores."""
    NEGATIVE: float = Field(..., ge=0.0, le=1.0)
    NEUTRAL: float = Field(..., ge=0.0, le=1.0)
    POSITIVE: float = Field(..., ge=0.0, le=1.0)


class PredictionResult(BaseModel):
    """Single prediction result."""
    label: str = Field(..., description="Predicted sentiment: POSITIVE, NEUTRAL, or NEGATIVE")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score of the predicted label")
    all_scores: SentimentScore = Field(..., description="Confidence scores for all three classes")
    text_preview: Optional[str] = Field(None, description="Truncated input text preview (first 80 chars)")


class BatchPredictionResult(BaseModel):
    """Batch prediction result."""
    results: List[PredictionResult]
    total: int = Field(..., description="Total number of texts processed")


class HealthResponse(BaseModel):
    """API health check response."""
    status: str = Field("ok", description="API status")
    model_name: str = Field(..., description="Active model identifier")
    device: str = Field(..., description="Compute device: 'cuda' or 'cpu'")
    is_fine_tuned: bool = Field(..., description="True if using local fine-tuned model")
    version: str = Field("1.0.0", description="API version")


class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str
    error_type: str
